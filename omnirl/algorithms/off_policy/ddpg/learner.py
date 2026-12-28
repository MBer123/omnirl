import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DeterministicLearner


@ray.remote
class Learner(DeterministicLearner):
    """
    DDPG learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for each critic optimizer.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Whether the actor, critic or both update the shared encoder.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def _init_critics(self, input_spec, config, critic_lr):
        """Build the Q-critic and its target network."""
        components = self._make_q_critic(input_spec, config, critic_lr)
        self.critic, self.train_critic, self.critic_optimizer = components
        self.target_critic = self._make_target(self.critic)

    def _checkpoint_items(self):
        """Include the critic, target network and optimizer."""
        items = super()._checkpoint_items()
        items["critic"] = self.critic
        items["target_critic"] = self.target_critic
        items["critic_optimizer"] = self.critic_optimizer
        return items

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        tensors = self._prepare_batch(batch)
        states, actions, rewards, next_states, terminals = tensors

        batch_size = rewards.numel()
        loss_scale = self._loss_scales(batch_size)[0]

        outputs = self._policy_actions(batch, states, next_states)
        new_actions, next_actions, states, next_states, features, shared = outputs

        with torch.no_grad():
            # Compute target values using the target network
            q_next = self.target_critic(next_states, action=next_actions).view(-1)
            q_next[terminals] = 0.0
            target = rewards + self.gamma * q_next

        # Q(s, a) predicted by online network
        q = self.train_critic(states, action=actions).view(-1)

        # Update critic network
        critic_loss = F.mse_loss(q, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward(gradient=loss_scale)
        self.critic_optimizer.step()

        # Optimize the actor through the critic without updating critic weights
        self.critic.requires_grad_(False)
        if self.encoder is not None:
            states = states.detach()
        actor_loss = -self.critic(states, action=new_actions).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)
        self._update_encoder(features, shared)

        # Soft update the target networks
        self._soft_update(self.actor, self.target_actor)
        self._soft_update(self.critic, self.target_critic)
        if self.encoder is not None:
            self._soft_update(self.encoder, self.target_encoder)

        log = {"actor_loss": actor_loss.item(), "critic_loss": critic_loss.item()}
        return self._finish_update(batch_size, log)
