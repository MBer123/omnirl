import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import SoftActorCriticLearner


@ray.remote
class Learner(SoftActorCriticLearner):
    """
    SAC learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        alpha: Initial temperature for all fields or a value per action field.
        target_entropy: Entropy targets by action field, inferred if omitted.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for each critic optimizer.
        alpha_lr: Learning rate for the temperature optimizer.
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
        """Build two independent Q-critics and their target networks."""
        first = self._make_q_critic(input_spec, config, critic_lr)
        self.critic_1, self.train_critic_1, self.critic_1_optimizer = first
        self.target_critic_1 = self._make_target(self.critic_1)

        second = self._make_q_critic(input_spec, config, critic_lr)
        self.critic_2, self.train_critic_2, self.critic_2_optimizer = second
        self.target_critic_2 = self._make_target(self.critic_2)

    def _checkpoint_items(self):
        """Include both critics, target networks and optimizers."""
        items = super()._checkpoint_items()
        items.update(
            critic_1=self.critic_1,
            target_critic_1=self.target_critic_1,
            critic_1_optimizer=self.critic_1_optimizer,
            critic_2=self.critic_2,
            target_critic_2=self.target_critic_2,
            critic_2_optimizer=self.critic_2_optimizer,
        )
        return items

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        inputs = self._prepare_batch(batch)
        states, actions, indices, rewards, next_states, terminals = inputs

        batch_size = rewards.numel()
        loss_scale = self._loss_scales(batch_size)[0]

        outputs = self._policy_outputs(batch, states, next_states)
        output, next_output, states, next_states, features, shared = outputs

        with torch.no_grad():
            # Compute next log probabilities
            samples = self._sample_actions(next_output, False)
            next_actions, next_probs, next_logs = samples
            next_q1 = self.target_critic_1(next_states, action=next_actions)
            next_q2 = self.target_critic_2(next_states, action=next_actions)

            # Compute soft state value
            next_q = torch.min(next_q1, next_q2)

            # Compute expectation for discrete action space
            expected_q = (next_probs * next_q).sum(dim=-1, keepdim=True)
            alpha = self.log_alpha.exp().unsqueeze(-1)
            soft_next_v = expected_q - next_logs @ alpha

            # Compute target values
            soft_next_v[terminals] = 0.0
            target = rewards + self.gamma * soft_next_v

        # Q(s, a) predicted by online network
        q1 = self.train_critic_1(states, action=actions)
        q2 = self.train_critic_2(states, action=actions)
        if indices is not None:
            q1 = q1.gather(1, indices)
            q2 = q2.gather(1, indices)

        # Update critic network
        critic_1_loss = F.mse_loss(q1, target)
        critic_2_loss = F.mse_loss(q2, target)
        self.critic_1_optimizer.zero_grad()
        self.critic_2_optimizer.zero_grad()
        critic_1_loss.backward(gradient=loss_scale)
        critic_2_loss.backward(gradient=loss_scale)
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.step()

        # Freeze critic parameters while differentiating the actor objective
        new_actions, probs, expected_logs = self._sample_actions(output, True)
        self.critic_1.requires_grad_(False)
        self.critic_2.requires_grad_(False)
        if self.encoder is not None:
            states = states.detach()
        q1 = self.critic_1(states, action=new_actions)
        q2 = self.critic_2(states, action=new_actions)
        q = torch.min(q1, q2)

        # Update actor network
        expected_q = (probs * q).sum(dim=-1, keepdim=True)
        actor_loss = (expected_logs @ alpha - expected_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()

        self.critic_1.requires_grad_(True)
        self.critic_2.requires_grad_(True)
        self._update_encoder(features, shared)

        # Soft update target network
        self._soft_update(self.critic_1, self.target_critic_1)
        self._soft_update(self.critic_2, self.target_critic_2)
        if self.encoder is not None:
            self._soft_update(self.encoder, self.target_encoder)

        # Update temperature
        error = expected_logs.detach().mean(dim=0) + self.target_entropy
        temp_loss = -torch.dot(self.log_alpha, error)

        self._update_temperature(temp_loss, loss_scale)

        critic_loss = (critic_1_loss + critic_2_loss) / 2
        log = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "temp_loss": temp_loss.item(),
        }
        return self._finish_update(batch_size, log)
