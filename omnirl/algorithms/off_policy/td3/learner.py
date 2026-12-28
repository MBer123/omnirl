import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DeterministicLearner


@ray.remote
class Learner(DeterministicLearner):
    """
    TD3 learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        policy_noise: Standard deviation of Gaussian noise added to target actions.
        noise_clip: Maximum absolute value used to clip target policy noise.
        delay_time: Update interval for the actor and target networks.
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

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        delay_time: int = 2,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        encoder_lr: float | None = None,
        encoder_grad: str = "both",
        device: str = "cpu",
        seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            network_kwargs=network_kwargs,
            ckpt_dir=ckpt_dir,
            gamma=gamma,
            tau=tau,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            encoder_lr=encoder_lr,
            encoder_grad=encoder_grad,
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.delay_time = delay_time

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
        tensors = self._prepare_batch(batch)
        states, actions, rewards, next_states, terminals = tensors

        batch_size = rewards.numel()
        loss_scale = self._loss_scales(batch_size)[0]
        update_actor = (self.version + 1) % self.delay_time == 0

        outputs = self._policy_actions(batch, states, next_states, update_actor)
        new_actions, next_actions, states, next_states, features, shared = outputs

        with torch.no_grad():
            # Compute target values using the target network
            if self.policy_noise:
                noise_clip = self.noise_clip
                for name, value in next_actions.items():
                    action_noise = torch.randn_like(value) * self.policy_noise
                    action_noise = torch.clamp(action_noise, -noise_clip, noise_clip)
                    next_actions[name] = torch.clamp(value + action_noise, -1, 1)

            next_q1 = self.target_critic_1(next_states, action=next_actions).view(-1)
            next_q2 = self.target_critic_2(next_states, action=next_actions).view(-1)
            next_q = torch.min(next_q1, next_q2)
            next_q[terminals] = 0.0
            target = rewards + self.gamma * next_q

        # Q(s, a) predicted by online network
        q1 = self.train_critic_1(states, action=actions).view(-1)
        q2 = self.train_critic_2(states, action=actions).view(-1)

        # Update critic network
        critic_1_loss = F.mse_loss(q1, target)
        critic_2_loss = F.mse_loss(q2, target)
        self.critic_1_optimizer.zero_grad()
        self.critic_2_optimizer.zero_grad()
        critic_1_loss.backward(gradient=loss_scale)
        critic_2_loss.backward(gradient=loss_scale)
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.step()

        # Delay actor and target updates, but keep critic gradients for the encoder
        critic_loss = (critic_1_loss + critic_2_loss) / 2
        actor_loss = 0.0
        if update_actor:
            self.critic_1.requires_grad_(False)
            if self.encoder is not None:
                states = states.detach()
            actor_loss = -self.critic_1(states, action=new_actions).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward(gradient=loss_scale)
            self.actor_optimizer.step()
            self.critic_1.requires_grad_(True)
            actor_loss = actor_loss.item()

        if update_actor or self.encoder_grad != "actor":
            self._update_encoder(features, shared)

        if update_actor:
            self._soft_update(self.actor, self.target_actor)
            self._soft_update(self.critic_1, self.target_critic_1)
            self._soft_update(self.critic_2, self.target_critic_2)
            if self.encoder is not None:
                self._soft_update(self.encoder, self.target_encoder)

        log = {"actor_loss": actor_loss, "critic_loss": critic_loss.item()}
        return self._finish_update(batch_size, log)
