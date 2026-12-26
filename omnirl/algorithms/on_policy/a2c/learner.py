import ray
import torch
import torch.distributed as torch_dist
import torch.nn as nn
import torch.nn.functional as F

from omnirl.algorithms.base.learner import StochasticLearner


@ray.remote
class Learner(StochasticLearner):
    """
    A2C learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        lambda_: GAE lambda used for generalized advantage estimation.
        ent_coef: Entropy regularization coefficient used to encourage exploration.
        vf_coef: Coefficient for the critic loss in the total optimization objective.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for the critic optimizer.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Whether the actor, critic or both update the shared encoder.
        max_grad_norm: Maximum gradient norm used for clipping.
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
        lambda_: float = 0.95,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        encoder_lr: float | None = None,
        encoder_grad: str = "both",
        max_grad_norm: float = 0.5,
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
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            encoder_lr=encoder_lr,
            encoder_grad=encoder_grad,
            max_grad_norm=max_grad_norm,
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.lambda_ = lambda_

    def learn(self, batch):
        """Sample a batch from rollout buffer and update actor and critic networks."""
        tensors = self._prepare_batch(batch)
        observations, actions, rewards_tensor, terminals_tensor, dones_tensor = tensors
        states, flat_states, flat_next_states = observations
        flat_actions = {}
        for name, action in actions.items():
            flat_actions[name] = action.flatten(0, 1)

        B, T = rewards_tensor.shape
        loss_scale = self._loss_scales(B * T)[0]

        initial_states = batch.get("initial_hidden_states")
        if self.encoder is not None and not self.encoder.recurrent:
            flat_states = self.train_encoder(flat_states)
            states = flat_states.unflatten(0, (B, T))
            if self.encoder_grad == "critic":
                states = states.detach()
            with torch.no_grad():
                flat_next_states = self.encoder(flat_next_states)

        actor_args = states, dones_tensor, initial_states, flat_next_states
        output = self._actor_outputs(*actor_args)
        if self.encoder is not None:
            if self.encoder.recurrent:
                output, flat_states, flat_next_states = output
            if self.encoder_grad == "actor":
                flat_states = flat_states.detach()

        # Compute GAE
        with torch.no_grad():
            state_values = self.critic(flat_states).squeeze(-1)
            next_state_values = self.critic(flat_next_states).squeeze(-1)

            state_values = state_values.view(B, T)
            next_state_values = next_state_values.view(B, T)

            next_state_values = next_state_values * (1.0 - terminals_tensor)
            td_target = rewards_tensor + self.gamma * next_state_values
            deltas = td_target - state_values

            advantages = torch.zeros_like(rewards_tensor, device=self.device)
            gae = torch.zeros(B, device=self.device)
            discounts = self.gamma * self.lambda_ * (1.0 - dones_tensor)

            for t in reversed(range(T)):
                gae = deltas[:, t] + discounts[:, t] * gae
                advantages[:, t] = gae

            returns = advantages + state_values

            # Global statistics: sum(A), sum(A^2), sum(R), sum(R^2), sample count
            stats = torch.stack(
                (
                    advantages.sum(dtype=torch.float64),
                    advantages.double().square().sum(),
                    returns.sum(dtype=torch.float64),
                    returns.double().square().sum(),
                    advantages.new_tensor(advantages.numel(), dtype=torch.float64),
                )
            )
            if self.is_distributed:
                torch_dist.all_reduce(stats)

            advantage_sum = stats[0]
            advantage_square_sum = stats[1]
            return_sum = stats[2]
            return_square_sum = stats[3]
            count = stats[4]

            advantage_var = advantage_square_sum - advantage_sum.square() / count
            advantage_var = (advantage_var / (count - 1).clamp_min(1)).clamp_min(0)

            return_var = return_square_sum - return_sum.square() / count
            return_var = (return_var / (count - 1).clamp_min(1)).clamp_min(0)

            advantage_mean = advantage_sum / count
            advantage_mean = advantage_mean.to(advantages)
            advantage_std = advantage_var.sqrt().to(advantages)
            advantages = (advantages - advantage_mean) / (advantage_std + 1e-8)

            explained_var = (1 - advantage_var / (return_var + 1e-8)).item()

        flat_advantages = advantages.reshape(B * T)
        flat_returns = returns.reshape(B * T)

        state_values = self.train_critic(flat_states).squeeze(-1)

        # Compute action log-probabilities for the sampled actions.
        results = self._evaluate_action(output, flat_actions)
        log_probs = results["log_probs"]
        dist_entropy = results["dist_entropy"]

        actor_loss = -(log_probs * flat_advantages).mean()
        critic_loss = F.mse_loss(state_values, flat_returns)
        entropy_loss = dist_entropy.mean()

        loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy_loss

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()
        loss.backward(gradient=loss_scale)
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        self.critic_optimizer.step()
        if self.encoder_optimizer is not None:
            nn.utils.clip_grad_norm_(self.encoder.parameters(), self.max_grad_norm)
            self.encoder_optimizer.step()

        # Update model version
        self.version += 1

        return {
            "log": {
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "entropy": entropy_loss.item(),
                "explained_var": explained_var,
            },
            "memory": {"version": self.version},
            "version": self.get_version(),
            "trained_samples": int(B * T),
        }
