import ray
import torch
import torch.nn as nn
import torch.nn.functional as F

from omnirl.algorithms.base.learner import ActorCriticLearner


@ray.remote
class Learner(ActorCriticLearner):
    """
    IMPALA learner agent.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        ent_coef: Entropy regularization coefficient used to encourage exploration.
        vf_coef: Coefficient for the critic loss in the total optimization objective.
        rho_bar: Clipping threshold for importance sampling ratios in V-trace.
        c_bar: Clipping threshold for trace coefficients in V-trace.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for the critic optimizer.
        max_grad_norm: Maximum gradient norm used for gradient clipping.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, int, int],
        action_dim: int,
        is_continuous: bool = False,
        network_kwargs: dict | None = None,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        rho_bar: float = 1.0,
        c_bar: float = 1.0,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
        seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            is_continuous=is_continuous,
            network_kwargs=network_kwargs,
            ckpt_dir=ckpt_dir,
            gamma=gamma,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            max_grad_norm=max_grad_norm,
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.rho_bar = rho_bar
        self.c_bar = c_bar

    def learn(self, batch):
        """Sample a batch from rollout buffer and update actor and critic networks."""
        states_tensor = torch.tensor(batch["states"], device=self.device)
        actions_tensor = torch.tensor(batch["actions"], device=self.device)
        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        next_states_tensor = torch.tensor(batch["next_states"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)
        dones_tensor = torch.tensor(batch["dones"], device=self.device)
        log_probs_tensor = torch.tensor(batch["log_probs"], device=self.device)

        states_tensor = states_tensor.float()
        next_states_tensor = next_states_tensor.float()
        terminals_tensor = terminals_tensor.float()
        dones_tensor = dones_tensor.float()

        B, T = rewards_tensor.shape
        loss_scale = self._loss_scales(B * T)[0]

        flat_states = states_tensor.view(B * T, *states_tensor.shape[2:])
        flat_next_states = next_states_tensor.view(B * T, *next_states_tensor.shape[2:])
        if self.is_continuous:
            flat_actions = actions_tensor.view(B * T, -1)
        else:
            flat_actions = actions_tensor.reshape(B * T)

        initial_states = batch.get("initial_hidden_states")
        output = self._actor_outputs(states_tensor, dones_tensor, initial_states)
        results = self._evaluate_action(output, flat_actions)
        new_log_probs = results["log_probs"].view(B, T)
        dist_entropy = results["dist_entropy"].view(B, T)
        state_values = self.train_critic(flat_states).view(B, T)

        # Compute V-trace
        with torch.no_grad():
            next_state_values = self.critic(flat_next_states).squeeze(-1)
            next_state_values = next_state_values.view(B, T)

            state_values_detached = state_values.detach()

            log_rhos = new_log_probs.detach() - log_probs_tensor
            rhos = torch.exp(log_rhos)

            clipped_rhos = torch.clamp(rhos, max=self.rho_bar)
            clipped_cs = torch.clamp(rhos, max=self.c_bar)

            next_state_values = next_state_values * (1.0 - terminals_tensor)
            td_target = rewards_tensor + self.gamma * next_state_values
            deltas = clipped_rhos * (td_target - state_values_detached)

            vs = torch.zeros_like(rewards_tensor, device=self.device)
            acc = torch.zeros(B, device=self.device)

            for t in reversed(range(T)):
                discount = self.gamma * clipped_cs[:, t] * (1.0 - dones_tensor[:, t])
                acc = deltas[:, t] + discount * acc
                vs[:, t] = state_values_detached[:, t] + acc

            next_vs = torch.zeros_like(vs, device=self.device)
            if T > 1:
                done_t = dones_tensor[:, :-1].bool()
                bootstrap_vs = next_state_values[:, :-1]
                future_vs = vs[:, 1:]
                next_vs[:, :-1] = torch.where(done_t, bootstrap_vs, future_vs)
            next_vs[:, -1] = next_state_values[:, -1]

            bootstrap_value = self.gamma * (1.0 - terminals_tensor) * next_vs
            value_residual = bootstrap_value - state_values_detached
            pg_advantages = clipped_rhos * (rewards_tensor + value_residual)

        actor_loss = -(new_log_probs * pg_advantages).mean()
        critic_loss = F.mse_loss(state_values, vs)
        entropy_loss = dist_entropy.mean()

        loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy_loss

        value_error_var = torch.var(vs - state_values.detach())
        return_var = torch.var(vs)
        explained_var = 1 - value_error_var / (return_var + 1e-8)
        rho_mean = clipped_rhos.mean()

        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        loss.backward(gradient=loss_scale)
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.actor_optimizer.step()
        self.critic_optimizer.step()

        # Update model version
        self.version += 1

        return {
            "log": {
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "entropy": entropy_loss.item(),
                "rho_mean": rho_mean.item(),
                "explained_var": explained_var.item(),
            },
            "memory": {"version": self.version},
            "version": self.get_version(),
            "trained_samples": int(B * T),
        }
