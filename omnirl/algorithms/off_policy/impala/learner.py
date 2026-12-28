import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import StochasticLearner


@ray.remote
class Learner(StochasticLearner):
    """
    IMPALA learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        ent_coef: Entropy regularization coefficient used to encourage exploration.
        vf_coef: Coefficient for the critic loss in the total optimization objective.
        rho_bar: Clipping threshold for importance sampling ratios in V-trace.
        c_bar: Clipping threshold for trace coefficients in V-trace.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for each critic optimizer.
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
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        rho_bar: float = 1.0,
        c_bar: float = 1.0,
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
        self.rho_bar = rho_bar
        self.c_bar = c_bar

    def learn(self, batch):
        """Sample a batch from rollout buffer and update actor and critic networks."""
        tensors = self._prepare_batch(batch)
        observations, actions, rewards, terminals, dones = tensors
        initial_states = batch.get("initial_hidden_states")
        B, T = rewards.shape
        loss_scale = self._loss_scales(B * T)[0]

        # Evaluate the current policy and bootstrap the next states
        outputs = self._rollout_outputs(observations, dones, initial_states)
        output, flat_states, flat_next_states = outputs
        flat_actions = {name: action.flatten(0, 1) for name, action in actions.items()}
        results = self._evaluate_action(output, flat_actions)
        log_probs = results["log_probs"].view(B, T)
        state_values = self.train_critic(flat_states).view(B, T)
        with torch.no_grad():
            next_values = self.critic(flat_next_states).view(B, T)

        # Compute V-trace, bootstrapping truncations but stopping the trace at resets
        with torch.no_grad():
            old_log_probs = torch.as_tensor(batch["log_probs"], device=self.device)
            rhos = (log_probs - old_log_probs).exp()
            clipped_rhos = rhos.clamp_max(self.rho_bar)
            clipped_cs = rhos.clamp_max(self.c_bar)

            next_values = next_values * (1.0 - terminals)
            td_target = rewards + self.gamma * next_values
            deltas = clipped_rhos * (td_target - state_values)
            discounts = self.gamma * clipped_cs * (1.0 - dones)
            vs = state_values + self._discounted_sum(deltas, discounts)

            next_vs = next_values.clone()
            reset = dones[:, :-1].bool()
            next_vs[:, :-1] = torch.where(reset, next_values[:, :-1], vs[:, 1:])
            bootstrap = self.gamma * (1.0 - terminals) * next_vs
            pg_advantages = clipped_rhos * (rewards + (bootstrap - state_values))

        actor_loss = -(log_probs * pg_advantages).mean()
        critic_loss = F.mse_loss(state_values, vs)
        entropy_loss = results["dist_entropy"].mean()
        loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy_loss
        self._optimize(loss, loss_scale)

        unbiased = vs.numel() > 1
        value_error_var = torch.var(vs - state_values.detach(), unbiased=unbiased)
        return_var = torch.var(vs, unbiased=unbiased)
        explained_var = 1 - value_error_var / (return_var + 1e-8)
        log = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy_loss.item(),
            "rho_mean": clipped_rhos.mean().item(),
            "explained_var": explained_var.item(),
        }
        return self._finish_update(B * T, log)
