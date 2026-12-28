import ray
import torch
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

        # Compute GAE and the entropy-regularized actor-critic objective
        targets = self._gae(state_values, next_values, rewards, terminals, dones)
        advantages, returns, explained_var = targets
        actor_loss = -(log_probs * advantages).mean()
        critic_loss = F.mse_loss(state_values, returns)
        entropy_loss = results["dist_entropy"].mean()

        loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy_loss
        self._optimize(loss, loss_scale)

        log = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy_loss.item(),
            "explained_var": explained_var,
        }
        return self._finish_update(B * T, log)
