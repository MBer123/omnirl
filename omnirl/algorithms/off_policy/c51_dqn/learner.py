import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DQNLearner
from omnirl.networks import CategoricalQNetwork


@ray.remote
class Learner(DQNLearner):
    """
    C51 learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        lr: Learning rate for the q net optimizer.
        max_grad_norm: Maximum gradient norm used for clipping.
        num_atoms: Number of atoms for C51.
        v_min: Minimum support value.
        v_max: Maximum support value.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    network_type = CategoricalQNetwork

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 0.0003,
        max_grad_norm: float = 10.0,
        num_atoms: int = 51,
        v_min: float = -100,
        v_max: float = 100,
        device: str = "cpu",
        seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        network_kwargs = {**network_kwargs, "num_atoms": num_atoms}
        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            network_kwargs=network_kwargs,
            ckpt_dir=ckpt_dir,
            gamma=gamma,
            tau=tau,
            lr=lr,
            max_grad_norm=max_grad_norm,
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        self.support = torch.linspace(v_min, v_max, num_atoms, device=self.device)

    def _projection(self, next_dist, rewards, discounts):
        """Project Bellman-updated distribution onto fixed C51 support."""
        tz = rewards[:, None] + discounts[:, None] * self.support
        tz = tz.clamp(self.v_min, self.v_max)

        b = ((tz - self.v_min) / self.delta_z).clamp(0, self.support.numel() - 1)
        lower = b.floor().long()
        upper = b.ceil().long()

        lower_weight = next_dist * (upper.float() - b)
        upper_weight = next_dist * (b - lower.float())

        proj_dist = torch.zeros_like(next_dist)
        proj_dist.scatter_add_(1, lower, lower_weight)
        proj_dist.scatter_add_(1, upper, upper_weight)

        same_atom = lower == upper
        proj_dist.scatter_add_(1, lower, next_dist * same_atom.float())

        return proj_dist

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        states, actions, rewards, next_states, terminals = self._prepare_batch(batch)
        q_logits, next_q_logits, _ = self._q_values(states, next_states, batch)
        batch_size = rewards.numel()
        batch_indices = torch.arange(batch_size, device=self.device)

        with torch.no_grad():
            # Compute target distribution using the target network
            next_q_probabilities = F.softmax(next_q_logits, dim=-1)

            # Greedy action by expectation over support
            next_q_contributions = next_q_probabilities * self.support.view(1, 1, -1)
            next_q_values = next_q_contributions.sum(dim=-1)
            next_actions = next_q_values.argmax(dim=-1)

            # Get next-action distribution from target network
            next_dist = next_q_probabilities[batch_indices, next_actions]

            # Bellman projection
            rewards, discounts, next_dist = self._n_step(batch, rewards, next_dist)
            discounts = discounts * (~terminals).float()
            target_dist = self._projection(next_dist, rewards, discounts)

        # Online network logits for current states
        action_logits = q_logits[batch_indices, actions]
        action_log_probs = F.log_softmax(action_logits, dim=-1)

        # Cross-entropy loss
        loss = -(target_dist * action_log_probs).sum(dim=-1).mean()

        self._optimize_q(loss, batch_size)
        self._soft_update(self.q_eval, self.q_target)
        return self._finish_update(batch_size, {"loss": loss.item()}, memory={})
