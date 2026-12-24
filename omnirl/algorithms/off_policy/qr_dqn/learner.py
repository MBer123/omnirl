from functools import partial

import ray
import torch
import torch.nn as nn

from omnirl.algorithms.base.learner import DQNLearner
from omnirl.networks import QuantileCriticNetwork


@ray.remote
class Learner(DQNLearner):
    """
    QR-DQN learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target network.
        lr: Learning rate for the q net optimizer.
        max_grad_norm: Maximum gradient norm used for clipping.
        num_quantiles: Number of quantiles.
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
        lr: float = 0.0003,
        max_grad_norm: float = 10.0,
        num_quantiles: int = 25,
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
            network_builder=partial(QuantileCriticNetwork, num_quantiles=num_quantiles),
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
        self.num_quantiles = num_quantiles

    def _quantile_huber_loss(self, current_quantiles, target_quantiles):
        """Compute the quantile Huber loss."""
        td = target_quantiles.unsqueeze(1) - current_quantiles.unsqueeze(2)
        abs_td = td.abs()

        huber = torch.where(abs_td <= 1.0, 0.5 * td.pow(2), abs_td - 0.5)

        arange = torch.arange(self.num_quantiles, device=self.device)
        taus = ((arange + 0.5) / self.num_quantiles).view(1, self.num_quantiles, 1)

        loss = torch.abs(taus - (td.detach() < 0).float()) * huber
        return loss.sum(dim=2).mean()

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        tensors = self._prepare_batch(batch)
        states, actions_tensor, rewards_tensor, next_states, terminals_tensor = tensors

        if self.q_eval.recurrent:
            dones = torch.tensor(batch["dones"], device=self.device)
            quantiles, next_quantiles = self._sequence_q_values(
                states=states,
                next_states=next_states,
                dones=dones,
                initial_states=batch["initial_hidden_states"],
                next_q_fn=self._target_q_values,
            )
            quantiles = quantiles.flatten(0, 1)
            next_quantiles = next_quantiles.flatten(0, 1)
            actions_tensor = actions_tensor.flatten()
            rewards_tensor = rewards_tensor.flatten()
            terminals_tensor = terminals_tensor.flatten()
        else:
            with torch.no_grad():
                next_quantiles = self.q_target(next_states)
            quantiles = self.train_q_eval(states)

        batch_size = rewards_tensor.numel()
        loss_scale = self._loss_scales(batch_size)[0]
        batch_indices = torch.arange(batch_size, device=self.device)

        with torch.no_grad():
            # Compute target quantiles using the target network
            next_q_values = next_quantiles.mean(dim=-1)
            next_actions = next_q_values.argmax(dim=-1)
            next_action_quantiles = next_quantiles[batch_indices, next_actions]

            # Bellman target quantiles
            rewards = rewards_tensor.unsqueeze(1)
            discount_mask = (~terminals_tensor).float().unsqueeze(1)

            next_quantile_targets = self.gamma * discount_mask * next_action_quantiles
            target_quantiles = rewards + next_quantile_targets

        # Quantiles predicted by online network
        quantiles = quantiles[batch_indices, actions_tensor]

        # Quantile Huber loss
        loss = self._quantile_huber_loss(quantiles, target_quantiles)

        # Optimize the online network
        self.optimizer.zero_grad()
        loss.backward(gradient=loss_scale)
        nn.utils.clip_grad_norm_(self.q_eval.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Soft update target network
        self._update_network_parameters(self.q_eval, self.q_target)

        # Update model version
        self.version += 1

        return {
            "log": {"loss": loss.item()},
            "memory": {},
            "version": self.get_version(),
            "trained_samples": int(batch_size),
        }
