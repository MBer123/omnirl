import copy
import os

import ray
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from omnirl.algorithms.base import BaseLearner
from omnirl.networks import QuantileQNetwork
from omnirl.utils import tree_map


@ray.remote
class Learner(BaseLearner):
    """
    QR-DQN learner agent.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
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
        state_dim: int | tuple[int, int, int],
        action_dim: int,
        is_continuous: bool = False,
        network_kwargs: dict | None = None,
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
            seed=seed,
            ckpt_dir=ckpt_dir,
            device=device,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.gamma = gamma
        self.tau = tau
        self.max_grad_norm = max_grad_norm
        self.num_quantiles = num_quantiles

        # Initialize online network and target network
        network_kwargs = dict(network_kwargs or {})
        layer_type = network_kwargs.pop("layer_type")
        q_net = QuantileQNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=layer_type,
            num_quantiles=num_quantiles,
            network_kwargs=network_kwargs,
        )

        self.q_eval = q_net.to(self.device)
        self.q_target = copy.deepcopy(self.q_eval).to(self.device)

        self.q_eval.train()
        self.q_target.eval()

        if self.is_distributed:
            ddp_kwargs = {"device_ids": [0]} if self.device.type == "cuda" else {}
            self.train_q_eval = DDP(self.q_eval, **ddp_kwargs)
            self.q_target.load_state_dict(self.q_eval.state_dict())
        else:
            self.train_q_eval = self.q_eval

        # Initialize optimizer
        self.optimizer = optim.Adam(self.q_eval.parameters(), lr=lr)

    def _update_network_parameters(self, source_net, target_net):
        """Soft-update target network parameters from online network parameters."""
        with torch.no_grad():
            zip_params = zip(source_net.parameters(), target_net.parameters())
            for source_params, target_params in zip_params:
                params = self.tau * source_params + (1 - self.tau) * target_params
                target_params.data.copy_(params)

    def get_weights(self):
        """Export online network weights."""
        return self._state_dict(self.q_eval)

    def _quantile_huber_loss(self, current_quantiles, target_quantiles):
        """Compute the quantile Huber loss."""
        td = target_quantiles.unsqueeze(1) - current_quantiles.unsqueeze(2)
        abs_td = td.abs()

        huber = torch.where(abs_td <= 1.0, 0.5 * td.pow(2), abs_td - 0.5)

        arange = torch.arange(self.num_quantiles, device=self.device)
        taus = ((arange + 0.5) / self.num_quantiles).view(1, self.num_quantiles, 1)

        loss = torch.abs(taus - (td.detach() < 0).float()) * huber
        return loss.sum(dim=2).mean()

    def _sequence_q_values(self, states, next_states, dones, initial_states):
        """Evaluate current and successor observations along each fragment's history."""

        def to_network_layout(state):
            tensor = torch.tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        hidden = tree_map(to_network_layout, initial_states)
        target = hidden
        predictions = []
        successors = []
        for t, observations in enumerate(states.unbind(1)):
            values, hidden = self.train_q_eval(observations, hidden)
            predictions.append(values)
            with torch.no_grad():
                _, target = self.q_target(observations, target)
                next_values, _ = self.q_target(next_states[:, t], target)
                successors.append(next_values)

            if t + 1 < states.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    hidden = self.q_eval.reset_hidden_states(hidden, rows)
                    target = self.q_target.reset_hidden_states(target, rows)

        return torch.stack(predictions, dim=1), torch.stack(successors, dim=1)

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        states_tensor = torch.tensor(batch["states"], device=self.device)
        actions_tensor = torch.tensor(batch["actions"], device=self.device)
        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        next_states_tensor = torch.tensor(batch["next_states"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)

        states_tensor = states_tensor.float()
        next_states_tensor = next_states_tensor.float()

        if self.q_eval.recurrent:
            dones = torch.tensor(batch["dones"], device=self.device)
            quantiles, next_quantiles = self._sequence_q_values(
                states=states_tensor,
                next_states=next_states_tensor,
                dones=dones,
                initial_states=batch["initial_hidden_states"],
            )
            quantiles = quantiles.flatten(0, 1)
            next_quantiles = next_quantiles.flatten(0, 1)
            actions_tensor = actions_tensor.flatten()
            rewards_tensor = rewards_tensor.flatten()
            terminals_tensor = terminals_tensor.flatten()
        else:
            with torch.no_grad():
                next_quantiles = self.q_target(next_states_tensor)
            quantiles = self.train_q_eval(states_tensor)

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

    def save_checkpoint(self):
        """Save q_eval, q_target, and optimizer into checkpoint file."""
        if self.rank != 0:
            return

        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")

        ckpt = {
            "q_eval": self._state_dict(self.q_eval),
            "q_target": self._state_dict(self.q_target),
            "optimizer": self.optimizer.state_dict(),
            "version": self.version,
        }
        torch.save(ckpt, path)

        eval_path = os.path.join(self.ckpt_dir, f"agent_{self.version}.pth")
        torch.save(self._state_dict(self.q_eval), eval_path)

    def load_checkpoint(self):
        """Load q_eval, q_target, and optimizer from checkpoint file."""
        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        ckpt = torch.load(path, map_location=self.device)

        # Load both online and target network
        self.q_eval.load_state_dict(ckpt["q_eval"])
        self.q_target.load_state_dict(ckpt["q_target"])

        # Load optimizer state
        self.optimizer.load_state_dict(ckpt["optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}

    def load_model(self, model_path):
        """Load q_eval from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load online network
        self.q_eval.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))
