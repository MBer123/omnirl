import copy
import os
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import torch
import torch.distributed as torch_dist
import torch.optim as optim
from torch.distributions import Categorical, Normal
from torch.nn.parallel import DistributedDataParallel as DDP

from omnirl.networks import (
    DeterministicActorNetwork,
    QCriticNetwork,
    StochasticActorNetwork,
    ValueCriticNetwork,
)
from omnirl.utils import set_global_seed, tree_map


class BaseLearner(ABC):
    """
    Shared learner interface used by the training runner.

    Args:
        seed: Random seed used to ensure consistent results across runs.
        ckpt_dir: Directory path to save model checkpoints.
        device: Torch device to run the networks on.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def __init__(
        self,
        seed: int | None = None,
        ckpt_dir: str = "checkpoints",
        device: str = "cpu",
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        # Limit PyTorch CPU threads
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        # Initialize random seed
        if seed is not None:
            set_global_seed(seed)

        # Create checkpoint directory
        self.ckpt_dir = ckpt_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize distributed training
        self.rank = rank
        self.is_distributed = world_size > 1

        if self.is_distributed and not torch_dist.is_initialized():
            backend = "nccl" if self.device.type == "cuda" else "gloo"
            torch_dist.init_process_group(
                backend=backend,
                init_method=f"tcp://{master_addr}:{master_port}",
                rank=self.rank,
                world_size=world_size,
            )

        # Initialize model version
        self.version = 0

    @staticmethod
    def _state_dict(model):
        """Return the model state as detached CPU tensors."""
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    def _loss_scales(self, batch_size, num_minibatches=1):
        """Weight each local mean by world_size * local_count / global_count."""
        sizes = [batch_size]
        if self.is_distributed:
            local = torch.tensor([batch_size], device=self.device)
            world_size = torch_dist.get_world_size()
            counts = [torch.empty_like(local) for _ in range(world_size)]
            torch_dist.all_gather(counts, local)
            sizes = torch.cat(counts).tolist()

        num_minibatches = min(num_minibatches, min(sizes))
        if min(sizes) == max(sizes):
            return [None] * num_minibatches

        splits = [divmod(size, num_minibatches) for size in sizes]
        local_base, local_extra = divmod(batch_size, num_minibatches)
        scales = []
        for i in range(num_minibatches):
            local_count = local_base + (i < local_extra)
            total_count = sum(base + (i < extra) for base, extra in splits)
            scales.append(len(sizes) * local_count / total_count)
        return torch.tensor(scales, device=self.device).unbind()

    @abstractmethod
    def get_weights(self) -> dict:
        """Export policy weights as detached CPU tensors."""
        raise NotImplementedError

    def get_version(self):
        """Return the current model version."""
        return self.version

    @abstractmethod
    def learn(self, batch: dict) -> dict:
        """Update from a batch and return log, memory, version and trained_samples."""
        raise NotImplementedError

    def learn_from_batches(self, *batches: dict) -> dict:
        """Train once and return one feedback dict per source buffer, in batch order."""
        if len(batches) == 1:
            info = self.learn(batches[0])
            return {**info, "memory": [info["memory"]]}

        merged = {}
        for name in batches[0].keys():
            parts = [batch[name] for batch in batches]
            merged[name] = tree_map(lambda *arrays: np.concatenate(arrays), *parts)

        info = self.learn(merged)
        buffer_infos = []
        start = 0
        for batch in batches:
            end = start + len(batch["rewards"])
            buffer_info = info["memory"].copy()
            for key, value in buffer_info.items():
                if np.ndim(value):
                    buffer_info[key] = value[start:end]
            buffer_infos.append(buffer_info)
            start = end
        return {**info, "memory": buffer_infos}

    @abstractmethod
    def save_checkpoint(self) -> None:
        """Save training state and policy weights using the learner configuration."""
        raise NotImplementedError

    @abstractmethod
    def load_checkpoint(self) -> dict:
        """Restore training state and return the restored version and weights."""
        raise NotImplementedError

    @abstractmethod
    def load_model(self, model_path: str) -> None:
        """Load policy weights and version from a configured checkpoint filename."""
        raise NotImplementedError


class DQNLearner(BaseLearner):
    """
    Initialize shared DQN training parameters, Q-networks, and optimizer.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        network_builder: Constructor for the online Q-network.
        network_kwargs: Layer type and keyword arguments for the feature network.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Weight given to online network parameters in each target update.
        lr: Learning rate for the online Q-network optimizer.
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
        state_dim: int | tuple[int, int, int],
        action_dim: int,
        network_builder: Callable[..., torch.nn.Module],
        network_kwargs: dict | None = None,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 0.0003,
        max_grad_norm: float = 10.0,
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

        # Initialize online network and target network
        network_kwargs = dict(network_kwargs or {})
        layer_type = network_kwargs.pop("layer_type")
        q_net = network_builder(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=layer_type,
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

    def _target_q_values(self, observations, _hidden, target):
        """Return the target network's successor outputs for all actions."""
        next_values, _ = self.q_target(observations, target)
        return next_values

    def _double_q_values(self, observations, hidden, target):
        """Return the target value of the online network's greedy successor action."""
        online_values, _ = self.q_eval(observations, hidden)
        next_actions = online_values.argmax(dim=-1, keepdim=True)
        next_values, _ = self.q_target(observations, target)
        return next_values.gather(-1, next_actions).squeeze(-1)

    def _sequence_q_values(self, states, next_states, dones, initial_states, next_q_fn):
        """Evaluate each fragment using the supplied successor value calculation."""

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
                next_values = next_q_fn(next_states[:, t], hidden, target)
                successors.append(next_values)

            if t + 1 < states.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    hidden = self.q_eval.reset_hidden_states(hidden, rows)
                    target = self.q_target.reset_hidden_states(target, rows)

        return torch.stack(predictions, dim=1), torch.stack(successors, dim=1)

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


class DeterministicLearner(BaseLearner):
    """
    Base learner for algorithms with a deterministic actor.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        network_kwargs: Layer types and keyword arguments for the actor and critics.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Weight given to online network parameters in each target update.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for each critic optimizer.
        critic_names: Attribute names for the online critics in this learner.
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
        network_kwargs: dict | None = None,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        tau: float = 0.005,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        critic_names: tuple[str, ...] = ("critic",),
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

        # Initialize actor and target actor
        network_kwargs = dict(network_kwargs or {})
        actor_kwargs = dict(network_kwargs.get("actor", network_kwargs))
        actor_layer_type = actor_kwargs.pop("layer_type")
        actor = DeterministicActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=actor_layer_type,
            network_kwargs=actor_kwargs,
        )

        self.actor = actor.to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)

        self.actor.train()
        self.target_actor.eval()

        ddp_kwargs = {"device_ids": [0]} if self.device.type == "cuda" else {}
        if self.is_distributed:
            self.train_actor = DDP(self.actor, **ddp_kwargs)
            self.target_actor.load_state_dict(self.actor.state_dict())
        else:
            self.train_actor = self.actor

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        # Initialize critics and their target networks
        critic_kwargs = dict(network_kwargs.get("critic", network_kwargs))
        critic_layer_type = critic_kwargs.pop("layer_type")
        for name in critic_names:
            critic = QCriticNetwork(
                state_dim=state_dim,
                action_dim=action_dim,
                layer_type=critic_layer_type,
                network_kwargs=critic_kwargs,
            )

            critic = critic.to(self.device)
            target_critic = copy.deepcopy(critic).to(self.device)

            critic.train()
            target_critic.eval()

            if self.is_distributed:
                train_critic = DDP(critic, **ddp_kwargs)
                target_critic.load_state_dict(critic.state_dict())
            else:
                train_critic = critic

            critic_optimizer = optim.Adam(critic.parameters(), lr=critic_lr)
            setattr(self, name, critic)
            setattr(self, f"target_{name}", target_critic)
            setattr(self, f"train_{name}", train_critic)
            setattr(self, f"{name}_optimizer", critic_optimizer)

    def _update_network_parameters(self, source_net, target_net):
        """Soft-update target network parameters from online network parameters."""
        with torch.no_grad():
            zip_params = zip(source_net.parameters(), target_net.parameters())
            for source_params, target_params in zip_params:
                params = self.tau * source_params + (1 - self.tau) * target_params
                target_params.data.copy_(params)

    def get_weights(self):
        """Export actor network weights."""
        return self._state_dict(self.actor)

    def _sequence_actions(self, states, next_states, dones, initial_states, train=True):
        """Return target successor actions and, when due, online actions."""

        def to_network_layout(state):
            tensor = torch.tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        hidden = tree_map(to_network_layout, initial_states)
        target = hidden
        actions = []
        next_actions = []
        for t, observations in enumerate(states.unbind(1)):
            if train:
                action, hidden = self.train_actor(observations, hidden)
                actions.append(action)
            with torch.no_grad():
                _, target = self.target_actor(observations, target)
                next_action, _ = self.target_actor(next_states[:, t], target)
                next_actions.append(next_action)

            if t + 1 < states.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    if train:
                        hidden = self.actor.reset_hidden_states(hidden, rows)
                    target = self.target_actor.reset_hidden_states(target, rows)

        actions = torch.stack(actions, dim=1).flatten(0, 1) if train else None
        next_actions = torch.stack(next_actions, dim=1).flatten(0, 1)
        return actions, next_actions

    def load_model(self, model_path):
        """Load actor from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load actor network
        self.actor.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))


class StochasticLearner(BaseLearner):
    """
    Shared learner for a stochastic actor and a value critic.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        ent_coef: Entropy regularization coefficient used to encourage exploration.
        vf_coef: Coefficient for the critic loss in the total optimization objective.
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
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.is_continuous = is_continuous
        self.max_grad_norm = max_grad_norm

        # Initialize actor and critic networks
        network_kwargs = dict(network_kwargs or {})
        actor_kwargs = dict(network_kwargs.get("actor", network_kwargs))
        critic_kwargs = dict(network_kwargs.get("critic", network_kwargs))
        actor_layer_type = actor_kwargs.pop("layer_type")
        critic_layer_type = critic_kwargs.pop("layer_type")
        log_std_min = actor_kwargs.pop("log_std_min", -20.0)
        log_std_max = actor_kwargs.pop("log_std_max", 2.0)

        actor = StochasticActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            is_continuous=is_continuous,
            layer_type=actor_layer_type,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            network_kwargs=actor_kwargs,
        )
        critic = ValueCriticNetwork(
            state_dim=state_dim,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        self.actor.train()
        self.critic.train()

        if self.is_distributed:
            ddp_kwargs = {"device_ids": [0]} if self.device.type == "cuda" else {}
            self.train_actor = DDP(self.actor, **ddp_kwargs)
            self.train_critic = DDP(self.critic, **ddp_kwargs)
        else:
            self.train_actor = self.actor
            self.train_critic = self.critic

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

    def get_weights(self):
        """Export actor network weights."""
        return self._state_dict(self.actor)

    def _actor_outputs(self, states, dones, initial_states):
        """Return actor predictions in chunk-major order for all rollout steps."""
        if not self.actor.recurrent:
            return self.train_actor(states.flatten(0, 1))

        def to_network_layout(state):
            tensor = torch.as_tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        hidden = None
        if initial_states is not None:
            hidden = tree_map(to_network_layout, initial_states)
        outputs = []
        for t, observations in enumerate(states.unbind(1)):
            output, hidden = self.train_actor(observations, hidden)
            outputs.append(output)

            if t + 1 < states.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    hidden = self.actor.reset_hidden_states(hidden, rows=rows)

        return tree_map(lambda *steps: torch.stack(steps, 1).flatten(0, 1), *outputs)

    def _evaluate_action(self, output, actions_tensor):
        """Evaluate action log probabilities and entropies under the current policy."""
        if self.is_continuous:
            action_mean, action_log_std = output

            action_std = action_log_std.exp()
            dist = Normal(action_mean, action_std)

            dist_entropy = dist.entropy().sum(dim=-1)
            log_probs = dist.log_prob(actions_tensor).sum(dim=-1)
        else:
            dist = Categorical(logits=output)

            dist_entropy = dist.entropy()
            log_probs = dist.log_prob(actions_tensor)

        return {
            "log_probs": log_probs.view(-1),
            "dist_entropy": dist_entropy.view(-1),
        }

    def save_checkpoint(self):
        """Save actor, critic and optimizer into checkpoint file."""
        if self.rank != 0:
            return

        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")

        ckpt = {
            "actor": self._state_dict(self.actor),
            "critic": self._state_dict(self.critic),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "version": self.version,
        }
        torch.save(ckpt, path)

        eval_path = os.path.join(self.ckpt_dir, f"agent_{self.version}.pth")
        torch.save(self._state_dict(self.actor), eval_path)

    def load_checkpoint(self):
        """Load actor, critic and optimizer from checkpoint file."""
        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        ckpt = torch.load(path, map_location=self.device)

        # Load actor and critic networks
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])

        # Load optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}

    def load_model(self, model_path):
        """Load actor from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load actor network
        self.actor.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))
