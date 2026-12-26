import copy
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import torch
import torch.distributed as torch_dist
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
from torch.nn.parallel import DistributedDataParallel as DDP

from omnirl.networks import (
    DeterministicActorNetwork,
    QCriticNetwork,
    StochasticActorNetwork,
    ValueCriticNetwork,
)
from omnirl.networks.base import Encoder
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

    def _wrap_ddp(self, network):
        """Wrap the network in DDP if distributed training is enabled."""
        if not self.is_distributed:
            return network

        ddp_kwargs = {"device_ids": [0]} if self.device.type == "cuda" else {}
        return DDP(network, **ddp_kwargs)

    def _init_encoder(self, obs_spec, network_kwargs, actor_lr, critic_lr, encoder_lr):
        """Initialize the shared encoder and return the input spec for both heads."""
        self.encoder = None
        self.train_encoder = None
        self.encoder_optimizer = None

        encoders = network_kwargs.get("encoders")
        if not encoders:
            return obs_spec

        self.encoder = Encoder(obs_spec, encoders).to(self.device)
        self.encoder.train()
        self.train_encoder = self.encoder
        encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
        if encoder_params:
            self.train_encoder = self._wrap_ddp(self.encoder)
            if encoder_lr is None:
                encoder_lr = actor_lr if self.encoder_grad == "actor" else critic_lr
            self.encoder_optimizer = optim.Adam(encoder_params, lr=encoder_lr)

        return self.encoder.output_dim

    def _detach_shared_features(self, features):
        """Route actor and critic gradients through the same shared tensor."""
        shared = features.detach().requires_grad_(features.requires_grad)
        actor_input = critic_input = shared
        if self.encoder_grad == "actor":
            critic_input = shared.detach()
        elif self.encoder_grad == "critic":
            actor_input = shared.detach()

        return shared, actor_input, critic_input

    @staticmethod
    def _state_dict(model):
        """Return the model state as detached CPU tensors."""
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    def _observation_tensors(self, observations):
        """Transfer observations in their original dtype before converting to float."""
        states = {}
        for name, values in observations.items():
            states[name] = torch.tensor(values, device=self.device).float()
        return states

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
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_builder: Constructor for the online Q-network.
        network_kwargs: Keyword arguments used to build the network.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target network.
        lr: Learning rate for the q net optimizer.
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
        network_builder: Callable[..., torch.nn.Module],
        network_kwargs: dict,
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
        self.action_spec = action_spec
        self.gamma = gamma
        self.tau = tau
        self.max_grad_norm = max_grad_norm

        # Initialize online network and target network
        network_kwargs = network_kwargs.copy()
        layer_type = network_kwargs.pop("layer_type")
        q_net = network_builder(
            input_spec=obs_spec,
            action_spec=action_spec,
            layer_type=layer_type,
            network_kwargs=network_kwargs,
        )

        self.q_eval = q_net.to(self.device)
        self.q_target = copy.deepcopy(self.q_eval).to(self.device)

        self.q_eval.train()
        self.q_target.eval()

        self.train_q_eval = self._wrap_ddp(self.q_eval)
        if self.is_distributed:
            self.q_target.load_state_dict(self.q_eval.state_dict())

        # Initialize optimizer
        self.optimizer = optim.Adam(self.q_eval.parameters(), lr=lr)

    def _prepare_batch(self, batch):
        """Convert replay fields to tensors and encode the joint discrete action."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])

        actions_tensor = None
        for name, spec in self.action_spec.items():
            values = batch["actions"][name]
            action = torch.tensor(values, dtype=torch.long, device=self.device)
            if actions_tensor is None:
                actions_tensor = action
            else:
                actions_tensor = actions_tensor * spec["n"] + action

        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)
        return states, actions_tensor, rewards_tensor, next_states, terminals_tensor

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
        num_steps = dones.size(1)
        for t in range(num_steps):
            observations = {}
            next_obs = {}
            for name, obs in states.items():
                observations[name] = obs[:, t]
                next_obs[name] = next_states[name][:, t]

            values, hidden = self.train_q_eval(observations, hidden)
            predictions.append(values)
            with torch.no_grad():
                _, target = self.q_target(observations, target)
                next_values = next_q_fn(next_obs, hidden, target)
                successors.append(next_values)

            if t + 1 < num_steps:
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
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for each critic optimizer.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Whether the actor, critic or both update the shared encoder.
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
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        tau: float = 0.005,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        encoder_lr: float | None = None,
        encoder_grad: str = "both",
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
        self.encoder_grad = encoder_grad

        # Initialize shared encoder
        input_spec = self._init_encoder(
            obs_spec,
            network_kwargs,
            actor_lr,
            critic_lr,
            encoder_lr,
        )
        self.target_encoder = None
        if self.encoder is not None:
            self.target_encoder = copy.deepcopy(self.encoder).to(self.device)
            self.target_encoder.eval()

        # Initialize actor and target actor
        actor_kwargs = network_kwargs["actor"].copy()
        actor_layer_type = actor_kwargs.pop("layer_type")
        actor = DeterministicActorNetwork(
            input_spec=input_spec,
            action_spec=action_spec,
            layer_type=actor_layer_type,
            network_kwargs=actor_kwargs,
        )

        self.actor = actor.to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)

        self.actor.train()
        self.target_actor.eval()

        self.train_actor = self._wrap_ddp(self.actor)
        if self.is_distributed:
            self.target_actor.load_state_dict(self.actor.state_dict())

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        self.recurrent = self.actor.recurrent or encoder_recurrent

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)

        # Initialize critics and their target networks
        critic_kwargs = network_kwargs["critic"].copy()
        critic_layer_type = critic_kwargs.pop("layer_type")
        for name in critic_names:
            critic = QCriticNetwork(
                input_spec=input_spec,
                action_spec=action_spec,
                layer_type=critic_layer_type,
                network_kwargs=critic_kwargs,
            )

            critic = critic.to(self.device)
            target_critic = copy.deepcopy(critic).to(self.device)

            critic.train()
            target_critic.eval()

            train_critic = self._wrap_ddp(critic)
            if self.is_distributed:
                target_critic.load_state_dict(critic.state_dict())

            critic_optimizer = optim.Adam(critic.parameters(), lr=critic_lr)
            setattr(self, name, critic)
            setattr(self, f"target_{name}", target_critic)
            setattr(self, f"train_{name}", train_critic)
            setattr(self, f"{name}_optimizer", critic_optimizer)

    def _prepare_batch(self, batch):
        """Convert replay fields to tensors for continuous actions."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])
        field_args = {"dtype": torch.float32, "device": self.device}

        actions = {}
        for name, action in batch["actions"].items():
            actions[name] = torch.tensor(action, **field_args)

        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)
        return states, actions, rewards_tensor, next_states, terminals_tensor

    def _update_network_parameters(self, source_net, target_net):
        """Soft-update target network parameters from online network parameters."""
        with torch.no_grad():
            zip_params = zip(source_net.parameters(), target_net.parameters())
            for source_params, target_params in zip_params:
                params = self.tau * source_params + (1 - self.tau) * target_params
                target_params.data.copy_(params)

    def get_weights(self):
        """Export actor and shared encoder weights for the policy."""
        weights = self._state_dict(self.actor)
        if self.encoder is not None:
            for name, value in self._state_dict(self.encoder).items():
                weights[f"encoder.{name}"] = value
        return weights

    def _sequence_actions(self, states, next_states, dones, initial_states, train=True):
        """Return policy actions and any shared features needed by the critic."""

        def to_network_layout(state):
            tensor = torch.tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        network = self.train_encoder if encoder_recurrent else self.train_actor
        target_network = self.target_encoder if encoder_recurrent else self.target_actor
        encode_first = self.encoder is not None and not encoder_recurrent
        if encode_first:
            features = self.train_encoder(states)
            with torch.no_grad():
                target_features = self.target_encoder(states)
                next_states = self.target_encoder(next_states)
            shared, states, critic_input = self._detach_shared_features(features)

        run_online = train or encoder_recurrent
        hidden = tree_map(to_network_layout, initial_states)
        target = hidden
        outputs = []
        next_outputs = []
        num_steps = dones.size(1)
        for t in range(num_steps):
            observations = tree_map(lambda value: value[:, t], states)
            target_obs = target_features[:, t] if encode_first else observations
            next_obs = tree_map(lambda value: value[:, t], next_states)

            if run_online:
                output, hidden = network(observations, hidden)
                outputs.append(output)
            with torch.no_grad():
                _, target = target_network(target_obs, target)
                next_output, _ = target_network(next_obs, target)
                next_outputs.append(next_output)

            if t + 1 < num_steps:
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    if run_online:
                        hidden = self.actor.reset_hidden_states(hidden, rows)
                    target = self.target_actor.reset_hidden_states(target, rows)

        def flatten_steps(*steps):
            return torch.stack(steps, dim=1).flatten(0, 1)

        if encoder_recurrent:
            features = flatten_steps(*outputs)
            next_states = flatten_steps(*next_outputs)
            shared, actor_input, critic_input = self._detach_shared_features(features)
            actions = self.train_actor(actor_input) if train else None
            with torch.no_grad():
                next_actions = self.target_actor(next_states)
        else:
            actions = tree_map(flatten_steps, *outputs) if train else None
            next_actions = tree_map(flatten_steps, *next_outputs)

        if self.encoder is not None:
            return actions, next_actions, features, shared, critic_input, next_states
        return actions, next_actions

    def load_model(self, model_path):
        """Load actor from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load actor network
        if self.encoder is not None:
            encoder_weights = {}
            for name in self.encoder.state_dict():
                encoder_weights[name] = state_dict.pop(f"encoder.{name}")
            self.encoder.load_state_dict(encoder_weights)
        self.actor.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))


class StochasticLearner(BaseLearner):
    """
    Shared learner for a stochastic actor and a value critic.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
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
        self.action_spec = action_spec
        self.max_grad_norm = max_grad_norm
        self.encoder_grad = encoder_grad

        # Initialize shared encoder
        input_spec = self._init_encoder(
            obs_spec,
            network_kwargs,
            actor_lr,
            critic_lr,
            encoder_lr,
        )

        # Initialize actor and critic networks
        actor_kwargs = network_kwargs["actor"].copy()
        critic_kwargs = network_kwargs["critic"].copy()
        actor_layer_type = actor_kwargs.pop("layer_type")
        critic_layer_type = critic_kwargs.pop("layer_type")
        log_std_min = actor_kwargs.pop("log_std_min", -20.0)
        log_std_max = actor_kwargs.pop("log_std_max", 2.0)

        actor = StochasticActorNetwork(
            input_spec=input_spec,
            action_spec=action_spec,
            layer_type=actor_layer_type,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            network_kwargs=actor_kwargs,
        )
        critic = ValueCriticNetwork(
            input_spec=input_spec,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        self.actor.train()
        self.critic.train()

        self.train_actor = self._wrap_ddp(self.actor)
        self.train_critic = self._wrap_ddp(self.critic)

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        self.recurrent = self.actor.recurrent or encoder_recurrent

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

    def _prepare_batch(self, batch):
        """Convert rollout fields to tensors and flatten critic inputs."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])
        flat_states = {}
        flat_next_states = {}
        for name, values in states.items():
            flat_states[name] = values.flatten(0, 1)
            flat_next_states[name] = next_states[name].flatten(0, 1)

        actions = {}
        for name, values in batch["actions"].items():
            actions[name] = torch.tensor(values, device=self.device)

        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)
        dones_tensor = torch.tensor(batch["dones"], device=self.device)

        terminals_tensor = terminals_tensor.float()
        dones_tensor = dones_tensor.float()

        observations = states, flat_states, flat_next_states
        return observations, actions, rewards_tensor, terminals_tensor, dones_tensor

    def get_weights(self):
        """Export actor and shared encoder weights for the policy."""
        weights = self._state_dict(self.actor)
        if self.encoder is not None:
            for name, value in self._state_dict(self.encoder).items():
                weights[f"encoder.{name}"] = value
        return weights

    def _actor_outputs(self, states, dones, initial_states, next_states=None, act=True):
        """Return actor predictions and any recurrent features for the critic."""
        if not self.recurrent:
            flat_states = tree_map(lambda value: value.flatten(0, 1), states)
            return self.train_actor(flat_states)

        def to_network_layout(state):
            tensor = torch.as_tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        hidden = None
        if initial_states is not None:
            hidden = tree_map(to_network_layout, initial_states)

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        network = self.train_encoder if encoder_recurrent else self.train_actor
        encode_next = encoder_recurrent and next_states is not None
        if encode_next:
            next_states = tree_map(lambda x: x.unflatten(0, dones.shape), next_states)
            next_outputs = []

        outputs = []
        num_steps = dones.size(1)
        for t in range(num_steps):
            observations = tree_map(lambda value: value[:, t], states)
            output, hidden = network(observations, hidden)
            outputs.append(output)
            if encode_next:
                with torch.no_grad():
                    next_obs = tree_map(lambda value: value[:, t], next_states)
                    next_output, _ = self.encoder(next_obs, hidden)
                    next_outputs.append(next_output)

            if t + 1 < num_steps:
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    hidden = self.actor.reset_hidden_states(hidden, rows=rows)

        if encoder_recurrent:
            features = torch.stack(outputs, 1).flatten(0, 1)
            next_features = None
            if encode_next:
                next_features = torch.stack(next_outputs, 1).flatten(0, 1)
            states = features.detach() if self.encoder_grad == "critic" else features
            output = self.train_actor(states) if act else None
            return output, features, next_features

        return tree_map(lambda *steps: torch.stack(steps, 1).flatten(0, 1), *outputs)

    def _evaluate_action(self, output, actions_tensor):
        """Evaluate action log probabilities and entropies under the current policy."""
        log_probs = []
        entropies = []
        for name, spec in self.action_spec.items():
            params = output[name]
            action = actions_tensor[name]
            if spec["type"] == "continuous":
                action_mean = params["mean"]
                action_log_std = params["log_std"]
                action_std = action_log_std.exp()
                dist = Normal(action_mean, action_std)

                dist_entropy = dist.entropy()
                dist_entropy = dist_entropy.reshape(action.shape[0], -1).sum(dim=-1)
                log_prob = dist.log_prob(action)
                log_prob = log_prob.reshape(action.shape[0], -1).sum(dim=-1)
            else:
                dist = Categorical(logits=params["logits"])
                dist_entropy = dist.entropy()
                log_prob = dist.log_prob(action)

            if len(self.action_spec) == 1:
                return {"log_probs": log_prob, "dist_entropy": dist_entropy}
            log_probs.append(log_prob)
            entropies.append(dist_entropy)

        return {
            "log_probs": torch.stack(log_probs).sum(dim=0),
            "dist_entropy": torch.stack(entropies).sum(dim=0),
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
        if self.encoder is not None:
            ckpt["encoder"] = self._state_dict(self.encoder)
        if self.encoder_optimizer is not None:
            ckpt["encoder_optimizer"] = self.encoder_optimizer.state_dict()
        torch.save(ckpt, path)

        eval_path = os.path.join(self.ckpt_dir, f"agent_{self.version}.pth")
        torch.save(self.get_weights(), eval_path)

    def load_checkpoint(self):
        """Load actor, critic and optimizer from checkpoint file."""
        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        ckpt = torch.load(path, map_location=self.device)

        # Load actor and critic networks
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if self.encoder is not None:
            self.encoder.load_state_dict(ckpt["encoder"])

        # Load optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.load_state_dict(ckpt["encoder_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}

    def load_model(self, model_path):
        """Load actor from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load actor network
        if self.encoder is not None:
            encoder_weights = {}
            for name in self.encoder.state_dict():
                encoder_weights[name] = state_dict.pop(f"encoder.{name}")
            self.encoder.load_state_dict(encoder_weights)
        self.actor.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))


class SoftActorCriticLearner(BaseLearner):
    """
    Shared learner for SAC and TQC with per-field temperature tuning.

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

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float | dict = 0.1,
        target_entropy: dict | None = None,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        alpha_lr: float = 0.0003,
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
        self.action_spec = action_spec
        self.encoder_grad = encoder_grad

        # Initialize shared encoder
        self.input_spec = self._init_encoder(
            obs_spec,
            network_kwargs,
            actor_lr,
            critic_lr,
            encoder_lr,
        )
        self.target_encoder = None
        if self.encoder is not None:
            self.target_encoder = copy.deepcopy(self.encoder).to(self.device)
            self.target_encoder.eval()

        # Initialize actor network
        actor_kwargs = network_kwargs["actor"].copy()
        actor_layer_type = actor_kwargs.pop("layer_type")
        log_std_min = actor_kwargs.pop("log_std_min", -20.0)
        log_std_max = actor_kwargs.pop("log_std_max", 2.0)

        actor = StochasticActorNetwork(
            input_spec=self.input_spec,
            action_spec=action_spec,
            layer_type=actor_layer_type,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            network_kwargs=actor_kwargs,
        )
        self.actor = actor.to(self.device)
        self.actor.train()
        self.train_actor = self._wrap_ddp(self.actor)

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        self.recurrent = self.actor.recurrent or encoder_recurrent

        # Initialize temperature
        temperatures = []
        targets = []
        for name, spec in self.action_spec.items():
            temperatures.append(alpha[name] if isinstance(alpha, dict) else alpha)
            if target_entropy is not None:
                targets.append(target_entropy[name])
            elif spec["type"] == "continuous":
                targets.append(-math.prod(spec["shape"]))
            else:
                targets.append(0.6 * math.log(spec["n"]))

        options = {"dtype": torch.float32, "device": self.device}
        self.target_entropy = torch.tensor(targets, **options)
        values = torch.tensor(temperatures, **options)
        self.log_alpha = values.log().requires_grad_()

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

    def _prepare_batch(self, batch):
        """Convert replay fields and encode joint discrete action indices."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])

        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)
        rewards_tensor = rewards_tensor.reshape(-1, 1)
        terminals_tensor = terminals_tensor.flatten()
        batch_size = rewards_tensor.numel()

        actions = {}
        indices = None
        for name, spec in self.action_spec.items():
            action = torch.tensor(batch["actions"][name], device=self.device)
            if spec["type"] == "continuous":
                actions[name] = action.float().reshape(batch_size, *spec["shape"])
            else:
                action = action.long().reshape(batch_size, 1)
                indices = action if indices is None else indices * spec["n"] + action

        return states, actions, indices, rewards_tensor, next_states, terminals_tensor

    def _update_network_parameters(self, source_net, target_net):
        """Soft-update target network parameters from online network parameters."""
        with torch.no_grad():
            zip_params = zip(source_net.parameters(), target_net.parameters())
            for source_params, target_params in zip_params:
                params = self.tau * source_params + (1 - self.tau) * target_params
                target_params.data.copy_(params)

    def get_weights(self):
        """Export actor and shared encoder weights for the policy."""
        weights = self._state_dict(self.actor)
        if self.encoder is not None:
            for name, value in self._state_dict(self.encoder).items():
                weights[f"encoder.{name}"] = value
        return weights

    def _sequence_outputs(self, states, next_states, dones, initial_states):
        """Return policy outputs and any shared features needed by the critics."""

        def to_network_layout(state):
            tensor = torch.tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent
        train_network = self.train_encoder if encoder_recurrent else self.train_actor
        network = self.encoder if encoder_recurrent else self.actor
        hidden = tree_map(to_network_layout, initial_states)
        target = hidden
        outputs = []
        next_outputs = []
        target_outputs = []
        for t in range(dones.size(1)):
            observations = tree_map(lambda value: value[:, t], states)
            next_obs = tree_map(lambda value: value[:, t], next_states)
            output, hidden = train_network(observations, hidden)
            outputs.append(output)
            with torch.no_grad():
                next_output, _ = network(next_obs, hidden)
                next_outputs.append(next_output)
                if encoder_recurrent:
                    _, target = self.target_encoder(observations, target)
                    target_output, _ = self.target_encoder(next_obs, target)
                    target_outputs.append(target_output)

            if t + 1 < dones.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    hidden = self.actor.reset_hidden_states(hidden, rows)
                    if encoder_recurrent:
                        target = self.actor.reset_hidden_states(target, rows)

        def flatten_steps(*steps):
            return torch.stack(steps, dim=1).flatten(0, 1)

        if encoder_recurrent:
            features = flatten_steps(*outputs)
            next_features = flatten_steps(*next_outputs)
            target_features = flatten_steps(*target_outputs)
            shared, actor_input, critic_input = self._detach_shared_features(features)
            output = self.train_actor(actor_input)
            with torch.no_grad():
                next_output = self.actor(next_features)
            return output, next_output, features, shared, critic_input, target_features

        outputs = tree_map(flatten_steps, *outputs)
        next_outputs = tree_map(flatten_steps, *next_outputs)
        return outputs, next_outputs

    def _sample_actions(self, output, reparameterize):
        """Return continuous samples, joint discrete weights and per-field E[log pi]."""
        actions = {}
        joint_probs = None
        expected_logs = []
        for name, spec in self.action_spec.items():
            params = output[name]
            if spec["type"] == "continuous":
                dist = Normal(params["mean"], params["log_std"].exp())
                sample = dist.rsample() if reparameterize else dist.sample()
                action = torch.tanh(sample)
                actions[name] = action
                correction = torch.log(1 - action.pow(2) + 1e-6)
                logs = dist.log_prob(sample) - correction
                logs = logs.reshape(logs.shape[0], -1)
                expected_logs.append(logs.sum(dim=-1, keepdim=True))
            else:
                logs = F.log_softmax(params["logits"], dim=-1)
                probs = logs.exp()
                expected_logs.append((probs * logs).sum(dim=-1, keepdim=True))
                if joint_probs is None:
                    joint_probs = probs
                else:
                    joint = joint_probs.unsqueeze(-1) * probs.unsqueeze(1)
                    joint_probs = joint.flatten(1)

        if joint_probs is None:
            joint_probs = 1.0
        if len(expected_logs) == 1:
            return actions, joint_probs, expected_logs[0]
        return actions, joint_probs, torch.cat(expected_logs, dim=-1)

    def load_model(self, model_path):
        """Load actor from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load actor network
        if self.encoder is not None:
            encoder_weights = {}
            for name in self.encoder.state_dict():
                encoder_weights[name] = state_dict.pop(f"encoder.{name}")
            self.encoder.load_state_dict(encoder_weights)
        self.actor.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))
