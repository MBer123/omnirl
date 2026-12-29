import copy
import math
import os
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.distributed as torch_dist
import torch.nn as nn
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

from .recurrent import RecurrentBatch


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

    def _make_target(self, network):
        """Copy synchronized weights and restore the recurrent device layout."""
        target = copy.deepcopy(network)
        target.to(self.device)
        target.eval()
        return target

    @staticmethod
    def _make_optimizer(parameters, lr):
        """Use batched Adam operations across the parameter tensors."""
        return optim.Adam(parameters, lr=lr, foreach=True)

    @torch.no_grad()
    def _soft_update(self, source, target):
        """Move target parameters toward the corresponding online parameters."""
        pairs = zip(source.parameters(), target.parameters(), strict=True)
        for online, frozen in pairs:
            frozen.mul_(1 - self.tau)
            frozen.add_(self.tau * online)

    @staticmethod
    def _state_dict(model):
        """Return the model state as detached CPU tensors."""
        items = model.state_dict().items()
        cpu = {k: v if v.is_cpu else v.to("cpu", non_blocking=True) for k, v in items}
        for device in {v.device for _, v in items if v.is_cuda}:
            torch.cuda.current_stream(device).synchronize()
        return cpu

    def _observation_tensors(self, observations):
        """Transfer observations in their original dtype before converting to float."""
        states = {}
        for name, values in observations.items():
            states[name] = torch.as_tensor(values, device=self.device).float()
        return states

    def _n_step(self, batch, rewards, next_values):
        """Discount replay rewards and align each bootstrap value with its endpoint."""
        if "n_steps" not in batch:
            return rewards, self.gamma, next_values

        steps = torch.as_tensor(batch["n_steps"], device=self.device)
        future = torch.as_tensor(batch["future_rewards"], device=self.device)
        powers = torch.arange(1, future.size(-1) + 1, device=self.device)
        extra = (future * self.gamma**powers).sum(dim=-1)
        rewards = rewards + extra.reshape_as(rewards)
        discounts = self.gamma ** steps.reshape_as(rewards)

        if batch.get("initial_hidden_states") is not None:
            rows = torch.arange(steps.numel(), device=self.device)
            next_values = next_values[rows + steps.flatten() - 1]
        return rewards, discounts, next_values

    def _td_target(self, batch, rewards, terminals, next_values):
        """Compute one-step or multi-step TD targets for replay samples."""
        rewards, discounts, next_values = self._n_step(batch, rewards, next_values)
        next_values[terminals] = 0.0
        return rewards + discounts * next_values

    def _loss_scales(self, batch_size, num_minibatches=1):
        """Weight each local mean by world_size * local_count / global_count."""
        if not self.is_distributed:
            return [None] * min(num_minibatches, batch_size)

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

    def _finish_update(self, batch_size, log, memory=None):
        """Advance the model version and return metrics and buffer feedback."""
        self.version += 1
        return {
            "log": log,
            "memory": {"version": self.version} if memory is None else memory,
            "version": self.version,
            "trained_samples": batch_size,
        }

    def _save_checkpoint(self, items):
        """Save training state and export the policy weights on the first rank."""
        if self.rank != 0:
            return

        checkpoint = {"version": self.version}
        for name, item in items.items():
            if isinstance(item, torch.Tensor):
                checkpoint[name] = item.detach()
            else:
                checkpoint[name] = item.state_dict()

        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        model_path = os.path.join(self.ckpt_dir, f"agent_{self.version}.pth")
        torch.save(checkpoint, path)
        torch.save(self.get_weights(), model_path)

    @torch.no_grad()
    def _load_checkpoint(self, items):
        """Restore each component in place and return the policy snapshot."""
        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        checkpoint = torch.load(path, map_location=self.device)
        for name, item in items.items():
            if isinstance(item, torch.Tensor):
                item.copy_(checkpoint[name])
            else:
                item.load_state_dict(checkpoint[name])

        self.version = checkpoint["version"]
        return {"version": self.version, "weights": self.get_weights()}

    def _read_model(self, model_path):
        """Read the policy weights and version from an exported model."""
        path = os.path.join(self.ckpt_dir, model_path)
        version = model_path.removeprefix("agent_").removesuffix(".pth")
        return torch.load(path, map_location=self.device), int(version)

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
        for name in batches[0]:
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
        network_kwargs: Keyword arguments used to build the network.
        ckpt_dir: Directory path to save model checkpoints.
        double_q: Select successor actions with the online Q-network.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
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
        network_kwargs: dict,
        ckpt_dir: str = "checkpoints",
        double_q: bool = False,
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
        self.double_q = double_q
        self.gamma = gamma
        self.tau = tau
        self.max_grad_norm = max_grad_norm

        # Initialize online network and target network
        q_net = self.network_type(obs_spec, action_spec, network_kwargs)
        self.q_eval = q_net.to(self.device)
        self.train_q_eval = self._wrap_ddp(self.q_eval)

        # Preserve per-rank noise.
        if self.is_distributed and network_kwargs.get("noisy_net", False):
            self.train_q_eval.broadcast_buffers = False

        self.q_target = self._make_target(self.q_eval)

        # Initialize optimizer
        self.optimizer = self._make_optimizer(self.q_eval.parameters(), lr)

    def _prepare_batch(self, batch):
        """Convert replay fields to tensors and encode the joint discrete action."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])

        actions = None
        for name, spec in self.action_spec.items():
            values = batch["actions"][name]
            action = torch.as_tensor(values, dtype=torch.long, device=self.device)
            if actions is None:
                actions = action
            else:
                actions = actions * spec["n"] + action

        actions = actions.flatten()
        rewards = torch.as_tensor(batch["rewards"], device=self.device).flatten()
        terminals = torch.as_tensor(batch["terminals"], device=self.device).flatten()
        return states, actions, rewards, next_states, terminals

    def _q_values(self, states, next_states, batch):
        """Return current predictions and successor outputs for targets and actions."""
        if not self.q_eval.recurrent:
            with torch.no_grad():
                target = self.q_target(next_states)
                selector = self.q_eval(next_states) if self.double_q else target
            return self.train_q_eval(states), target, selector

        initial = batch["initial_hidden_states"]
        dones = torch.as_tensor(batch["dones"], device=self.device)
        sequence = RecurrentBatch(dones, initial, self.q_eval.reset_hidden_states)
        values, history = sequence.unroll(self.train_q_eval, states)
        flat_next = {name: obs.flatten(0, 1) for name, obs in next_states.items()}
        target = sequence.bootstrap(self.q_target, states, flat_next)
        selector = target
        if self.double_q:
            selector = sequence.successors(self.q_eval, flat_next, history)
        return values, target, selector

    def _optimize_q(self, loss, batch_size):
        """Apply the distributed loss scale and clip gradients before stepping."""
        loss_scale = self._loss_scales(batch_size)[0]
        self.optimizer.zero_grad()
        loss.backward(gradient=loss_scale)
        nn.utils.clip_grad_norm_(self.q_eval.parameters(), self.max_grad_norm)
        self.optimizer.step()

    def get_weights(self):
        """Export online network weights."""
        return self._state_dict(self.q_eval)

    def _checkpoint_items(self):
        """Include both Q-networks and the online optimizer."""
        return {
            "q_eval": self.q_eval,
            "q_target": self.q_target,
            "optimizer": self.optimizer,
        }

    def save_checkpoint(self):
        """Save training state and policy weights on the first rank."""
        self._save_checkpoint(self._checkpoint_items())

    def load_checkpoint(self):
        """Restore training state and return the restored version and weights."""
        return self._load_checkpoint(self._checkpoint_items())

    def load_model(self, model_path):
        """Load the online Q-network and its version for evaluation."""
        weights, version = self._read_model(model_path)
        self.q_eval.load_state_dict(weights)
        self.version = version


class ActorCriticLearner(BaseLearner):
    """
    Share actor construction, encoder gradients and policy exports.

    Args:
        seed: Random seed used to ensure consistent results across runs.
        ckpt_dir: Directory path to save model checkpoints.
        device: Torch device to run the networks on.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def _init_actor(
        self,
        obs_spec,
        action_spec,
        network_kwargs,
        actor_lr,
        critic_lr,
        encoder_lr,
        target_encoder=False,
    ):
        """Build the optional shared encoder and the policy's actor."""
        self.action_spec = action_spec
        encoders = network_kwargs.get("encoders")
        if encoder_lr is None:
            encoder_lr = actor_lr if self.encoder_grad == "actor" else critic_lr
        input_spec = self._init_encoder(obs_spec, encoders, encoder_lr)
        self.target_encoder = None
        if target_encoder and self.encoder is not None:
            self.target_encoder = self._make_target(self.encoder)
        self.encoder_recurrent = self.encoder is not None and self.encoder.recurrent

        actor = self.actor_type(input_spec, action_spec, network_kwargs["actor"])
        self.actor = actor.to(self.device)
        self.train_actor = self._wrap_ddp(self.actor)
        self.actor_optimizer = self._make_optimizer(self.actor.parameters(), actor_lr)
        self.recurrent = self.actor.recurrent or self.encoder_recurrent
        return input_spec

    def _init_encoder(self, obs_spec, encoders, encoder_lr):
        """Initialize the shared encoder and return the input spec for both heads."""
        self.encoder = None
        self.train_encoder = None
        self.encoder_optimizer = None

        if not encoders:
            return obs_spec

        self.encoder = Encoder(obs_spec, encoders).to(self.device)
        self.train_encoder = self.encoder
        encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
        if encoder_params:
            self.train_encoder = self._wrap_ddp(self.encoder)
            self.encoder_optimizer = self._make_optimizer(encoder_params, encoder_lr)

        return self.encoder.output_dim

    def _make_q_critic(self, input_spec, config, critic_lr):
        """Build an independent Q-critic, its training wrapper and optimizer."""
        critic = QCriticNetwork(input_spec, self.action_spec, config)
        critic = critic.to(self.device)
        train_critic = self._wrap_ddp(critic)
        optimizer = self._make_optimizer(critic.parameters(), critic_lr)
        return critic, train_critic, optimizer

    @abstractmethod
    def _init_critics(self, input_spec, config, critic_lr):
        """Initialize the algorithm's critics, targets and optimizers."""
        raise NotImplementedError

    def _detach_shared_features(self, features):
        """Route actor and critic gradients through the same shared tensor."""
        shared = features.detach().requires_grad_(features.requires_grad)
        actor_input = critic_input = shared
        if self.encoder_grad == "actor":
            critic_input = shared.detach()
        elif self.encoder_grad == "critic":
            actor_input = shared.detach()

        return shared, actor_input, critic_input

    def _update_encoder(self, features, shared):
        """Apply the accumulated actor and critic gradients to the shared encoder."""
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()
            features.backward(shared.grad)
            self.encoder_optimizer.step()

    def _checkpoint_items(self):
        """Collect the actor and optional shared encoder state for training."""
        items = {"actor": self.actor, "actor_optimizer": self.actor_optimizer}
        if self.encoder is not None:
            items["encoder"] = self.encoder
        if self.target_encoder is not None:
            items["target_encoder"] = self.target_encoder
        if self.encoder_optimizer is not None:
            items["encoder_optimizer"] = self.encoder_optimizer
        return items

    def save_checkpoint(self):
        """Save training state and policy weights on the first rank."""
        self._save_checkpoint(self._checkpoint_items())

    def load_checkpoint(self):
        """Restore training state and return the restored version and weights."""
        return self._load_checkpoint(self._checkpoint_items())

    def get_weights(self):
        """Export actor and shared encoder weights for the policy."""
        weights = self._state_dict(self.actor)
        if self.encoder is not None:
            for name, value in self._state_dict(self.encoder).items():
                weights[f"encoder.{name}"] = value
        return weights

    def load_model(self, model_path):
        """Load policy weights, splitting out a shared encoder when present."""
        weights, version = self._read_model(model_path)
        if self.encoder is not None:
            encoder_weights = {}
            for name in self.encoder.state_dict():
                encoder_weights[name] = weights.pop(f"encoder.{name}")
            self.encoder.load_state_dict(encoder_weights)
        self.actor.load_state_dict(weights)
        self.version = version


class DeterministicLearner(ActorCriticLearner):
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
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    actor_type = DeterministicActorNetwork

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

        # Initialize the actor and target networks
        input_spec = self._init_actor(
            obs_spec,
            action_spec,
            network_kwargs,
            actor_lr,
            critic_lr,
            encoder_lr,
            target_encoder=True,
        )
        self.target_actor = self._make_target(self.actor)
        self._init_critics(input_spec, network_kwargs["critic"], critic_lr)

    def _checkpoint_items(self):
        """Include the target actor used for bootstrapping."""
        items = super()._checkpoint_items()
        items["target_actor"] = self.target_actor
        return items

    def _prepare_batch(self, batch):
        """Convert replay fields to tensors for continuous actions."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])
        field_args = {"dtype": torch.float32, "device": self.device}

        actions = {}
        for name, action in batch["actions"].items():
            actions[name] = torch.as_tensor(action, **field_args)

        rewards_tensor = torch.as_tensor(batch["rewards"], device=self.device)
        terminals_tensor = torch.as_tensor(batch["terminals"], device=self.device)
        if self.recurrent:
            actions = tree_map(lambda x: x.flatten(0, 1), actions)
            rewards_tensor = rewards_tensor.flatten()
            terminals_tensor = terminals_tensor.flatten()
        return states, actions, rewards_tensor, next_states, terminals_tensor

    def _policy_actions(self, batch, states, next_states, update_actor=True):
        """Evaluate the online and target policies and prepare critic features."""
        if self.recurrent:
            dones = torch.as_tensor(batch["dones"], device=self.device)
            initial = batch["initial_hidden_states"]
            inputs = (states, next_states, dones, initial)
            return self._sequence_actions(*inputs, train=update_actor)

        features = shared = None
        actor_input = states
        if self.encoder is not None:
            features = self.train_encoder(states)
            shared, actor_input, states = self._detach_shared_features(features)
            with torch.no_grad():
                next_states = self.target_encoder(next_states)

        actions = self.train_actor(actor_input) if update_actor else None
        with torch.no_grad():
            next_actions = self.target_actor(next_states)
        return actions, next_actions, states, next_states, features, shared

    def _sequence_actions(self, states, next_states, dones, initial_states, train=True):
        """Replay online and target histories with independent encoder features."""
        features = shared = None
        critic_input = states
        encoder_recurrent = self.encoder_recurrent
        network = self.train_encoder if encoder_recurrent else self.train_actor
        target_network = self.target_encoder if encoder_recurrent else self.target_actor
        target_states = states
        if self.encoder is not None and not encoder_recurrent:
            features = self.train_encoder(states)
            with torch.no_grad():
                target_states = self.target_encoder(states)
                next_states = self.target_encoder(next_states)
            shared, states, critic_input = self._detach_shared_features(features)

        sequence = RecurrentBatch(dones, initial_states, self.actor.reset_hidden_states)
        output = None
        if train or encoder_recurrent:
            output, _ = sequence.unroll(network, states)

        flat_next = tree_map(lambda x: x.flatten(0, 1), next_states)
        targets = sequence.bootstrap(target_network, target_states, flat_next)
        if not encoder_recurrent:
            critic_input = tree_map(lambda x: x.flatten(0, 1), critic_input)
            return output, targets, critic_input, flat_next, features, shared

        features = output
        shared, actor_input, critic_input = self._detach_shared_features(features)
        actions = self.train_actor(actor_input) if train else None
        with torch.no_grad():
            next_actions = self.target_actor(targets)
        return actions, next_actions, critic_input, targets, features, shared


class StochasticLearner(ActorCriticLearner):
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

    actor_type = StochasticActorNetwork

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
        self.max_grad_norm = max_grad_norm
        self.encoder_grad = encoder_grad

        # Initialize the actor and value critic
        input_spec = self._init_actor(
            obs_spec,
            action_spec,
            network_kwargs,
            actor_lr,
            critic_lr,
            encoder_lr,
        )
        self._init_critics(input_spec, network_kwargs["critic"], critic_lr)

    def _init_critics(self, input_spec, config, critic_lr):
        """Build the value critic and its optimizer."""
        critic = ValueCriticNetwork(input_spec, config)
        self.critic = critic.to(self.device)
        self.train_critic = self._wrap_ddp(self.critic)
        params = self.critic.parameters()
        self.critic_optimizer = self._make_optimizer(params, critic_lr)

    def _checkpoint_items(self):
        """Include the value critic and its optimizer."""
        items = super()._checkpoint_items()
        items.update(critic=self.critic, critic_optimizer=self.critic_optimizer)
        return items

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
            actions[name] = torch.as_tensor(values, device=self.device)

        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        terminals = torch.as_tensor(batch["terminals"], device=self.device)
        dones = torch.as_tensor(batch["dones"], device=self.device)

        observations = (states, flat_states, flat_next_states)
        return observations, actions, rewards, terminals.float(), dones.float()

    def _rollout_outputs(self, observations, dones, initial_states):
        """Run a full rollout through the policy and prepare value inputs."""
        states, flat_states, flat_next_states = observations
        if self.encoder is not None and not self.encoder_recurrent:
            flat_states = self.train_encoder(flat_states)
            states = flat_states.unflatten(0, dones.shape)
            if self.encoder_grad == "critic":
                states = states.detach()
            with torch.no_grad():
                flat_next_states = self.encoder(flat_next_states)

        output = self._actor_outputs(states, dones, initial_states, flat_next_states)
        if self.encoder_recurrent:
            output, flat_states, flat_next_states = output
        if self.encoder is not None and self.encoder_grad == "actor":
            flat_states = flat_states.detach()
        return output, flat_states, flat_next_states

    def _actor_outputs(self, states, dones, initial_states, next_states=None, act=True):
        """Return actor predictions and any recurrent features for the critic."""
        if not self.recurrent:
            flat_states = tree_map(lambda value: value.flatten(0, 1), states)
            return self.train_actor(flat_states)

        sequence = RecurrentBatch(dones, initial_states, self.actor.reset_hidden_states)
        network = self.train_encoder if self.encoder_recurrent else self.train_actor
        features, history = sequence.unroll(network, states)
        if not self.encoder_recurrent:
            return features

        next_features = None
        if next_states is not None:
            next_features = sequence.successors(self.encoder, next_states, history)
        states = features.detach() if self.encoder_grad == "critic" else features
        output = self.train_actor(states) if act else None
        return output, features, next_features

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

            log_probs.append(log_prob)
            entropies.append(dist_entropy)

        total_log_prob = sum(log_probs[1:], log_probs[0])
        total_entropy = sum(entropies[1:], entropies[0])
        return {"log_probs": total_log_prob, "dist_entropy": total_entropy}

    @staticmethod
    def _discounted_sum(deltas, discounts):
        """Accumulate discounted residuals backward within each trajectory."""
        result = torch.empty_like(deltas)
        value = deltas.new_zeros(deltas.size(0))
        for t in reversed(range(deltas.size(1))):
            value = deltas[:, t] + discounts[:, t] * value
            result[:, t] = value
        return result

    @torch.no_grad()
    def _gae(self, values, next_values, rewards, terminals, dones):
        """Compute normalized advantages and returns with global DDP statistics."""
        bootstrap = next_values * (1.0 - terminals)
        deltas = rewards + self.gamma * bootstrap - values
        discounts = self.gamma * self.lambda_ * (1.0 - dones)
        advantages = self._discounted_sum(deltas, discounts)
        returns = advantages + values

        # Reduce both moments and the count together for uneven learner batches
        samples = torch.stack((advantages, returns)).flatten(1).double()
        count = samples.new_tensor([advantages.numel()])
        sums = samples.sum(1)
        squares = samples.square().sum(1)
        stats = torch.cat((sums, squares, count))
        if self.is_distributed:
            torch_dist.all_reduce(stats)

        sums, squares, count = stats.split((2, 2, 1))
        variance = (squares - sums.square() / count) / (count - 1).clamp_min(1)
        advantage_var, return_var = variance.clamp_min(0)
        mean = (sums[0] / count).to(advantages)
        std = advantage_var.sqrt().to(advantages)
        advantages = (advantages - mean) / (std + 1e-8)
        explained_var = 1 - advantage_var / (return_var + 1e-8)
        return advantages, returns, explained_var.item()

    def _optimize(self, loss, loss_scale):
        """Backpropagate once and clip each network's gradients independently."""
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


class SoftActorCriticLearner(ActorCriticLearner):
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

    actor_type = StochasticActorNetwork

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
        self.encoder_grad = encoder_grad

        # Initialize the policy and target networks
        input_spec = self._init_actor(
            obs_spec,
            action_spec,
            network_kwargs,
            actor_lr,
            critic_lr,
            encoder_lr,
            target_encoder=True,
        )
        self._init_critics(input_spec, network_kwargs["critic"], critic_lr)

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

        self.alpha_optimizer = self._make_optimizer([self.log_alpha], alpha_lr)

    def _prepare_batch(self, batch):
        """Convert replay fields and encode joint discrete action indices."""
        states = self._observation_tensors(batch["states"])
        next_states = self._observation_tensors(batch["next_states"])

        rewards_tensor = torch.as_tensor(batch["rewards"], device=self.device)
        terminals_tensor = torch.as_tensor(batch["terminals"], device=self.device)
        rewards_tensor = rewards_tensor.reshape(-1, 1)
        terminals_tensor = terminals_tensor.flatten()
        batch_size = rewards_tensor.numel()

        actions = {}
        indices = None
        for name, spec in self.action_spec.items():
            action = torch.as_tensor(batch["actions"][name], device=self.device)
            if spec["type"] == "continuous":
                actions[name] = action.float().reshape(batch_size, *spec["shape"])
            else:
                action = action.long().reshape(batch_size, 1)
                indices = action if indices is None else indices * spec["n"] + action

        return states, actions, indices, rewards_tensor, next_states, terminals_tensor

    def _checkpoint_items(self):
        """Include the learned temperatures and their optimizer."""
        items = super()._checkpoint_items()
        items.update(log_alpha=self.log_alpha, alpha_optimizer=self.alpha_optimizer)
        return items

    def _policy_outputs(self, batch, states, next_states):
        """Prepare policy outputs and the online and target critic inputs."""
        if self.recurrent:
            dones = torch.as_tensor(batch["dones"], device=self.device)
            initial = batch["initial_hidden_states"]
            sequence = RecurrentBatch(dones, initial, self.actor.reset_hidden_states)

        features = shared = None
        actor_input = states
        next_actor_input = next_states
        if self.encoder is not None:
            if self.encoder_recurrent:
                features, history = sequence.unroll(self.train_encoder, states)
                flat_next = tree_map(lambda x: x.flatten(0, 1), next_states)
                next_actor_input = sequence.successors(self.encoder, flat_next, history)
                target = self.target_encoder
                next_states = sequence.bootstrap(target, states, flat_next)
            else:
                features = self.train_encoder(states)
                with torch.no_grad():
                    next_actor_input = self.encoder(next_states)
                    next_states = self.target_encoder(next_states)
            shared, actor_input, states = self._detach_shared_features(features)

        if self.actor.recurrent:
            output, history = sequence.unroll(self.train_actor, actor_input)
            flat_next = tree_map(lambda x: x.flatten(0, 1), next_actor_input)
            next_output = sequence.successors(self.actor, flat_next, history)
            states = tree_map(lambda x: x.flatten(0, 1), states)
            next_states = tree_map(lambda x: x.flatten(0, 1), next_states)
        else:
            with torch.no_grad():
                next_output = self.actor(next_actor_input)
            output = self.train_actor(actor_input)

        return output, next_output, states, next_states, features, shared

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

    def _update_temperature(self, loss, loss_scale):
        """Synchronize gradients for the temperature tensor outside DDP."""
        self.alpha_optimizer.zero_grad()
        loss.backward(gradient=loss_scale)
        if self.is_distributed:
            torch_dist.all_reduce(self.log_alpha.grad)
            self.log_alpha.grad.div_(torch_dist.get_world_size())
        self.alpha_optimizer.step()
