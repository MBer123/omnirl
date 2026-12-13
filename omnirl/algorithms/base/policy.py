from abc import ABC, abstractmethod

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch.distributions import Categorical, Normal

from omnirl.networks import (
    DeepQNetwork,
    DeterministicActorNetwork,
    StochasticActorNetwork,
)
from omnirl.networks.base import CUDAGraphInference


class BasePolicy(ABC):
    """Shared policy interface for local collection and evaluation."""

    def _init_inference(self, model, use_cuda_graph):
        """Use CUDA Graphs only for feedforward networks."""
        self.recurrent = model.recurrent
        self.inference = model
        if use_cuda_graph and not self.recurrent:
            self.inference = CUDAGraphInference(model)

    def _forward(self, state, hidden_states):
        """Run the network and preserve the recurrent state when applicable."""
        if self.recurrent:
            return self.inference(state, hidden_states)

        return self.inference(state), hidden_states

    @abstractmethod
    def set_weights(self, weights: dict, version: int | None = None) -> None:
        """Load learner weights and optionally update the policy version."""
        raise NotImplementedError

    @abstractmethod
    def choose_action(self, observations: ArrayLike) -> dict:
        """Return deterministic environment actions in env_action."""
        raise NotImplementedError

    @abstractmethod
    def sample_action(self, observations: ArrayLike) -> dict:
        """Return action, env_action and extra_data for a batch of observations."""
        raise NotImplementedError


class EpsilonGreedyPolicy(BasePolicy):
    """
    Shared exploration rule for discrete Q-learning policies.

    Args:
        action_dim: Dimension of the environment action space.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
    """

    def __init__(
        self,
        action_dim: int,
        epsilon_start: float,
        epsilon_end: float,
        decay_steps: int,
        random_warmup: bool,
    ):
        # Initialize parameters
        self.action_dim = action_dim
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = (epsilon_end / epsilon_start) ** (1 / decay_steps)
        self.random_warmup = random_warmup
        self.version = -1

    @torch.no_grad()
    def sample_action(self, observations, hidden_states=None):
        """Select epsilon-greedy actions for a batch of observations."""
        batch_size = len(observations)
        action = torch.randint(self.action_dim, (batch_size,)).numpy()

        if self.random_warmup and self.version == 0:
            random_mask = np.ones(batch_size, dtype=bool)
        else:
            random_mask = np.random.random(batch_size) < self.epsilon

        if self.recurrent or not random_mask.all():
            decision = self.choose_action(observations, hidden_states)
            hidden_states = decision["hidden_states"]
            action = np.where(random_mask, action, decision["env_action"])

        return {
            "action": action,
            "env_action": action,
            "hidden_states": hidden_states,
            "extra_data": {},
        }


class DQNPolicy(EpsilonGreedyPolicy):
    """
    Shared epsilon-greedy policy for DQN, DDQN, and PER-DQN.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        action_low: Lower bounds of the continuous action space.
        action_high: Upper bounds of the continuous action space.
        network_kwargs: Keyword arguments used to build the Q-network.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward Q-network on CUDA.
        device: Torch device to run the network on.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        is_continuous: bool = False,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        network_kwargs: dict | None = None,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        decay_steps: int = 100000,
        random_warmup: bool = True,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize online network
        network_kwargs = dict(network_kwargs or {})
        layer_type = network_kwargs.pop("layer_type")
        q_net = DeepQNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=layer_type,
            network_kwargs=network_kwargs,
        )
        super().__init__(
            action_dim=action_dim,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            decay_steps=decay_steps,
            random_warmup=random_warmup,
        )

        self.q_eval = q_net.to(self.device)
        self.q_eval.eval()
        self._init_inference(self.q_eval, use_cuda_graph)

    def reset_hidden_states(self, states, rows=None):
        """Reset the Q-network's hidden states for all or selected batch entries."""
        return self.q_eval.reset_hidden_states(states, rows=rows)

    def set_weights(self, weights, version=None):
        """Load external network weights into the online Q-network."""
        self.q_eval.load_state_dict(weights)
        if version is not None:
            self.version = version
            new_epsilon = self.epsilon_start * self.epsilon_decay**self.version
            self.epsilon = max(self.epsilon_end, new_epsilon)

    @torch.no_grad()
    def choose_action(self, observations, hidden_states=None):
        """Select greedy actions for a batch of observations."""
        state = torch.as_tensor(observations, device=self.device).float()
        q_values, hidden_states = self._forward(state, hidden_states)

        action = torch.argmax(q_values, dim=-1)
        return {"env_action": action.cpu().numpy(), "hidden_states": hidden_states}


class DeterministicPolicy(BasePolicy):
    """
    Deterministic actor policy with Gaussian exploration noise.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        action_low: Lower bounds of the continuous action space.
        action_high: Upper bounds of the continuous action space.
        network_kwargs: Keyword arguments used to build the actor network.
        action_noise: Standard deviation of Gaussian exploration noise.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward actor on CUDA.
        device: Torch device to run the network on.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        is_continuous: bool = False,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        network_kwargs: dict | None = None,
        action_noise: float = 0.1,
        random_warmup: bool = True,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize parameters
        self.action_noise = action_noise
        self.random_warmup = random_warmup

        # Initialize action scaling
        action_low = np.asarray(action_low, dtype=np.float32)
        action_high = np.asarray(action_high, dtype=np.float32)

        action_low = torch.tensor(action_low, device=self.device)
        action_high = torch.tensor(action_high, device=self.device)
        self.action_scale = (action_high - action_low) / 2.0
        self.action_bias = (action_high + action_low) / 2.0

        # Initialize online network
        self.version = -1
        network_kwargs = dict(network_kwargs or {})
        actor_kwargs = dict(network_kwargs.get("actor", network_kwargs))
        layer_type = actor_kwargs.pop("layer_type")

        actor = DeterministicActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=layer_type,
            network_kwargs=actor_kwargs,
        )

        self.actor = actor.to(self.device)
        self.actor.eval()
        self._init_inference(self.actor, use_cuda_graph)

    def reset_hidden_states(self, states, rows=None):
        """Reset the actor's hidden states for all or selected batch entries."""
        return self.actor.reset_hidden_states(states, rows=rows)

    def set_weights(self, weights, version=None):
        """Load external network weights into the actor network."""
        self.actor.load_state_dict(weights)
        if version is not None:
            self.version = version

    @torch.no_grad()
    def choose_action(self, observations, hidden_states=None):
        """Select deterministic actions for a batch of observations."""
        state = torch.as_tensor(observations, device=self.device).float()
        action, hidden_states = self._forward(state, hidden_states)
        action = action * self.action_scale + self.action_bias

        return {"env_action": action.cpu().numpy(), "hidden_states": hidden_states}

    @torch.no_grad()
    def sample_action(self, observations, hidden_states=None):
        """Sample noisy normalized actions for a batch of observations."""
        warmup = self.random_warmup and self.version == 0
        if self.recurrent or not warmup:
            state = torch.as_tensor(observations, device=self.device).float()
            action, hidden_states = self._forward(state, hidden_states)

        if warmup:
            scale = self.action_scale.expand(len(observations), -1)
            action = torch.empty_like(scale).uniform_(-1, 1)
        else:
            noise = torch.randn_like(action) * self.action_noise
            action = torch.clamp(action + noise, -1, 1)

        env_action = action * self.action_scale + self.action_bias
        action, env_action = action.cpu().numpy(), env_action.cpu().numpy()
        return {
            "action": action,
            "env_action": env_action,
            "hidden_states": hidden_states,
            "extra_data": {},
        }


class StochasticPolicy(BasePolicy):
    """
    Stochastic actor policy that returns log probabilities with sampled actions.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        action_low: Lower bounds of the continuous action space.
        action_high: Upper bounds of the continuous action space.
        network_kwargs: Keyword arguments used to build the actor network.
        use_cuda_graph: Capture and replay the feedforward actor on CUDA.
        device: Torch device to run the network on.
    """

    def __init__(
        self,
        state_dim: int | tuple[int, ...],
        action_dim: int,
        is_continuous: bool = False,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        network_kwargs: dict | None = None,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize parameters
        self.is_continuous = is_continuous

        # Initialize action scaling
        if self.is_continuous:
            action_low = np.asarray(action_low, dtype=np.float32)
            action_high = np.asarray(action_high, dtype=np.float32)

            action_low = torch.tensor(action_low, device=self.device)
            action_high = torch.tensor(action_high, device=self.device)
            self.action_scale = (action_high - action_low) / 2.0
            self.action_bias = (action_high + action_low) / 2.0

        # Initialize actor network
        self.version = -1
        network_kwargs = dict(network_kwargs or {})
        actor_kwargs = dict(network_kwargs.get("actor", network_kwargs))
        layer_type = actor_kwargs.pop("layer_type")
        log_std_min = actor_kwargs.pop("log_std_min", -20.0)
        log_std_max = actor_kwargs.pop("log_std_max", 2.0)

        actor = StochasticActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            is_continuous=is_continuous,
            layer_type=layer_type,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            network_kwargs=actor_kwargs,
        )

        self.actor = actor.to(self.device)
        self.actor.eval()
        self._init_inference(self.actor, use_cuda_graph)

    def reset_hidden_states(self, states, rows=None):
        """Reset the actor's hidden states for all or selected batch entries."""
        return self.actor.reset_hidden_states(states, rows=rows)

    def set_weights(self, weights, version=None):
        """Load external network weights into the actor network."""
        self.actor.load_state_dict(weights)
        if version is not None:
            self.version = version

    @torch.no_grad()
    def choose_action(self, observations, hidden_states=None):
        """Select deterministic actions for a batch of observations."""
        state = torch.as_tensor(observations, device=self.device).float()
        output, hidden_states = self._forward(state, hidden_states)

        if self.is_continuous:
            action_mean, _ = output
            action = torch.tanh(action_mean)
            action = action * self.action_scale + self.action_bias
        else:
            action = torch.argmax(output, dim=-1)
        return {"env_action": action.cpu().numpy(), "hidden_states": hidden_states}

    @torch.no_grad()
    def sample_action(self, observations, hidden_states=None):
        """Sample actions and log probabilities for a batch of observations."""
        state = torch.as_tensor(observations, device=self.device).float()
        output, hidden_states = self._forward(state, hidden_states)

        if self.is_continuous:
            action_mean, action_log_std = output
            dist = Normal(action_mean, action_log_std.exp())
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            env_action = torch.tanh(action) * self.action_scale + self.action_bias
            action, env_action = action.cpu().numpy(), env_action.cpu().numpy()
        else:
            dist = Categorical(logits=output)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            action = action.cpu().numpy()
            env_action = action

        log_prob = log_prob.cpu().numpy()
        extra_data = {"log_probs": log_prob}
        return {
            "action": action,
            "env_action": env_action,
            "hidden_states": hidden_states,
            "extra_data": extra_data,
        }
