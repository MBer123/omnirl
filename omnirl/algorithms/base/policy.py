import math
from abc import ABC, abstractmethod
from functools import wraps

import numpy as np
import torch

from omnirl.networks import (
    DeterministicActorNetwork,
    QCriticNetwork,
    StochasticActorNetwork,
)
from omnirl.networks.base import CUDAGraphInference


def policy_inference(method):
    """Keep recurrent states mutable outside the inference call."""

    @wraps(method)
    def run(self, *args, **kwargs):
        context = torch.no_grad if self.recurrent else torch.inference_mode
        with context():
            return method(self, *args, **kwargs)

    return run


class BasePolicy(ABC):
    """Shared policy interface for local collection and evaluation."""

    def _init_inference(self, model, use_cuda_graph):
        """Use CUDA Graphs only for feedforward networks."""
        self.recurrent = model.recurrent
        self.inference = model
        if use_cuda_graph and not self.recurrent:
            self.inference = CUDAGraphInference(model)

        # Initialize action scaling
        self.action_spec = model.action_spec
        self.action_scale = {}
        self.action_bias = {}
        bounds_kwargs = {"dtype": torch.float32, "device": self.device}
        for name, spec in self.action_spec.items():
            if spec["type"] == "continuous":
                action_low = torch.tensor(spec["low"], **bounds_kwargs)
                action_high = torch.tensor(spec["high"], **bounds_kwargs)
                self.action_scale[name] = (action_high - action_low) / 2.0
                self.action_bias[name] = (action_high + action_low) / 2.0

    def _forward(self, observations, hidden_states):
        """Move the observation batch to the model device and run inference."""
        state = {}
        for name, obs in observations.items():
            state[name] = torch.as_tensor(obs, device=self.device).float()

        if self.recurrent:
            return self.inference(state, hidden_states)

        return self.inference(state), hidden_states

    @abstractmethod
    def set_weights(self, weights: dict, version: int | None = None) -> None:
        """Load learner weights and optionally update the policy version."""
        raise NotImplementedError

    @abstractmethod
    def choose_action(self, observations: dict, hidden_states=None) -> dict:
        """Return deterministic environment actions in env_action."""
        raise NotImplementedError

    @abstractmethod
    def sample_action(self, observations: dict, hidden_states=None) -> dict:
        """Return action, env_action and extra_data for a batch of observations."""
        raise NotImplementedError


class EpsilonGreedyPolicy(BasePolicy):
    """
    Shared exploration rule for discrete Q-learning policies.

    Args:
        action_spec: Specifications for discrete action fields.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
    """

    def __init__(
        self,
        action_spec: dict,
        epsilon_start: float,
        epsilon_end: float,
        decay_steps: int,
        random_warmup: bool,
    ):
        # Initialize parameters
        self.action_sizes = tuple(spec["n"] for spec in action_spec.values())
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        ratio = epsilon_end / epsilon_start if epsilon_start else 0.0
        self.epsilon_decay = ratio ** (1 / decay_steps)
        self.random_warmup = random_warmup
        self.version = -1

    def _greedy_action(self, q_values):
        """Decode joint indices only when the action has multiple fields."""
        indices = torch.argmax(q_values, dim=-1).cpu().numpy()
        if len(self.action_sizes) == 1:
            (name,) = self.action_spec
            return {name: indices}

        values = np.unravel_index(indices, self.action_sizes)
        return dict(zip(self.action_spec, values))

    def sample_action(self, observations, hidden_states=None):
        """Select epsilon-greedy actions for a batch of observations."""
        batch_size = len(next(iter(observations.values())))
        action = {}
        for name, spec in self.action_spec.items():
            action[name] = torch.randint(spec["n"], (batch_size,)).numpy()

        if self.random_warmup and self.version == 0:
            random_mask = np.ones(batch_size, dtype=bool)
        else:
            random_mask = np.random.random(batch_size) < self.epsilon

        if self.recurrent or not random_mask.all():
            decision = self.choose_action(observations, hidden_states)
            hidden_states = decision["hidden_states"]
            for name, values in action.items():
                greedy = decision["env_action"][name]
                action[name] = np.where(random_mask, values, greedy)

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
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        epsilon_start: Initial epsilon for epsilon-greedy exploration.
        epsilon_end: Final epsilon after decay.
        decay_steps: Number of learner updates over which epsilon decays.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward network on CUDA.
        device: Torch device to run the networks on.
    """

    network_type = QCriticNetwork

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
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
        q_net = self.network_type(obs_spec, action_spec, network_kwargs)
        super().__init__(
            action_spec=action_spec,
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
        if self.device.type == "cuda":
            device = self.device
            weights = {k: v.to(device, non_blocking=True) for k, v in weights.items()}
        self.q_eval.load_state_dict(weights)
        if version is not None:
            self.version = version
            new_epsilon = self.epsilon_start * self.epsilon_decay**self.version
            self.epsilon = max(self.epsilon_end, new_epsilon)

    @policy_inference
    def choose_action(self, observations, hidden_states=None):
        """Select greedy actions for a batch of observations."""
        q_values, hidden_states = self._forward(observations, hidden_states)

        env_action = self._greedy_action(q_values)
        return {"env_action": env_action, "hidden_states": hidden_states}


class ActorPolicy(BasePolicy):
    """Share actor initialization, recurrent state and weight loading."""

    def _init_actor(self, obs_spec, action_spec, network_kwargs, use_cuda_graph):
        """Include a shared encoder in the policy's standalone actor."""
        config = network_kwargs["actor"]
        if network_kwargs.get("encoders"):
            config = {**config, "encoders": network_kwargs["encoders"]}
        actor = self.actor_type(obs_spec, action_spec, config)
        self.actor = actor.to(self.device).eval()
        self.version = -1
        self._init_inference(self.actor, use_cuda_graph)

    def reset_hidden_states(self, states, rows=None):
        """Reset the actor's hidden states for all or selected batch entries."""
        return self.actor.reset_hidden_states(states, rows=rows)

    def set_weights(self, weights, version=None):
        """Load external network weights into the actor network."""
        self.actor.load_state_dict(weights)
        if version is not None:
            self.version = version


class DeterministicPolicy(ActorPolicy):
    """
    Deterministic actor policy with Gaussian exploration noise.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the actor network.
        action_noise: Standard deviation of Gaussian exploration noise.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward network on CUDA.
        device: Torch device to run the networks on.
    """

    actor_type = DeterministicActorNetwork

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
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

        self._init_actor(obs_spec, action_spec, network_kwargs, use_cuda_graph)

    @policy_inference
    def choose_action(self, observations, hidden_states=None):
        """Select deterministic actions for a batch of observations."""
        output, hidden_states = self._forward(observations, hidden_states)
        env_action = {}
        for name, action in output.items():
            action = action * self.action_scale[name] + self.action_bias[name]
            env_action[name] = action.cpu().numpy()

        return {"env_action": env_action, "hidden_states": hidden_states}

    @policy_inference
    def sample_action(self, observations, hidden_states=None):
        """Sample noisy normalized actions for a batch of observations."""
        warmup = self.random_warmup and self.version == 0
        if self.recurrent or not warmup:
            output, hidden_states = self._forward(observations, hidden_states)

        batch_size = len(next(iter(observations.values())))
        action = {}
        env_action = {}
        for name, spec in self.action_spec.items():
            if warmup:
                shape = (batch_size, *spec["shape"])
                value = torch.empty(shape, device=self.device).uniform_(-1, 1)
            else:
                noise = torch.randn_like(output[name]) * self.action_noise
                value = torch.clamp(output[name] + noise, -1, 1)

            scaled = value * self.action_scale[name] + self.action_bias[name]
            action[name] = value.cpu().numpy()
            env_action[name] = scaled.cpu().numpy()

        return {
            "action": action,
            "env_action": env_action,
            "hidden_states": hidden_states,
            "extra_data": {},
        }


class StochasticPolicy(ActorPolicy):
    """
    Stochastic actor policy that returns log probabilities with sampled actions.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the actor network.
        use_cuda_graph: Capture and replay the feedforward network on CUDA.
        device: Torch device to run the networks on.
    """

    actor_type = StochasticActorNetwork

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        self._init_actor(obs_spec, action_spec, network_kwargs, use_cuda_graph)

    @staticmethod
    def _sample_discrete(logits):
        """Sample each categorical row and retain the normalized log probabilities."""
        logits = logits - logits.logsumexp(dim=-1, keepdim=True)
        probs = logits.softmax(dim=-1).reshape(-1, logits.shape[-1])
        indices = torch.multinomial(probs, 1, replacement=True)
        return indices.reshape(logits.shape[:-1]), logits

    @staticmethod
    def _sample_normal(params):
        """Sample an unbounded Gaussian action before any environment scaling."""
        mean = params["mean"]
        std = params["log_std"].exp()
        return torch.normal(mean, std), std

    @policy_inference
    def choose_action(self, observations, hidden_states=None):
        """Select deterministic actions for a batch of observations."""
        output, hidden_states = self._forward(observations, hidden_states)
        env_action = {}
        for name, spec in self.action_spec.items():
            params = output[name]
            if spec["type"] == "continuous":
                action_mean = params["mean"]
                action = torch.tanh(action_mean)
                action = action * self.action_scale[name] + self.action_bias[name]
            else:
                action = torch.argmax(params["logits"], dim=-1)
            env_action[name] = action.cpu().numpy()

        return {"env_action": env_action, "hidden_states": hidden_states}

    @policy_inference
    def sample_action(self, observations, hidden_states=None):
        """Sample actions and log probabilities for a batch of observations."""
        output, hidden_states = self._forward(observations, hidden_states)
        action = {}
        env_action = {}
        log_probs = []
        for name, spec in self.action_spec.items():
            params = output[name]
            if spec["type"] == "continuous":
                value, std = self._sample_normal(params)
                error = (value - params["mean"]).square()
                log_prob = -error / (2 * std.square()) - std.log()
                log_prob = log_prob - math.log(math.sqrt(2 * math.pi))
                if log_prob.ndim != 2:
                    log_prob = log_prob.reshape(value.shape[0], -1)
                log_prob = log_prob.sum(dim=-1)
                action[name] = value.cpu().numpy()
                scaled = torch.tanh(value) * self.action_scale[name]
                env_action[name] = (scaled + self.action_bias[name]).cpu().numpy()
            else:
                value, logits = self._sample_discrete(params["logits"])
                log_prob = logits.gather(-1, value.unsqueeze(-1)).squeeze(-1)
                action[name] = value.cpu().numpy()
                env_action[name] = action[name]

            log_probs.append(log_prob)

        joint_log_prob = sum(log_probs[1:], log_probs[0])
        extra_data = {"log_probs": joint_log_prob.cpu().numpy()}
        return {
            "action": action,
            "env_action": env_action,
            "hidden_states": hidden_states,
            "extra_data": extra_data,
        }


class SoftActorCriticPolicy(StochasticPolicy):
    """
    Shared exploration and inference policy for SAC and TQC.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the actor network.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward network on CUDA.
        device: Torch device to run the networks on.
    """

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        random_warmup: bool = True,
        use_cuda_graph: bool = False,
        device: str = "cpu",
    ):
        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            network_kwargs=network_kwargs,
            use_cuda_graph=use_cuda_graph,
            device=device,
        )

        # Initialize parameters
        self.random_warmup = random_warmup

    @policy_inference
    def sample_action(self, observations, hidden_states=None):
        """Sample stochastic actions for a batch of observations."""
        warmup = self.random_warmup and self.version == 0
        if self.recurrent or not warmup:
            output, hidden_states = self._forward(observations, hidden_states)

        batch_size = len(next(iter(observations.values())))
        action = {}
        env_action = {}
        for name, spec in self.action_spec.items():
            if spec["type"] == "continuous":
                if warmup:
                    shape = (batch_size, *spec["shape"])
                    value = torch.empty(shape, device=self.device).uniform_(-1, 1)
                else:
                    sample, _ = self._sample_normal(output[name])
                    value = torch.tanh(sample)

                scaled = value * self.action_scale[name] + self.action_bias[name]
                action[name] = value.cpu().numpy()
                env_action[name] = scaled.cpu().numpy()
            else:
                if warmup:
                    value = torch.randint(spec["n"], (batch_size,))
                else:
                    value, _ = self._sample_discrete(output[name]["logits"])
                action[name] = value.cpu().numpy()
                env_action[name] = action[name]

        return {
            "action": action,
            "env_action": env_action,
            "hidden_states": hidden_states,
            "extra_data": {},
        }
