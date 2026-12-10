import numpy as np
import torch
from torch.distributions import Categorical, Normal

from omnirl.algorithms.base import BasePolicy
from omnirl.networks import StochasticActorNetwork


class Policy(BasePolicy):
    """
    SAC policy used for local inference.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        action_low: Lower bounds of the continuous action space.
        action_high: Upper bounds of the continuous action space.
        network_kwargs: Keyword arguments used to build the actor network.
        random_warmup: Whether fresh training uses random warm-up actions.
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
        random_warmup: bool = True,
        device: str = "cpu",
    ):
        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize parameters
        self.is_continuous = is_continuous
        self.action_dim = action_dim
        self.random_warmup = random_warmup

        # Initialize action scaling
        if self.is_continuous:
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
        observations = np.asarray(observations, dtype=np.float32)
        state = torch.as_tensor(observations, device=self.device)

        if self.actor.recurrent:
            output, hidden_states = self.actor(state, hidden_states)
        else:
            output = self.actor(state)

        if self.is_continuous:
            action_mean, _ = output
            action = torch.tanh(action_mean)
            action = action * self.action_scale + self.action_bias
        else:
            action = torch.argmax(output, dim=-1)
        return {"env_action": action.cpu().numpy(), "hidden_states": hidden_states}

    @torch.no_grad()
    def sample_action(self, observations, hidden_states=None):
        """Sample stochastic actions for a batch of observations."""
        warmup = self.random_warmup and self.version == 0
        if self.actor.recurrent or not warmup:
            observations = np.asarray(observations, dtype=np.float32)
            state = torch.as_tensor(observations, device=self.device)
            if self.actor.recurrent:
                output, hidden_states = self.actor(state, hidden_states)
            else:
                output = self.actor(state)

        if warmup:
            if self.is_continuous:
                scale = self.action_scale.expand(len(observations), -1)
                action = torch.empty_like(scale).uniform_(-1, 1)
            else:
                action = torch.randint(self.action_dim, (len(observations),))
        elif self.is_continuous:
            action_mean, action_log_std = output
            action = torch.tanh(Normal(action_mean, action_log_std.exp()).sample())
        else:
            action = Categorical(logits=output).sample()

        if self.is_continuous:
            env_action = action * self.action_scale + self.action_bias
            action, env_action = action.cpu().numpy(), env_action.cpu().numpy()
        else:
            action = action.cpu().numpy()
            env_action = action

        return {
            "action": action,
            "env_action": env_action,
            "hidden_states": hidden_states,
            "extra_data": {},
        }
