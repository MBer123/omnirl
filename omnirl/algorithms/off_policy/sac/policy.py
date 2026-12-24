import torch

from omnirl.algorithms.base.policy import StochasticPolicy, policy_inference


class Policy(StochasticPolicy):
    """
    SAC policy used for local inference.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the actor network.
        random_warmup: Whether fresh training uses random warm-up actions.
        use_cuda_graph: Capture and replay the feedforward actor on CUDA.
        device: Torch device to run the network on.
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
