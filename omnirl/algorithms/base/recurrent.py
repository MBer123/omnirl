from collections.abc import Callable
from typing import Any

import torch

from omnirl.utils import tree_map


class RecurrentBatch:
    """
    Replay recurrent networks over one batch of trajectory fragments.

    Args:
        dones: Episode boundaries in batch-first order.
        initial_states: Nested hidden states stored at the start of each fragment.
        reset: Function that clears selected rows of a hidden state.
    """

    def __init__(self, dones: torch.Tensor, initial_states: Any, reset: Callable):
        def to_network_layout(state):
            tensor = torch.as_tensor(state, device=dones.device)
            return tensor.transpose(0, 1).contiguous()

        self.initial = None
        if initial_states is not None:
            self.initial = tree_map(to_network_layout, initial_states)
        self.reset = reset
        self.resets = [[] for _ in range(dones.size(1))]
        for row, step in dones[:, :-1].nonzero().tolist():
            self.resets[step].append(row)

    def _steps(self, network, states):
        """Keep each step's hidden state before resetting completed episodes."""
        hidden = self.initial
        for t, rows in enumerate(self.resets):
            observations = tree_map(lambda value: value[:, t], states)
            output, hidden = network(observations, hidden)
            yield output, hidden
            if rows:
                hidden = self.reset(hidden, rows)

    def unroll(self, network, states):
        """Flatten step outputs and retain each corresponding hidden state."""

        def flatten_steps(*steps):
            return torch.stack(steps, dim=1).flatten(0, 1)

        outputs, history = zip(*self._steps(network, states), strict=True)
        return tree_map(flatten_steps, *outputs), history

    @staticmethod
    @torch.no_grad()
    def successors(network, flat_next_states, history):
        """Evaluate all successors in one batch with their own pre-reset history."""

        def stack_hidden(*steps):
            return torch.stack(steps, dim=2).flatten(1, 2)

        hidden = tree_map(stack_hidden, *history)
        output, _ = network(flat_next_states, hidden)
        return output

    @torch.no_grad()
    def bootstrap(self, network, states, flat_next_states):
        """Replay the target network independently of the online network."""
        history = [hidden for _, hidden in self._steps(network, states)]
        return self.successors(network, flat_next_states, history)
