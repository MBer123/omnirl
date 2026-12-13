import torch
import torch.nn as nn

from omnirl.utils import tree_map


class CUDAGraphInference:
    """
    Replay a single captured forward pass for fixed-size CUDA batches.

    Args:
        model: A graph-safe model taking one state tensor and returning tensors.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.graph = None
        self.static_input = None
        self.static_output = None

    def _capture(self, state):
        """Warm up on a side stream and capture the first input shape."""
        with torch.cuda.device(state.device):
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            static_input = state.clone()

            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self.model(static_input)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_output = self.model(static_input)
            current.wait_stream(stream)

        self.static_input = static_input
        self.static_output = static_output
        self.graph = graph

    @torch.inference_mode()
    def __call__(self, state: torch.Tensor):
        """Run inference, using eager execution for incompatible inputs."""
        if not state.is_cuda or self.model.training:
            return self.model(state)

        if self.graph is None:
            self._capture(state)
        elif (
            state.shape != self.static_input.shape
            or state.dtype != self.static_input.dtype
            or state.device != self.static_input.device
        ):
            return self.model(state)
        else:
            self.static_input.copy_(state)

        self.graph.replay()
        return tree_map(torch.clone, self.static_output)
