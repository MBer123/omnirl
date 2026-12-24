import torch
import torch.nn as nn
from torch.utils._pytree import tree_flatten

from omnirl.utils import tree_map


class CUDAGraphInference:
    """
    Replay a single captured forward pass for fixed-size CUDA batches.

    Args:
        model: A graph-safe model accepting a dictionary of tensors on one device.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.graph = None
        self.static_input = None
        self.static_output = None
        self.output_spec = None

    def _capture(self, state, device):
        """Warm up on a side stream and capture the first input batch."""
        with torch.cuda.device(device):
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            static_input = tree_map(torch.clone, state)

            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self.model(static_input)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_output = self.model(static_input)
            current.wait_stream(stream)

        self.static_input = static_input
        self.static_output, self.output_spec = tree_flatten(static_output)
        self.graph = graph

    @torch.inference_mode()
    def __call__(self, state: dict[str, torch.Tensor]):
        """Run inference, using eager execution for incompatible inputs."""
        if self.model.training:
            return self.model(state)

        device = next(iter(state.values())).device
        if device.type != "cuda":
            return self.model(state)

        if self.graph is None:
            self._capture(state, device)
        else:
            static = self.static_input
            if state.keys() != static.keys():
                return self.model(state)

            for name, value in state.items():
                target = static[name]
                shape_mismatch = value.shape != target.shape
                dtype_mismatch = value.dtype != target.dtype
                device_mismatch = value.device != target.device
                if shape_mismatch or dtype_mismatch or device_mismatch:
                    return self.model(state)

                target.copy_(value)

        self.graph.replay()
        outputs = [value.clone() for value in self.static_output]
        return self.output_spec.unflatten(outputs)
