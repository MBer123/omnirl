"""Shared building blocks for OmniRL networks."""

from .inference import CUDAGraphInference
from .network import Network

__all__ = ["CUDAGraphInference", "Network"]
