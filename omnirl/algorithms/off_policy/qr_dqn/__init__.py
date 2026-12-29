"""Quantile regression DQN algorithm components."""

from omnirl.buffers import ReplayBuffer

from .learner import Learner
from .policy import Policy

Memory = {"uniform": ReplayBuffer}

__all__ = ["Learner", "Memory", "Policy"]
