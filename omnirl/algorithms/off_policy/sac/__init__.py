"""SAC algorithm components."""

from omnirl.algorithms.base.policy import SoftActorCriticPolicy as Policy
from omnirl.buffers import ReplayBuffer

from .learner import Learner

Memory = {"uniform": ReplayBuffer}

__all__ = ["Learner", "Memory", "Policy"]
