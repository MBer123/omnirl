"""IMPALA algorithm components."""

from omnirl.algorithms.base.policy import StochasticPolicy as Policy
from omnirl.buffers import RolloutBuffer

from .learner import Learner

Memory = {"rollout": RolloutBuffer}

__all__ = ["Learner", "Memory", "Policy"]
