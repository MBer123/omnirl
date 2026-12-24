"""Network architectures used by OmniRL algorithms."""

from .actors import (
    DeterministicActorNetwork,
    StochasticActorNetwork,
)
from .critics import (
    CategoricalQNetwork,
    DuelingQNetwork,
    QCriticNetwork,
    QuantileCriticNetwork,
    ValueCriticNetwork,
)

__all__ = [
    "CategoricalQNetwork",
    "DeterministicActorNetwork",
    "DuelingQNetwork",
    "QCriticNetwork",
    "QuantileCriticNetwork",
    "StochasticActorNetwork",
    "ValueCriticNetwork",
]
