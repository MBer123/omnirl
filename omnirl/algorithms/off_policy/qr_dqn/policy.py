from omnirl.algorithms.base.policy import DQNPolicy
from omnirl.networks import QuantileCriticNetwork


class Policy(DQNPolicy):
    """Use quantile predictions for QR-DQN actions."""

    network_type = QuantileCriticNetwork
