import ray
import torch

from omnirl.algorithms.base.learner import DQNLearner
from omnirl.networks import QuantileCriticNetwork


@ray.remote
class Learner(DQNLearner):
    """Train QR-DQN using the quantile Huber loss."""

    network_type = QuantileCriticNetwork

    def _quantile_huber_loss(self, current_quantiles, target_quantiles):
        """Compute the quantile Huber loss."""
        td = target_quantiles.unsqueeze(1) - current_quantiles.unsqueeze(2)
        abs_td = td.abs()

        huber = torch.where(abs_td <= 1.0, 0.5 * td.pow(2), abs_td - 0.5)

        num_quantiles = current_quantiles.size(-1)
        arange = torch.arange(num_quantiles, device=self.device)
        taus = ((arange + 0.5) / num_quantiles).view(1, num_quantiles, 1)

        loss = torch.abs(taus - (td.detach() < 0).float()) * huber
        return loss.sum(dim=2).mean()

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        states, actions, rewards, next_states, terminals = self._prepare_batch(batch)
        quantiles, next_quantiles, selector = self._q_values(states, next_states, batch)
        batch_size = rewards.numel()
        batch_indices = torch.arange(batch_size, device=self.device)

        with torch.no_grad():
            # Select the next action and gather its target quantiles.
            next_q_values = self.q_eval.q_values(selector)
            next_actions = next_q_values.argmax(dim=-1)
            following = next_quantiles[batch_indices, next_actions]

            # Bellman target quantiles
            rewards = rewards.unsqueeze(1)
            target_quantiles = self._td_target(batch, rewards, terminals, following)

        # Quantiles predicted by online network
        quantiles = quantiles[batch_indices, actions]

        # Quantile Huber loss
        loss = self._quantile_huber_loss(quantiles, target_quantiles)

        self._optimize_q(loss, batch_size)
        self._soft_update(self.q_eval, self.q_target)
        return self._finish_update(batch_size, {"loss": loss.item()}, memory={})
