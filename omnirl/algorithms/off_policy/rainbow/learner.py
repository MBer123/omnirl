import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DQNLearner
from omnirl.networks import RainbowQNetwork


@ray.remote
class Learner(DQNLearner):
    """Train scalar or categorical DQN with optional Double Q and replay weights."""

    network_type = RainbowQNetwork

    def _projection(self, next_dist, rewards, discounts):
        """Project the Bellman target onto the fixed C51 support."""
        net = self.q_eval
        delta_z = (net.v_max - net.v_min) / (net.num_atoms - 1)
        atoms = rewards[:, None] + discounts[:, None] * net.support

        positions = ((atoms - net.v_min) / delta_z).clamp(0, net.num_atoms - 1)
        lower = positions.floor().long()
        upper = positions.ceil().long()
        fraction = positions - lower

        target = torch.zeros_like(next_dist)
        target.scatter_add_(1, lower, next_dist * (1 - fraction))
        target.scatter_add_(1, upper, next_dist * fraction)
        return target

    def learn(self, batch):
        """Select successor actions, evaluate targets and update the Q-network."""
        if self.q_eval.noisy_net:
            self.q_eval.reset_noise()
            self.q_target.reset_noise()

        states, actions, rewards, next_states, terminals = self._prepare_batch(batch)
        values, next_target, selector = self._q_values(states, next_states, batch)

        batch_size = rewards.numel()
        rows = torch.arange(batch_size, device=self.device)
        predicted = values[rows, actions]

        next_q_values = self.q_eval.q_values(selector)
        next_actions = next_q_values.argmax(dim=-1)
        following = next_target[rows, next_actions]

        categorical = self.q_eval.num_atoms > 1
        if categorical:
            rewards, discounts, following = self._n_step(batch, rewards, following)
            discounts = discounts * (~terminals).float()

            next_dist = following.softmax(dim=-1)
            target = self._projection(next_dist, rewards, discounts)
            log_probs = predicted.log_softmax(dim=-1)
            losses = -(target * log_probs).sum(dim=-1)
        else:
            target = self._td_target(batch, rewards, terminals, following)
            losses = F.smooth_l1_loss(predicted, target, reduction="none")

        feedback = {}
        if "weights" in batch:
            # Prioritize unweighted KL divergence for C51 and TD error otherwise.
            if categorical:
                kl = F.kl_div(log_probs.detach(), target, reduction="none")
                priorities = kl.sum(dim=-1).clamp_min(0)
            else:
                priorities = (target - predicted.detach()).abs()

            weights = torch.as_tensor(batch["weights"], device=self.device)
            priorities = priorities.view(batch["rewards"].shape)
            losses = losses.view(len(weights), -1)
            losses = losses * weights[:, None]

            feedback = {
                "priorities": priorities.cpu().numpy(),
                "indices": batch["indices"],
                "generations": batch["generations"],
            }

        loss = losses.mean()
        self._optimize_q(loss, batch_size)
        self._soft_update(self.q_eval, self.q_target)
        return self._finish_update(batch_size, {"loss": loss.item()}, feedback)
