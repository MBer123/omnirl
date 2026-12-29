import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DQNLearner


@ray.remote
class Learner(DQNLearner):
    """
    PER-DQN learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete action fields.
        network_kwargs: Keyword arguments used to build the network.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        lr: Learning rate for the q net optimizer.
        max_grad_norm: Maximum gradient norm used for clipping.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def learn(self, batch):
        """Update the online Q-network and softly track it with the target."""
        states, actions, rewards, next_states, terminals = self._prepare_batch(batch)
        predictions = self._q_values(states, next_states, batch, online_next=True)
        values, next_target, next_online = predictions

        # Select successor actions online and evaluate them on the target network
        next_actions = next_online.argmax(dim=-1, keepdim=True)
        next_q = next_target.gather(-1, next_actions).squeeze(-1)
        next_q[terminals] = 0.0
        target = rewards + self.gamma * next_q
        predicted = values.gather(-1, actions[..., None]).squeeze(-1)

        # Weight each transition or recurrent fragment by its sampling probability
        weights = torch.as_tensor(batch["weights"], device=self.device).float()
        errors = target - predicted.detach()
        losses = F.smooth_l1_loss(predicted, target, reduction="none")
        if self.q_eval.recurrent:
            shape = batch["rewards"].shape
            weights = weights.unsqueeze(-1)
            errors = errors.view(shape)
            losses = losses.view(shape)
        loss = (weights * losses).mean()
        batch_size = rewards.numel()

        self._optimize_q(loss, batch_size)
        self._soft_update(self.q_eval, self.q_target)

        feedback = {
            "priorities": errors.abs().cpu().numpy(),
            "indices": batch["indices"],
            "generations": batch["generations"],
        }
        return self._finish_update(batch_size, {"loss": loss.item()}, feedback)
