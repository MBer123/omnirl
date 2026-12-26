import ray
import torch
import torch.distributed as torch_dist
import torch.nn as nn
import torch.nn.functional as F

from omnirl.algorithms.base.learner import StochasticLearner
from omnirl.utils import tree_map


@ray.remote
class Learner(StochasticLearner):
    """
    PPO learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        lambda_: GAE lambda used for generalized advantage estimation.
        ent_coef: Entropy regularization coefficient used to encourage exploration.
        vf_coef: Coefficient for the critic loss in the total optimization objective.
        k_epochs: Number of optimization epochs performed for each rollout batch.
        num_minibatches: Number of minibatches per epoch.
        epsilon_clip: Clipping range used in the PPO surrogate objective.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for the critic optimizer.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Whether the actor, critic or both update the shared encoder.
        max_grad_norm: Maximum gradient norm used for clipping.
        target_kl: KL threshold for early stopping, or None to disable.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def __init__(
        self,
        obs_spec: dict,
        action_spec: dict,
        network_kwargs: dict,
        ckpt_dir: str = "checkpoints",
        gamma: float = 0.99,
        lambda_: float = 0.95,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        k_epochs: int = 3,
        num_minibatches: int = 8,
        epsilon_clip: float = 0.1,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        encoder_lr: float | None = None,
        encoder_grad: str = "both",
        max_grad_norm: float = 0.5,
        target_kl: float | None = None,
        device: str = "cpu",
        seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            network_kwargs=network_kwargs,
            ckpt_dir=ckpt_dir,
            gamma=gamma,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            encoder_lr=encoder_lr,
            encoder_grad=encoder_grad,
            max_grad_norm=max_grad_norm,
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.lambda_ = lambda_
        self.epsilon_clip = epsilon_clip
        self.k_epochs = k_epochs
        self.num_minibatches = num_minibatches
        self.target_kl = target_kl

    def learn(self, batch):
        """Sample a batch from rollout buffer and update actor and critic networks."""
        tensors = self._prepare_batch(batch)
        observations, actions, rewards_tensor, terminals_tensor, dones_tensor = tensors
        states, flat_states, flat_next_states = observations
        log_probs_tensor = torch.tensor(batch["log_probs"], device=self.device)

        B, T = rewards_tensor.shape
        batch_shape = (B, T) if self.recurrent else (B * T,)
        loss_scales = self._loss_scales(batch_shape[0], self.num_minibatches)

        if not self.recurrent:
            states = flat_states
            for name, values in actions.items():
                actions[name] = values.flatten(0, 1)

        initial_states = batch.get("initial_hidden_states")
        if initial_states is not None:
            func = lambda state: torch.tensor(state, device=self.device)
            initial_states = tree_map(func, initial_states)

        encoder_recurrent = self.encoder is not None and self.encoder.recurrent

        # Compute GAE
        with torch.no_grad():
            if encoder_recurrent:
                args = states, dones_tensor, initial_states, flat_next_states
                _, flat_states, flat_next_states = self._actor_outputs(*args, act=False)
            elif self.encoder is not None:
                flat_states = self.encoder(flat_states)
                flat_next_states = self.encoder(flat_next_states)

            state_values = self.critic(flat_states).squeeze(-1)
            next_state_values = self.critic(flat_next_states).squeeze(-1)

            state_values = state_values.view(B, T)
            next_state_values = next_state_values.view(B, T)

            next_state_values = next_state_values * (1.0 - terminals_tensor)
            td_target = rewards_tensor + self.gamma * next_state_values
            deltas = td_target - state_values

            advantages = torch.zeros_like(rewards_tensor, device=self.device)
            gae = torch.zeros(B, device=self.device)
            discounts = self.gamma * self.lambda_ * (1.0 - dones_tensor)

            for t in reversed(range(T)):
                gae = deltas[:, t] + discounts[:, t] * gae
                advantages[:, t] = gae

            returns = advantages + state_values

            # Global statistics: sum(A), sum(A^2), sum(R), sum(R^2), sample count
            stats = torch.stack(
                (
                    advantages.sum(dtype=torch.float64),
                    advantages.double().square().sum(),
                    returns.sum(dtype=torch.float64),
                    returns.double().square().sum(),
                    advantages.new_tensor(advantages.numel(), dtype=torch.float64),
                )
            )
            if self.is_distributed:
                torch_dist.all_reduce(stats)

            advantage_sum = stats[0]
            advantage_square_sum = stats[1]
            return_sum = stats[2]
            return_square_sum = stats[3]
            count = stats[4]

            advantage_var = advantage_square_sum - advantage_sum.square() / count
            advantage_var = (advantage_var / (count - 1).clamp_min(1)).clamp_min(0)

            return_var = return_square_sum - return_sum.square() / count
            return_var = (return_var / (count - 1).clamp_min(1)).clamp_min(0)

            advantage_mean = advantage_sum / count
            advantage_mean = advantage_mean.to(advantages)
            advantage_std = advantage_var.sqrt().to(advantages)
            advantages = (advantages - advantage_mean) / (advantage_std + 1e-8)

            explained_var = (1 - advantage_var / (return_var + 1e-8)).item()

        log_probs_tensor = log_probs_tensor.reshape(batch_shape)
        advantages = advantages.reshape(batch_shape)
        returns = returns.reshape(batch_shape)

        N = batch_shape[0]
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_frac = 0.0
        num_minibatches = 0
        early_stop = False

        # PPO mini-batch learning loop
        for _ in range(self.k_epochs):
            indices = torch.randperm(N, device=self.device)
            minibatch_indices = torch.tensor_split(indices, len(loss_scales))

            for mb_idx, loss_scale in zip(minibatch_indices, loss_scales):
                mb_states = {name: values[mb_idx] for name, values in states.items()}
                mb_actions = {name: values[mb_idx] for name, values in actions.items()}
                mb_old_log_probs = log_probs_tensor[mb_idx].flatten()
                mb_advantages = advantages[mb_idx].flatten()
                mb_returns = returns[mb_idx].flatten()

                actor_input = mb_states
                if self.encoder is not None and not encoder_recurrent:
                    actor_input = mb_states = self.train_encoder(mb_states)
                    if self.encoder_grad == "critic":
                        actor_input = mb_states.detach()

                if self.recurrent:
                    mb_dones = dones_tensor[mb_idx]
                    mb_initial = None
                    if initial_states is not None:
                        mb_initial = tree_map(lambda s: s[mb_idx], initial_states)
                    output = self._actor_outputs(actor_input, mb_dones, mb_initial)
                    if encoder_recurrent:
                        output, mb_states, _ = output
                    else:
                        mb_states = tree_map(lambda x: x.flatten(0, 1), mb_states)
                    for name, values in mb_actions.items():
                        mb_actions[name] = values.flatten(0, 1)
                else:
                    output = self.train_actor(actor_input)

                if self.encoder is not None and self.encoder_grad == "actor":
                    mb_states = mb_states.detach()
                new_state_values = self.train_critic(mb_states).view(-1)

                results = self._evaluate_action(output, mb_actions)
                new_log_probs = results["log_probs"]
                dist_entropy = results["dist_entropy"]

                log_ratio = new_log_probs - mb_old_log_probs
                ratios = torch.exp(log_ratio)
                ratio_max = 1 + self.epsilon_clip
                ratio_min = 1 - self.epsilon_clip
                cliped_ratios = torch.clamp(ratios, ratio_min, ratio_max)

                surrogate_1 = ratios * mb_advantages
                surrogate_2 = cliped_ratios * mb_advantages

                actor_loss = -torch.min(surrogate_1, surrogate_2).mean()
                critic_loss = F.mse_loss(new_state_values, mb_returns)
                entropy_loss = dist_entropy.mean()

                loss = actor_loss + self.vf_coef * critic_loss
                loss = loss - self.ent_coef * entropy_loss

                with torch.no_grad():
                    kl = ratios - 1 - log_ratio
                    if self.target_kl is not None and self.is_distributed:
                        stats = torch.stack((kl.sum(), kl.new_tensor(kl.numel())))
                        torch_dist.all_reduce(stats)
                        approx_kl = (stats[0] / stats[1]).item()
                    else:
                        approx_kl = kl.mean().item()
                clip_frac = (torch.abs(ratios - 1.0) > self.epsilon_clip).float().mean()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy_loss.item()
                total_approx_kl += approx_kl
                total_clip_frac += clip_frac.item()
                num_minibatches += 1

                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    early_stop = True
                    break

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                if self.encoder_optimizer is not None:
                    self.encoder_optimizer.zero_grad()
                loss.backward(gradient=loss_scale)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                if self.encoder_optimizer is not None:
                    params = self.encoder.parameters()
                    nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                    self.encoder_optimizer.step()

            if early_stop:
                break

        # Update model version
        self.version += 1

        return {
            "log": {
                "actor_loss": total_actor_loss / num_minibatches,
                "critic_loss": total_critic_loss / num_minibatches,
                "entropy": total_entropy / num_minibatches,
                "approx_kl": total_approx_kl / num_minibatches,
                "clip_frac": total_clip_frac / num_minibatches,
                "explained_var": explained_var,
            },
            "memory": {"version": self.version},
            "version": self.get_version(),
            "trained_samples": int(B * T),
        }
