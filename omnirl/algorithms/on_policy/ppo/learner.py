import os

import ray
import torch
import torch.distributed as torch_dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
from torch.nn.parallel import DistributedDataParallel as DDP

from omnirl.algorithms.base import BaseLearner
from omnirl.networks.actors import StochasticActorNetwork
from omnirl.networks.critics import ValueCriticNetwork
from omnirl.utils.tree import tree_map


@ray.remote
class Learner(BaseLearner):
    """
    PPO learner agent.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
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
        max_grad_norm: Maximum gradient norm used for gradient clipping.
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
        state_dim: int | tuple[int, int, int],
        action_dim: int,
        is_continuous: bool = False,
        network_kwargs: dict | None = None,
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
            seed=seed,
            ckpt_dir=ckpt_dir,
            device=device,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.gamma = gamma
        self.lambda_ = lambda_
        self.epsilon_clip = epsilon_clip
        self.k_epochs = k_epochs
        self.num_minibatches = num_minibatches
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.is_continuous = is_continuous
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl

        # Initialize actor and critic networks
        network_kwargs = dict(network_kwargs or {})
        actor_kwargs = dict(network_kwargs.get("actor", network_kwargs))
        critic_kwargs = dict(network_kwargs.get("critic", network_kwargs))
        actor_layer_type = actor_kwargs.pop("layer_type")
        critic_layer_type = critic_kwargs.pop("layer_type")
        log_std_min = actor_kwargs.pop("log_std_min", -20.0)
        log_std_max = actor_kwargs.pop("log_std_max", 2.0)

        actor = StochasticActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            is_continuous=is_continuous,
            layer_type=actor_layer_type,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            network_kwargs=actor_kwargs,
        )
        critic = ValueCriticNetwork(
            state_dim=state_dim,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)

        self.actor.train()
        self.critic.train()

        if self.is_distributed:
            ddp_kwargs = {"device_ids": [0]} if self.device.type == "cuda" else {}
            self.train_actor = DDP(self.actor, **ddp_kwargs)
            self.train_critic = DDP(self.critic, **ddp_kwargs)
        else:
            self.train_actor = self.actor
            self.train_critic = self.critic

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

    def get_weights(self):
        """Export actor network weights."""
        return self._state_dict(self.actor)

    def _actor_outputs(self, states, dones, initial_states):
        """Return actor predictions in chunk-major order for all rollout steps."""
        if not self.actor.recurrent:
            return self.train_actor(states.flatten(0, 1))

        def to_network_layout(state):
            tensor = torch.as_tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        hidden = None
        if initial_states is not None:
            hidden = tree_map(to_network_layout, initial_states)
        outputs = []
        for t, observations in enumerate(states.unbind(1)):
            output, hidden = self.train_actor(observations, hidden)
            outputs.append(output)

            if t + 1 < states.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    hidden = self.actor.reset_hidden_states(hidden, rows=rows)

        return tree_map(lambda *steps: torch.stack(steps, 1).flatten(0, 1), *outputs)

    def _evaluate_action(self, output, actions_tensor):
        """Evaluate action log probabilities and entropies under the current policy."""
        if self.is_continuous:
            action_mean, action_log_std = output

            action_std = action_log_std.exp()
            dist = Normal(action_mean, action_std)

            dist_entropy = dist.entropy().sum(dim=-1)
            log_probs = dist.log_prob(actions_tensor).sum(dim=-1)
        else:
            dist = Categorical(logits=output)

            dist_entropy = dist.entropy()
            log_probs = dist.log_prob(actions_tensor)

        return {
            "log_probs": log_probs.view(-1),
            "dist_entropy": dist_entropy.view(-1),
        }

    def learn(self, batch):
        """Sample a batch from rollout buffer and update actor and critic networks."""
        states_tensor = torch.tensor(batch["states"], device=self.device)
        actions_tensor = torch.tensor(batch["actions"], device=self.device)
        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        next_states_tensor = torch.tensor(batch["next_states"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)
        dones_tensor = torch.tensor(batch["dones"], device=self.device)
        log_probs_tensor = torch.tensor(batch["log_probs"], device=self.device)

        states_tensor = states_tensor.float()
        next_states_tensor = next_states_tensor.float()
        terminals_tensor = terminals_tensor.float()
        dones_tensor = dones_tensor.float()

        B, T = rewards_tensor.shape
        batch_shape = (B, T) if self.actor.recurrent else (B * T, 1)
        loss_scales = self._loss_scales(batch_shape[0], self.num_minibatches)

        # Compute GAE
        with torch.no_grad():
            flat_states = states_tensor.view(B * T, *states_tensor.shape[2:])
            flat_next_states = next_states_tensor.view(B * T, *states_tensor.shape[2:])

            state_values = self.critic(flat_states).squeeze(-1)
            next_state_values = self.critic(flat_next_states).squeeze(-1)

            state_values = state_values.view(B, T)
            next_state_values = next_state_values.view(B, T)

            next_state_values = next_state_values * (1.0 - terminals_tensor)
            td_target = rewards_tensor + self.gamma * next_state_values
            deltas = td_target - state_values

            advantages = torch.zeros_like(rewards_tensor, device=self.device)
            gae = torch.zeros(B, device=self.device)

            for t in reversed(range(T)):
                gamma_lambda = self.gamma * self.lambda_ * (1.0 - dones_tensor[:, t])
                gae = deltas[:, t] + gamma_lambda * gae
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

        states_tensor = flat_states.unflatten(0, batch_shape)
        if self.is_continuous:
            actions_tensor = actions_tensor.reshape(*batch_shape, -1)
        else:
            actions_tensor = actions_tensor.reshape(batch_shape)
        log_probs_tensor = log_probs_tensor.reshape(batch_shape)
        advantages = advantages.reshape(batch_shape)
        returns = returns.reshape(batch_shape)

        initial_states = batch.get("initial_hidden_states")
        if initial_states is not None:
            func = lambda state: torch.tensor(state, device=self.device)
            initial_states = tree_map(func, initial_states)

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
                mb_states = states_tensor[mb_idx]
                mb_actions = actions_tensor[mb_idx].flatten(0, 1)
                mb_old_log_probs = log_probs_tensor[mb_idx].flatten()
                mb_advantages = advantages[mb_idx].flatten()
                mb_returns = returns[mb_idx].flatten()
                mb_dones = dones_tensor[mb_idx] if self.actor.recurrent else None
                mb_initial_states = None
                if initial_states is not None:
                    mb_initial_states = tuple(state[mb_idx] for state in initial_states)

                output = self._actor_outputs(mb_states, mb_dones, mb_initial_states)
                new_state_values = self.train_critic(mb_states.flatten(0, 1)).view(-1)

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
                loss.backward(gradient=loss_scale)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                self.critic_optimizer.step()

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

    def save_checkpoint(self):
        """Save actor, critic and optimizer into checkpoint file."""
        if self.rank != 0:
            return

        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")

        ckpt = {
            "actor": self._state_dict(self.actor),
            "critic": self._state_dict(self.critic),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "version": self.version,
        }
        torch.save(ckpt, path)

        eval_path = os.path.join(self.ckpt_dir, f"agent_{self.version}.pth")
        torch.save(self._state_dict(self.actor), eval_path)

    def load_checkpoint(self):
        """Load actor, critic and optimizer from checkpoint file."""
        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        ckpt = torch.load(path, map_location=self.device)

        # Load actor and critic networks
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])

        # Load optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}

    def load_model(self, model_path):
        """Load actor from pre-trained model weights."""
        path = os.path.join(self.ckpt_dir, model_path)
        state_dict = torch.load(path, map_location=self.device)

        # Load actor network
        self.actor.load_state_dict(state_dict)

        # Load model version
        self.version = int(model_path.removeprefix("agent_").removesuffix(".pth"))
