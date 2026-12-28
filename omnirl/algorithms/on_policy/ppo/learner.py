import ray
import torch
import torch.distributed as torch_dist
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
        critic_lr: Learning rate for each critic optimizer.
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
        observations, actions, rewards, terminals, dones = tensors
        initial_states = batch.get("initial_hidden_states")
        B, T = rewards.shape
        states, flat_states, flat_next_states = observations
        log_probs_tensor = torch.as_tensor(batch["log_probs"], device=self.device)
        batch_shape = (B, T) if self.recurrent else (B * T,)
        loss_scales = self._loss_scales(batch_shape[0], self.num_minibatches)

        if not self.recurrent:
            states = flat_states
            for name, values in actions.items():
                actions[name] = values.flatten(0, 1)

        if initial_states is not None:
            func = lambda state: torch.as_tensor(state, device=self.device)
            initial_states = tree_map(func, initial_states)

        encoder_recurrent = self.encoder_recurrent

        # Compute GAE
        with torch.no_grad():
            if encoder_recurrent:
                args = (states, dones, initial_states, flat_next_states)
                _, flat_states, flat_next_states = self._actor_outputs(*args, act=False)
            elif self.encoder is not None:
                flat_states = self.encoder(flat_states)
                flat_next_states = self.encoder(flat_next_states)

            state_values = self.critic(flat_states).view(B, T)
            next_values = self.critic(flat_next_states).view(B, T)
            targets = self._gae(state_values, next_values, rewards, terminals, dones)
            advantages, returns, explained_var = targets

        log_probs_tensor = log_probs_tensor.reshape(batch_shape)
        advantages = advantages.reshape(batch_shape)
        returns = returns.reshape(batch_shape)

        batch_size = batch_shape[0]
        ratio_min = 1 - self.epsilon_clip
        ratio_max = 1 + self.epsilon_clip
        metrics = []
        early_stop = False

        # PPO mini-batch learning loop
        for _ in range(self.k_epochs):
            indices = torch.randperm(batch_size, device=self.device)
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
                    mb_dones = dones[mb_idx]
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
                clipped_ratios = torch.clamp(ratios, ratio_min, ratio_max)

                surrogate_1 = ratios * mb_advantages
                surrogate_2 = clipped_ratios * mb_advantages

                actor_loss = -torch.min(surrogate_1, surrogate_2).mean()
                critic_loss = F.mse_loss(new_state_values, mb_returns)
                entropy_loss = dist_entropy.mean()

                loss = actor_loss + self.vf_coef * critic_loss
                if self.ent_coef:
                    loss = loss - self.ent_coef * entropy_loss

                # Accumulate metrics on the training device until the update ends
                with torch.no_grad():
                    change = ratios - 1
                    kl = change - log_ratio
                    if self.target_kl is not None and self.is_distributed:
                        count = kl.new_tensor(kl.numel())
                        stats = torch.stack((kl.sum(), count))
                        torch_dist.all_reduce(stats)
                        approx_kl = stats[0] / stats[1]
                    else:
                        approx_kl = kl.mean()

                    clipped = change.abs() > self.epsilon_clip
                    clip_frac = clipped.float().mean()
                    logs = (actor_loss, critic_loss, entropy_loss, approx_kl, clip_frac)
                    metrics.append(torch.stack(logs))

                if self.target_kl is not None and approx_kl > 1.5 * self.target_kl:
                    early_stop = True
                    break

                self._optimize(loss, loss_scale)

            if early_stop:
                break

        names = ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_frac")
        means = torch.stack(metrics).mean(dim=0, dtype=torch.float64)
        log = dict(zip(names, means.tolist(), strict=True))
        log["explained_var"] = explained_var
        return self._finish_update(B * T, log)
