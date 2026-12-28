import ray
import torch
import torch.nn as nn

from omnirl.algorithms.base.learner import SoftActorCriticLearner
from omnirl.networks import QuantileCriticNetwork


@ray.remote
class Learner(SoftActorCriticLearner):
    """
    TQC learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        alpha: Initial temperature for all fields or a value per action field.
        target_entropy: Entropy targets by action field, inferred if omitted.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for each critic optimizer.
        alpha_lr: Learning rate for the temperature optimizer.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Whether the actor, critic or both update the shared encoder.
        num_critics: Number of distributional critic networks.
        num_quantiles: Number of quantiles.
        drop_per_net: Number of quantiles per critic to drop from the pooled targets.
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
        tau: float = 0.005,
        alpha: float | dict = 0.1,
        target_entropy: dict | None = None,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
        alpha_lr: float = 0.0003,
        encoder_lr: float | None = None,
        encoder_grad: str = "both",
        num_critics: int = 5,
        num_quantiles: int = 25,
        drop_per_net: int = 2,
        device: str = "cpu",
        seed: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        # Initialize parameters
        self.num_critics = num_critics
        self.num_quantiles = num_quantiles
        self.drop_per_net = drop_per_net

        super().__init__(
            obs_spec=obs_spec,
            action_spec=action_spec,
            network_kwargs=network_kwargs,
            ckpt_dir=ckpt_dir,
            gamma=gamma,
            tau=tau,
            alpha=alpha,
            target_entropy=target_entropy,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            alpha_lr=alpha_lr,
            encoder_lr=encoder_lr,
            encoder_grad=encoder_grad,
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

    def _init_critics(self, input_spec, config, critic_lr):
        """Build the ensemble and copy the synchronized critics into the targets."""
        options = {**config, "num_quantiles": self.num_quantiles}
        self.critics = nn.ModuleList()
        for _ in range(self.num_critics):
            critic = QuantileCriticNetwork(input_spec, self.action_spec, options)
            self.critics.append(critic.to(self.device))

        self.train_critics = [self._wrap_ddp(critic) for critic in self.critics]
        self.target_critics = self._make_target(self.critics)
        params = self.critics.parameters()
        self.critic_optimizer = self._make_optimizer(params, critic_lr)

    def _checkpoint_items(self):
        """Include the complete ensemble, its targets and the optimizer."""
        items = super()._checkpoint_items()
        items["critics"] = self.critics
        items["target_critics"] = self.target_critics
        items["critic_optimizer"] = self.critic_optimizer
        return items

    def _quantile_huber_loss(self, current_quantiles, target_quantiles):
        """Huber loss for two quantiles."""
        td = target_quantiles.unsqueeze(1) - current_quantiles.unsqueeze(2)
        abs_td = td.abs()

        huber = torch.where(abs_td <= 1.0, 0.5 * td.pow(2), abs_td - 0.5)

        arange = torch.arange(self.num_quantiles, device=self.device)
        taus = ((arange + 0.5) / self.num_quantiles).view(1, self.num_quantiles, 1)

        loss = torch.abs(taus - (td.detach() < 0).float()) * huber
        return loss.sum(dim=1).mean()

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        inputs = self._prepare_batch(batch)
        states, actions, _, rewards, next_states, terminals = inputs

        batch_size = rewards.numel()
        loss_scale = self._loss_scales(batch_size)[0]

        outputs = self._policy_outputs(batch, states, next_states)
        output, next_output, states, next_states, features, shared = outputs

        with torch.no_grad():
            # Compute next log probabilities
            next_actions, _, next_logs = self._sample_actions(next_output, False)

            # Next quantiles
            next_quantiles = []
            for target_critic in self.target_critics:
                quantiles = target_critic(next_states, action=next_actions)
                next_quantiles.append(quantiles.squeeze(1))
            next_quantiles = torch.cat(next_quantiles, dim=-1)
            next_quantiles, _ = torch.sort(next_quantiles, dim=-1)

            # Drop top k quantiles to avoid over-estimating
            num_drop = self.drop_per_net * self.num_critics
            if num_drop > 0:
                next_quantiles = next_quantiles[..., :-num_drop]

            alpha = self.log_alpha.exp().unsqueeze(-1)
            soft_next_quantiles = next_quantiles - next_logs @ alpha

            # Compute target values
            soft_next_quantiles[terminals] = 0.0
            target_quantiles = rewards + self.gamma * soft_next_quantiles

        # Average the quantile regression loss across critics
        losses = []
        for critic in self.train_critics:
            quantiles = critic(states, action=actions).squeeze(1)
            losses.append(self._quantile_huber_loss(quantiles, target_quantiles))

        critic_loss = sum(losses) / self.num_critics
        self.critic_optimizer.zero_grad()
        critic_loss.backward(gradient=loss_scale)
        self.critic_optimizer.step()

        # Freeze critic parameters while differentiating the actor objective
        new_actions, _, expected_logs = self._sample_actions(output, True)
        self.critics.requires_grad_(False)
        if self.encoder is not None:
            states = states.detach()
        q = []
        for critic in self.critics:
            q.append(critic(states, action=new_actions))
        q = torch.cat(q, dim=-1).mean(dim=-1)

        # Update actor network
        actor_loss = (expected_logs @ alpha - q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()

        self.critics.requires_grad_(True)
        self._update_encoder(features, shared)

        # Soft update target network
        self._soft_update(self.critics, self.target_critics)
        if self.encoder is not None:
            self._soft_update(self.encoder, self.target_encoder)

        # Update temperature
        error = expected_logs.detach().mean(dim=0) + self.target_entropy
        temp_loss = -torch.dot(self.log_alpha, error)

        self._update_temperature(temp_loss, loss_scale)

        log = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "temp_loss": temp_loss.item(),
        }
        return self._finish_update(batch_size, log)
