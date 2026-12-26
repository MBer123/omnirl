import copy
import os

import ray
import torch
import torch.distributed as torch_dist
import torch.nn as nn
import torch.optim as optim

from omnirl.algorithms.base.learner import SoftActorCriticLearner
from omnirl.networks import QuantileCriticNetwork
from omnirl.utils import tree_map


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

        # Initialize parameters
        self.num_critics = num_critics
        self.num_quantiles = num_quantiles
        self.drop_per_net = drop_per_net

        # Initialize online network and target network
        critic_kwargs = network_kwargs["critic"].copy()
        critic_layer_type = critic_kwargs.pop("layer_type")
        critics = [
            QuantileCriticNetwork(
                input_spec=self.input_spec,
                action_spec=action_spec,
                layer_type=critic_layer_type,
                num_quantiles=num_quantiles,
                network_kwargs=critic_kwargs,
            )
            for _ in range(num_critics)
        ]
        online_list = [critic.to(self.device) for critic in critics]
        target_list = [copy.deepcopy(critic).to(self.device) for critic in critics]

        self.critics = nn.ModuleList(online_list)
        self.target_critics = nn.ModuleList(target_list)

        self.critics.train()
        self.target_critics.eval()

        if self.is_distributed:
            self.train_critics = [self._wrap_ddp(critic) for critic in self.critics]
            for critic, target_critic in zip(self.critics, self.target_critics):
                target_critic.load_state_dict(critic.state_dict())
        else:
            self.train_critics = self.critics

        # Initialize optimizer
        self.critic_optimizers = []
        for critic in self.critics:
            self.critic_optimizers.append(optim.Adam(critic.parameters(), lr=critic_lr))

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
        states, actions, _, rewards_tensor, next_states, terminals_tensor = inputs

        batch_size = rewards_tensor.numel()
        loss_scale = self._loss_scales(batch_size)[0]

        actor_input = states
        next_actor_input = next_states
        if self.encoder is not None and not self.encoder.recurrent:
            features = self.train_encoder(states)
            shared, actor_input, states = self._detach_shared_features(features)
            with torch.no_grad():
                next_actor_input = self.encoder(next_states)
                next_states = self.target_encoder(next_states)

        if self.recurrent:
            dones = torch.tensor(batch["dones"], device=self.device)
            output, next_output, *encoder_outputs = self._sequence_outputs(
                states=actor_input,
                next_states=next_actor_input,
                dones=dones,
                initial_states=batch["initial_hidden_states"],
            )
            if encoder_outputs:
                features, shared, states, next_states = encoder_outputs

            if self.actor.recurrent:
                states = tree_map(lambda x: x.flatten(0, 1), states)
                next_states = tree_map(lambda x: x.flatten(0, 1), next_states)
        else:
            with torch.no_grad():
                next_output = self.actor(next_actor_input)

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
            soft_next_quantiles[terminals_tensor] = 0.0
            target_quantiles = rewards_tensor + self.gamma * soft_next_quantiles

        # Quantiles predicted by online network
        quantiles_list = []
        for critic in self.train_critics:
            quantiles = critic(states, action=actions)
            quantiles_list.append(quantiles.squeeze(1))

        # Update critic network
        critic_loss = 0.0
        for quantiles in quantiles_list:
            huber_loss = self._quantile_huber_loss(quantiles, target_quantiles)
            critic_loss = critic_loss + huber_loss
        critic_loss = critic_loss / self.num_critics

        for optimizer in self.critic_optimizers:
            optimizer.zero_grad()
        critic_loss.backward(gradient=loss_scale)
        for optimizer in self.critic_optimizers:
            optimizer.step()

        # Compute log probabilities using re-sampling techology
        if not self.recurrent:
            output = self.train_actor(actor_input)
        new_actions, _, expected_logs = self._sample_actions(output, True)

        # Freeze critics during actor update
        for critic in self.critics:
            for p in critic.parameters():
                p.requires_grad_(False)

        # Compute action value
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

        # Unfreeze critics after actor update
        for critic in self.critics:
            for p in critic.parameters():
                p.requires_grad_(True)

        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()
            features.backward(shared.grad)
            self.encoder_optimizer.step()

        # Soft update target network
        for critic, target_critic in zip(self.critics, self.target_critics):
            self._update_network_parameters(critic, target_critic)
        if self.encoder is not None:
            self._update_network_parameters(self.encoder, self.target_encoder)

        # Update temperature
        error = expected_logs.detach().mean(dim=0) + self.target_entropy
        temp_loss = -torch.dot(self.log_alpha, error)

        self.alpha_optimizer.zero_grad()
        temp_loss.backward(gradient=loss_scale)
        if self.is_distributed:
            torch_dist.all_reduce(self.log_alpha.grad)
            self.log_alpha.grad.div_(torch_dist.get_world_size())
        self.alpha_optimizer.step()

        # Update model version
        self.version += 1

        return {
            "log": {
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
                "temp_loss": temp_loss.item(),
            },
            "memory": {"version": self.version},
            "version": self.get_version(),
            "trained_samples": int(batch_size),
        }

    def save_checkpoint(self):
        """Save actor, critic and optimizer into checkpoint file."""
        if self.rank != 0:
            return

        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")

        ckpt = {
            "actor": self._state_dict(self.actor),
            "critics": [self._state_dict(c) for c in self.critics],
            "target_critics": [self._state_dict(c) for c in self.target_critics],
            "log_alpha": self.log_alpha,
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizers": [op.state_dict() for op in self.critic_optimizers],
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "version": self.version,
        }
        if self.encoder is not None:
            ckpt["encoder"] = self._state_dict(self.encoder)
            ckpt["target_encoder"] = self._state_dict(self.target_encoder)
        if self.encoder_optimizer is not None:
            ckpt["encoder_optimizer"] = self.encoder_optimizer.state_dict()
        torch.save(ckpt, path)

        eval_path = os.path.join(self.ckpt_dir, f"agent_{self.version}.pth")
        torch.save(self.get_weights(), eval_path)

    def load_checkpoint(self):
        """Load actor, critic and optimizer from checkpoint file."""
        path = os.path.join(self.ckpt_dir, "checkpoint.ckpt")
        ckpt = torch.load(path, map_location=self.device)

        # Load both online and target network
        self.actor.load_state_dict(ckpt["actor"])

        critic_zip = zip(self.critics, ckpt["critics"], strict=True)
        for critic, state_dict in critic_zip:
            critic.load_state_dict(state_dict)

        target_zip = zip(self.target_critics, ckpt["target_critics"], strict=True)
        for target_critic, state_dict in target_zip:
            target_critic.load_state_dict(state_dict)
        if self.encoder is not None:
            self.encoder.load_state_dict(ckpt["encoder"])
            self.target_encoder.load_state_dict(ckpt["target_encoder"])

        # Load alpha parameter
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))

        # Load actor, critic and alpha optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])

        opt_zip = zip(self.critic_optimizers, ckpt["critic_optimizers"], strict=True)
        for optimizer, state_dict in opt_zip:
            optimizer.load_state_dict(state_dict)
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.load_state_dict(ckpt["encoder_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}
