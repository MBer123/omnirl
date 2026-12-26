import copy
import os

import ray
import torch
import torch.distributed as torch_dist
import torch.nn.functional as F
import torch.optim as optim

from omnirl.algorithms.base.learner import SoftActorCriticLearner
from omnirl.networks import QCriticNetwork
from omnirl.utils import tree_map


@ray.remote
class Learner(SoftActorCriticLearner):
    """
    SAC learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for discrete and continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        alpha: Initial temperature for all fields or a value per action field.
        target_entropy: Entropy targets by action field, inferred if omitted.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for both critic optimizers.
        alpha_lr: Learning rate for the temperature optimizer.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Whether the actor, critic or both update the shared encoder.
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

        # Initialize online network and target network
        critic_kwargs = network_kwargs["critic"].copy()
        critic_layer_type = critic_kwargs.pop("layer_type")
        critic_1 = QCriticNetwork(
            input_spec=self.input_spec,
            action_spec=action_spec,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )
        critic_2 = QCriticNetwork(
            input_spec=self.input_spec,
            action_spec=action_spec,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )

        self.critic_1 = critic_1.to(self.device)
        self.critic_2 = critic_2.to(self.device)
        self.target_critic_1 = copy.deepcopy(self.critic_1).to(self.device)
        self.target_critic_2 = copy.deepcopy(self.critic_2).to(self.device)

        self.critic_1.train()
        self.critic_2.train()

        self.target_critic_1.eval()
        self.target_critic_2.eval()

        self.train_critic_1 = self._wrap_ddp(self.critic_1)
        self.train_critic_2 = self._wrap_ddp(self.critic_2)
        if self.is_distributed:
            self.target_critic_1.load_state_dict(self.critic_1.state_dict())
            self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        # Initialize optimizer
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=critic_lr)

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        inputs = self._prepare_batch(batch)
        states, actions, indices, rewards_tensor, next_states, terminals_tensor = inputs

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
            samples = self._sample_actions(next_output, False)
            next_actions, next_probs, next_logs = samples
            next_q1 = self.target_critic_1(next_states, action=next_actions)
            next_q2 = self.target_critic_2(next_states, action=next_actions)

            # Compute soft state value
            next_q = torch.min(next_q1, next_q2)

            # Compute expectation for discrete action space
            expected_q = (next_probs * next_q).sum(dim=-1, keepdim=True)
            alpha = self.log_alpha.exp().unsqueeze(-1)
            soft_next_v = expected_q - next_logs @ alpha

            # Compute target values
            soft_next_v[terminals_tensor] = 0.0
            target = rewards_tensor + self.gamma * soft_next_v

        # Q(s, a) predicted by online network
        q1 = self.train_critic_1(states, action=actions)
        q2 = self.train_critic_2(states, action=actions)
        if indices is not None:
            q1 = q1.gather(1, indices)
            q2 = q2.gather(1, indices)

        # Update critic network
        critic_1_loss = F.mse_loss(q1, target)
        critic_2_loss = F.mse_loss(q2, target)
        self.critic_1_optimizer.zero_grad()
        self.critic_2_optimizer.zero_grad()
        critic_1_loss.backward(gradient=loss_scale)
        critic_2_loss.backward(gradient=loss_scale)
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.step()

        # Compute log probabilities for the actor update
        if not self.recurrent:
            output = self.train_actor(actor_input)
        new_actions, probs, expected_logs = self._sample_actions(output, True)

        # Freeze critic during actor update
        for p in self.critic_1.parameters():
            p.requires_grad_(False)
        for p in self.critic_2.parameters():
            p.requires_grad_(False)

        # Compute action value
        if self.encoder is not None:
            states = states.detach()
        q1 = self.critic_1(states, action=new_actions)
        q2 = self.critic_2(states, action=new_actions)
        q = torch.min(q1, q2)

        # Update actor network
        expected_q = (probs * q).sum(dim=-1, keepdim=True)
        actor_loss = (expected_logs @ alpha - expected_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()

        # Unfreeze critic after actor update
        for p in self.critic_1.parameters():
            p.requires_grad_(True)
        for p in self.critic_2.parameters():
            p.requires_grad_(True)

        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()
            features.backward(shared.grad)
            self.encoder_optimizer.step()

        # Soft update target network
        self._update_network_parameters(self.critic_1, self.target_critic_1)
        self._update_network_parameters(self.critic_2, self.target_critic_2)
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
                "critic_loss": ((critic_1_loss + critic_2_loss) / 2).item(),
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
            "critic_1": self._state_dict(self.critic_1),
            "critic_2": self._state_dict(self.critic_2),
            "target_critic_1": self._state_dict(self.target_critic_1),
            "target_critic_2": self._state_dict(self.target_critic_2),
            "log_alpha": self.log_alpha,
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_1_optimizer": self.critic_1_optimizer.state_dict(),
            "critic_2_optimizer": self.critic_2_optimizer.state_dict(),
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

        self.critic_1.load_state_dict(ckpt["critic_1"])
        self.critic_2.load_state_dict(ckpt["critic_2"])
        self.target_critic_1.load_state_dict(ckpt["target_critic_1"])
        self.target_critic_2.load_state_dict(ckpt["target_critic_2"])
        if self.encoder is not None:
            self.encoder.load_state_dict(ckpt["encoder"])
            self.target_encoder.load_state_dict(ckpt["target_encoder"])

        # Load alpha parameter
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))

        # Load actor, critic and alpha optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_1_optimizer.load_state_dict(ckpt["critic_1_optimizer"])
        self.critic_2_optimizer.load_state_dict(ckpt["critic_2_optimizer"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.load_state_dict(ckpt["encoder_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}
