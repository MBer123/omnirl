import os

import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DeterministicLearner
from omnirl.utils import tree_map


@ray.remote
class Learner(DeterministicLearner):
    """
    TD3 learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        policy_noise: Standard deviation of Gaussian noise added to target actions.
        noise_clip: Maximum absolute value used to clip target policy noise.
        delay_time: Update interval for the actor and target networks.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for both critic optimizers.
        encoder_lr: Learning rate for the encoder optimizer.
        encoder_grad: Use actor, critic or both to update the shared encoder.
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
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        delay_time: int = 2,
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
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
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            encoder_lr=encoder_lr,
            encoder_grad=encoder_grad,
            critic_names=("critic_1", "critic_2"),
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

        # Initialize parameters
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.delay_time = delay_time

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        tensors = self._prepare_batch(batch)
        states, actions, rewards_tensor, next_states, terminals_tensor = tensors

        batch_size = rewards_tensor.numel()
        loss_scale = self._loss_scales(batch_size)[0]
        update_actor = (self.version + 1) % self.delay_time == 0

        if self.recurrent:
            dones = torch.tensor(batch["dones"], device=self.device)
            new_actions, next_actions, *encoder_outputs = self._sequence_actions(
                states=states,
                next_states=next_states,
                dones=dones,
                initial_states=batch["initial_hidden_states"],
                train=update_actor,
            )
            if encoder_outputs:
                features, shared, states, next_states = encoder_outputs

            if self.actor.recurrent:
                states = tree_map(lambda x: x.flatten(0, 1), states)
                next_states = tree_map(lambda x: x.flatten(0, 1), next_states)

            actions = tree_map(lambda x: x.flatten(0, 1), actions)
            rewards_tensor = rewards_tensor.flatten()
            terminals_tensor = terminals_tensor.flatten()
        else:
            actor_input = states
            if self.encoder is not None:
                features = self.train_encoder(states)
                shared, actor_input, states = self._detach_shared_features(features)
                with torch.no_grad():
                    next_states = self.target_encoder(next_states)

            new_actions = self.train_actor(actor_input) if update_actor else None
            with torch.no_grad():
                next_actions = self.target_actor(next_states)

        with torch.no_grad():
            # Compute target values using the target network
            if self.policy_noise:
                noise_clip = self.noise_clip
                for name, value in next_actions.items():
                    action_noise = torch.randn_like(value) * self.policy_noise
                    action_noise = torch.clamp(action_noise, -noise_clip, noise_clip)
                    next_actions[name] = torch.clamp(value + action_noise, -1, 1)

            next_q1 = self.target_critic_1(next_states, action=next_actions).view(-1)
            next_q2 = self.target_critic_2(next_states, action=next_actions).view(-1)
            next_q1[terminals_tensor] = 0.0
            next_q2[terminals_tensor] = 0.0
            target = rewards_tensor + self.gamma * torch.min(next_q1, next_q2)

        # Q(s, a) predicted by online network
        q1 = self.train_critic_1(states, action=actions).view(-1)
        q2 = self.train_critic_2(states, action=actions).view(-1)

        # Update critic network
        critic_1_loss = F.mse_loss(q1, target)
        critic_2_loss = F.mse_loss(q2, target)
        self.critic_1_optimizer.zero_grad()
        self.critic_2_optimizer.zero_grad()
        critic_1_loss.backward(gradient=loss_scale)
        critic_2_loss.backward(gradient=loss_scale)
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.step()

        # Delay update actor
        self.version += 1
        if not update_actor:
            if self.encoder_optimizer is not None and self.encoder_grad != "actor":
                self.encoder_optimizer.zero_grad()
                features.backward(shared.grad)
                self.encoder_optimizer.step()

            return {
                "log": {
                    "actor_loss": 0,
                    "critic_loss": ((critic_1_loss + critic_2_loss) / 2).item(),
                },
                "memory": {"version": self.version},
                "version": self.get_version(),
                "trained_samples": int(batch_size),
            }

        # Freeze critic_1 during actor update
        for p in self.critic_1.parameters():
            p.requires_grad_(False)

        # Update actor network
        if self.encoder is not None:
            states = states.detach()
        actor_loss = -torch.mean(self.critic_1(states, action=new_actions))
        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()

        # Unfreeze critic_1 after actor update
        for p in self.critic_1.parameters():
            p.requires_grad_(True)

        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()
            features.backward(shared.grad)
            self.encoder_optimizer.step()

        # Soft update target network
        self._update_network_parameters(self.actor, self.target_actor)
        self._update_network_parameters(self.critic_1, self.target_critic_1)
        self._update_network_parameters(self.critic_2, self.target_critic_2)
        if self.encoder is not None:
            self._update_network_parameters(self.encoder, self.target_encoder)

        return {
            "log": {
                "actor_loss": actor_loss.item(),
                "critic_loss": ((critic_1_loss + critic_2_loss) / 2).item(),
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
            "target_actor": self._state_dict(self.target_actor),
            "critic_1": self._state_dict(self.critic_1),
            "critic_2": self._state_dict(self.critic_2),
            "target_critic_1": self._state_dict(self.target_critic_1),
            "target_critic_2": self._state_dict(self.target_critic_2),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_1_optimizer": self.critic_1_optimizer.state_dict(),
            "critic_2_optimizer": self.critic_2_optimizer.state_dict(),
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
        self.target_actor.load_state_dict(ckpt["target_actor"])

        self.critic_1.load_state_dict(ckpt["critic_1"])
        self.critic_2.load_state_dict(ckpt["critic_2"])
        self.target_critic_1.load_state_dict(ckpt["target_critic_1"])
        self.target_critic_2.load_state_dict(ckpt["target_critic_2"])
        if self.encoder is not None:
            self.encoder.load_state_dict(ckpt["encoder"])
            self.target_encoder.load_state_dict(ckpt["target_encoder"])

        # Load actor and critic optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_1_optimizer.load_state_dict(ckpt["critic_1_optimizer"])
        self.critic_2_optimizer.load_state_dict(ckpt["critic_2_optimizer"])
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.load_state_dict(ckpt["encoder_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}
