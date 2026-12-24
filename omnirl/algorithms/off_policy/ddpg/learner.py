import os

import ray
import torch
import torch.nn.functional as F

from omnirl.algorithms.base.learner import DeterministicLearner
from omnirl.utils import tree_map


@ray.remote
class Learner(DeterministicLearner):
    """
    DDPG learner agent.

    Args:
        obs_spec: Shape and data type of each observation field.
        action_spec: Specifications for continuous action fields.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for the critic optimizer.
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
        actor_lr: float = 0.0003,
        critic_lr: float = 0.0003,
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
            critic_names=("critic",),
            device=device,
            seed=seed,
            rank=rank,
            world_size=world_size,
            master_addr=master_addr,
            master_port=master_port,
        )

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        tensors = self._prepare_batch(batch)
        states, actions, rewards_tensor, next_states, terminals_tensor = tensors

        batch_size = rewards_tensor.numel()
        loss_scale = self._loss_scales(batch_size)[0]

        if self.actor.recurrent:
            dones = torch.tensor(batch["dones"], device=self.device)
            new_actions, next_actions = self._sequence_actions(
                states=states,
                next_states=next_states,
                dones=dones,
                initial_states=batch["initial_hidden_states"],
            )
            states = tree_map(lambda x: x.flatten(0, 1), states)
            next_states = tree_map(lambda x: x.flatten(0, 1), next_states)
            actions = tree_map(lambda x: x.flatten(0, 1), actions)
            rewards_tensor = rewards_tensor.flatten()
            terminals_tensor = terminals_tensor.flatten()
        else:
            new_actions = self.train_actor(states)
            with torch.no_grad():
                next_actions = self.target_actor(next_states)

        with torch.no_grad():
            # Compute target values using the target network
            q_next = self.target_critic(next_states, action=next_actions).view(-1)
            q_next[terminals_tensor] = 0.0
            target = rewards_tensor + self.gamma * q_next

        # Q(s, a) predicted by online network
        q = self.train_critic(states, action=actions).view(-1)

        # Update critic network
        critic_loss = F.mse_loss(q, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward(gradient=loss_scale)
        self.critic_optimizer.step()

        # Freeze critic during actor update
        for p in self.critic.parameters():
            p.requires_grad_(False)

        # Update actor network
        actor_loss = -torch.mean(self.critic(states, action=new_actions))
        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()

        # Unfreeze critic after actor update
        for p in self.critic.parameters():
            p.requires_grad_(True)

        # Soft update target network
        self._update_network_parameters(self.actor, self.target_actor)
        self._update_network_parameters(self.critic, self.target_critic)

        # Update model version
        self.version += 1

        return {
            "log": {
                "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(),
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
            "critic": self._state_dict(self.critic),
            "target_critic": self._state_dict(self.target_critic),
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

        # Load both online and target network
        self.actor.load_state_dict(ckpt["actor"])
        self.target_actor.load_state_dict(ckpt["target_actor"])

        self.critic.load_state_dict(ckpt["critic"])
        self.target_critic.load_state_dict(ckpt["target_critic"])

        # Load actor and critic optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])

        # Load model version
        self.version = ckpt["version"]

        return {"version": self.get_version(), "weights": self.get_weights()}
