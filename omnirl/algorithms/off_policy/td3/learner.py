import copy
import os

import ray
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

from omnirl.algorithms.base import BaseLearner
from omnirl.networks import DeterministicActorNetwork, QCriticNetwork
from omnirl.utils import tree_map


@ray.remote
class Learner(BaseLearner):
    """
    TD3 learner agent.

    Args:
        state_dim: Dimension of the environment state space.
        action_dim: Dimension of the environment action space.
        is_continuous: Whether the action space is continuous.
        network_kwargs: Keyword arguments used to build the networks.
        ckpt_dir: Directory path to save model checkpoints.
        gamma: Discount factor.
        tau: Soft update coefficient for target networks.
        policy_noise: Standard deviation of Gaussian noise added to target actions.
        noise_clip: Maximum absolute value used to clip target policy noise.
        delay_time: Update interval for the actor and target networks.
        actor_lr: Learning rate for the actor optimizer.
        critic_lr: Learning rate for both critic optimizers.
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
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        delay_time: int = 2,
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
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.delay_time = delay_time

        # Initialize online network and target network
        network_kwargs = dict(network_kwargs or {})
        actor_kwargs = dict(network_kwargs.get("actor", network_kwargs))
        critic_kwargs = dict(network_kwargs.get("critic", network_kwargs))
        actor_layer_type = actor_kwargs.pop("layer_type")
        critic_layer_type = critic_kwargs.pop("layer_type")

        actor = DeterministicActorNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=actor_layer_type,
            network_kwargs=actor_kwargs,
        )
        critic_1 = QCriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )
        critic_2 = QCriticNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            layer_type=critic_layer_type,
            network_kwargs=critic_kwargs,
        )

        self.actor = actor.to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device)

        self.critic_1 = critic_1.to(self.device)
        self.critic_2 = critic_2.to(self.device)
        self.target_critic_1 = copy.deepcopy(self.critic_1).to(self.device)
        self.target_critic_2 = copy.deepcopy(self.critic_2).to(self.device)

        self.actor.train()
        self.critic_1.train()
        self.critic_2.train()

        self.target_actor.eval()
        self.target_critic_1.eval()
        self.target_critic_2.eval()

        if self.is_distributed:
            ddp_kwargs = {"device_ids": [0]} if self.device.type == "cuda" else {}
            self.train_actor = DDP(self.actor, **ddp_kwargs)
            self.train_critic_1 = DDP(self.critic_1, **ddp_kwargs)
            self.train_critic_2 = DDP(self.critic_2, **ddp_kwargs)
            self.target_actor.load_state_dict(self.actor.state_dict())
            self.target_critic_1.load_state_dict(self.critic_1.state_dict())
            self.target_critic_2.load_state_dict(self.critic_2.state_dict())
        else:
            self.train_actor = self.actor
            self.train_critic_1 = self.critic_1
            self.train_critic_2 = self.critic_2

        # Initialize optimizer
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=critic_lr)

    def _update_network_parameters(self, source_net, target_net):
        """Soft-update target network parameters from online network parameters."""
        with torch.no_grad():
            zip_params = zip(source_net.parameters(), target_net.parameters())
            for source_params, target_params in zip_params:
                params = self.tau * source_params + (1 - self.tau) * target_params
                target_params.data.copy_(params)

    def get_weights(self):
        """Export actor network weights."""
        return self._state_dict(self.actor)

    def _sequence_actions(self, states, next_states, dones, initial_states, train=True):
        """Return target successor actions and, when due, online actions."""

        def to_network_layout(state):
            tensor = torch.tensor(state, device=self.device)
            return tensor.transpose(0, 1).contiguous()

        hidden = tree_map(to_network_layout, initial_states)
        target = hidden
        actions = []
        next_actions = []
        for t, observations in enumerate(states.unbind(1)):
            if train:
                action, hidden = self.train_actor(observations, hidden)
                actions.append(action)
            with torch.no_grad():
                _, target = self.target_actor(observations, target)
                next_action, _ = self.target_actor(next_states[:, t], target)
                next_actions.append(next_action)

            if t + 1 < states.size(1):
                rows = dones[:, t].nonzero().flatten()
                if rows.numel():
                    if train:
                        hidden = self.actor.reset_hidden_states(hidden, rows)
                    target = self.target_actor.reset_hidden_states(target, rows)

        actions = torch.stack(actions, dim=1).flatten(0, 1) if train else None
        next_actions = torch.stack(next_actions, dim=1).flatten(0, 1)
        return actions, next_actions

    def learn(self, batch):
        """Sample a batch from replay buffer and update the online network."""
        states_tensor = torch.tensor(batch["states"], device=self.device)
        actions_tensor = torch.tensor(batch["actions"], device=self.device)
        rewards_tensor = torch.tensor(batch["rewards"], device=self.device)
        next_states_tensor = torch.tensor(batch["next_states"], device=self.device)
        terminals_tensor = torch.tensor(batch["terminals"], device=self.device)

        states_tensor = states_tensor.float()
        next_states_tensor = next_states_tensor.float()

        batch_size = rewards_tensor.numel()
        loss_scale = self._loss_scales(batch_size)[0]
        update_actor = (self.version + 1) % self.delay_time == 0

        if self.actor.recurrent:
            dones = torch.tensor(batch["dones"], device=self.device)
            new_actions, next_actions = self._sequence_actions(
                states=states_tensor,
                next_states=next_states_tensor,
                dones=dones,
                initial_states=batch["initial_hidden_states"],
                train=update_actor,
            )
            states_tensor = states_tensor.flatten(0, 1)
            next_states_tensor = next_states_tensor.flatten(0, 1)
            actions_tensor = actions_tensor.flatten(0, 1)
            rewards_tensor = rewards_tensor.flatten()
            terminals_tensor = terminals_tensor.flatten()
        else:
            new_actions = self.train_actor(states_tensor) if update_actor else None
            with torch.no_grad():
                next_actions = self.target_actor(next_states_tensor)

        with torch.no_grad():
            # Compute target values using the target network
            action_noise = torch.randn_like(next_actions) * self.policy_noise
            action_noise = torch.clamp(action_noise, -self.noise_clip, self.noise_clip)
            next_actions = torch.clamp(next_actions + action_noise, -1, 1)

            next_q1 = self.target_critic_1(next_states_tensor, next_actions).view(-1)
            next_q2 = self.target_critic_2(next_states_tensor, next_actions).view(-1)
            next_q1[terminals_tensor] = 0.0
            next_q2[terminals_tensor] = 0.0
            target = rewards_tensor + self.gamma * torch.min(next_q1, next_q2)

        # Q(s, a) predicted by online network
        q1 = self.train_critic_1(states_tensor, actions_tensor).view(-1)
        q2 = self.train_critic_2(states_tensor, actions_tensor).view(-1)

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
        actor_loss = -torch.mean(self.critic_1(states_tensor, new_actions))
        self.actor_optimizer.zero_grad()
        actor_loss.backward(gradient=loss_scale)
        self.actor_optimizer.step()

        # Unfreeze critic_1 after actor update
        for p in self.critic_1.parameters():
            p.requires_grad_(True)

        # Soft update target network
        self._update_network_parameters(self.actor, self.target_actor)
        self._update_network_parameters(self.critic_1, self.target_critic_1)
        self._update_network_parameters(self.critic_2, self.target_critic_2)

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

        self.critic_1.load_state_dict(ckpt["critic_1"])
        self.critic_2.load_state_dict(ckpt["critic_2"])
        self.target_critic_1.load_state_dict(ckpt["target_critic_1"])
        self.target_critic_2.load_state_dict(ckpt["target_critic_2"])

        # Load actor and critic optimizer state
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.critic_1_optimizer.load_state_dict(ckpt["critic_1_optimizer"])
        self.critic_2_optimizer.load_state_dict(ckpt["critic_2_optimizer"])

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
