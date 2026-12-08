import os
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.distributed as torch_dist

from omnirl.utils.seed import set_global_seed
from omnirl.utils.tree import tree_map


class BaseLearner(ABC):
    """
    Shared learner interface used by the training runner.

    Args:
        seed: Random seed used to ensure consistent results across runs.
        ckpt_dir: Directory path to save model checkpoints.
        device: Torch device to run the networks on.
        rank: Distributed learner rank.
        world_size: Total number of distributed learners.
        master_addr: Master address used to initialize distributed training.
        master_port: Master port used to initialize distributed training.
    """

    def __init__(
        self,
        seed: int | None = None,
        ckpt_dir: str = "checkpoints",
        device: str = "cpu",
        rank: int = 0,
        world_size: int = 1,
        master_addr: str = "127.0.0.1",
        master_port: int = 29500,
    ):
        # Limit PyTorch CPU threads
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        # Initialize random seed
        if seed is not None:
            set_global_seed(seed)

        # Create checkpoint directory
        self.ckpt_dir = ckpt_dir
        os.makedirs(self.ckpt_dir, exist_ok=True)

        # Initialize device
        self.device = torch.device("cuda:0" if device == "gpu" else "cpu")

        # Initialize distributed training
        self.rank = rank
        self.is_distributed = world_size > 1

        if self.is_distributed and not torch_dist.is_initialized():
            backend = "nccl" if self.device.type == "cuda" else "gloo"
            torch_dist.init_process_group(
                backend=backend,
                init_method=f"tcp://{master_addr}:{master_port}",
                rank=self.rank,
                world_size=world_size,
            )

        # Initialize model version
        self.version = 0

    @staticmethod
    def _state_dict(model):
        """Return the model state as detached CPU tensors."""
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    def _loss_scales(self, batch_size, num_minibatches=1):
        """Weight each local mean by world_size * local_count / global_count."""
        sizes = [batch_size]
        if self.is_distributed:
            local = torch.tensor([batch_size], device=self.device)
            world_size = torch_dist.get_world_size()
            counts = [torch.empty_like(local) for _ in range(world_size)]
            torch_dist.all_gather(counts, local)
            sizes = torch.cat(counts).tolist()

        num_minibatches = min(num_minibatches, min(sizes))
        if min(sizes) == max(sizes):
            return [None] * num_minibatches

        splits = [divmod(size, num_minibatches) for size in sizes]
        local_base, local_extra = divmod(batch_size, num_minibatches)
        scales = []
        for i in range(num_minibatches):
            local_count = local_base + (i < local_extra)
            total_count = sum(base + (i < extra) for base, extra in splits)
            scales.append(len(sizes) * local_count / total_count)
        return torch.tensor(scales, device=self.device).unbind()

    @abstractmethod
    def get_weights(self) -> dict:
        """Export policy weights as detached CPU tensors."""
        raise NotImplementedError

    def get_version(self):
        """Return the current model version."""
        return self.version

    @abstractmethod
    def learn(self, batch: dict) -> dict:
        """Update from a batch and return log, memory, version and trained_samples."""
        raise NotImplementedError

    def learn_from_batches(self, *batches: dict) -> dict:
        """Train once and return one feedback dict per source buffer, in batch order."""
        if len(batches) == 1:
            info = self.learn(batches[0])
            return {**info, "memory": [info["memory"]]}

        merged = {}
        for name in batches[0].keys():
            parts = [batch[name] for batch in batches]
            merged[name] = tree_map(lambda *arrays: np.concatenate(arrays), *parts)

        info = self.learn(merged)
        buffer_infos = []
        start = 0
        for batch in batches:
            end = start + len(batch["rewards"])
            buffer_info = info["memory"].copy()
            for key, value in buffer_info.items():
                if np.ndim(value):
                    buffer_info[key] = value[start:end]
            buffer_infos.append(buffer_info)
            start = end
        return {**info, "memory": buffer_infos}

    @abstractmethod
    def save_checkpoint(self) -> None:
        """Save training state and policy weights using the learner configuration."""
        raise NotImplementedError

    @abstractmethod
    def load_checkpoint(self) -> dict:
        """Restore training state and return the restored version and weights."""
        raise NotImplementedError

    @abstractmethod
    def load_model(self, model_path: str) -> None:
        """Load policy weights and version from a configured checkpoint filename."""
        raise NotImplementedError
