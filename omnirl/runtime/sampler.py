import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import ray
import torch

from omnirl.utils.seed import set_global_seed


@ray.remote
class Sampler:
    """
    Generic distributed sampling worker.

    Args:
        policy_cls: Algorithm-specific policy class.
        collection_cls: Environment-specific collection loop class.
        env_builder: Callable that builds an environment instance.
        action_spec: Environment arguments for policy initialization.
        network_kwargs: Keyword arguments used to build the policy network.
        policy_kwargs: Keyword arguments used to build the policy.
        num_envs_per_sampler: Number of environments sharing one inference batch.
        collection_fragment_length: Steps collected per environment per transfer.
        device: Torch device to run the policy on.
        seed: Random seed used to ensure consistent results across runs.
    """

    def __init__(
        self,
        policy_cls: type,
        collection_cls: type,
        env_builder: Callable[[], Any],
        action_spec: dict,
        network_kwargs: dict | None = None,
        policy_kwargs: dict | None = None,
        num_envs_per_sampler: int = 1,
        collection_fragment_length: int = 1,
        device: str = "cpu",
        seed: int | None = None,
    ):
        # Limit PyTorch CPU threads
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        # Initialize random seed
        if seed is not None:
            set_global_seed(seed)

        # Initialize abstract algorithm
        self.policy = policy_cls(
            network_kwargs=network_kwargs,
            device=device,
            **action_spec,
            **policy_kwargs,
        )

        # Initialize environment components
        self.collection = collection_cls(
            env_builder=env_builder,
            seed=seed,
            num_envs=num_envs_per_sampler,
        )
        self.fragment_length = collection_fragment_length
        self.pending_weights = None
        self.version = -1

    @staticmethod
    def _fetch_weights(weight_store, version):
        """Fetch a newer CPU snapshot for the requested policy version."""
        result = ray.get(weight_store.get.remote(version))
        weights_ref = result["weights_ref"]
        weights = None if weights_ref is None else ray.get(weights_ref)
        return weights, result["version"]

    def _sync_weights(self, weight_store, executor):
        """Load ready weights between fragments and prefetch the next snapshot."""
        if self.pending_weights is None:
            weights, version = self._fetch_weights(weight_store, self.version)
        elif self.pending_weights.done():
            weights, version = self.pending_weights.result()
        else:
            return self.pending_weights

        if weights is not None:
            self.policy.set_weights(weights, version)
            self.version = version
        return executor.submit(self._fetch_weights, weight_store, self.version)

    def _prepare_collection(self, memory, weight_store):
        """Check admission first and fetch weights only when the buffer requires it."""
        if self.version >= 0 and ray.get(memory.can_sample.remote(self.version)):
            return True

        while True:
            stats = ray.get(memory.stats.remote())
            required_version = stats["collection_version"]
            if required_version is not None:
                break
            time.sleep(0.001)

        if self.version >= 0 and self.version >= required_version:
            return False

        weights, version = self._fetch_weights(weight_store, self.version)
        if weights is None or version < required_version:
            return False

        self.policy.set_weights(weights, version)
        self.version = version
        return ray.get(memory.can_sample.remote(self.version))

    def rollout(self, memory, weight_store):
        """Continuously collect environment data and send it to the buffer."""
        pending_add = None
        needs_backpressure = ray.get(memory.needs_backpressure.remote())
        needs_fresh_weights = ray.get(memory.needs_fresh_weights.remote())

        with ThreadPoolExecutor(max_workers=1) as executor:
            while True:
                if needs_fresh_weights:
                    can_collect = self._prepare_collection(memory, weight_store)
                else:
                    self.pending_weights = self._sync_weights(weight_store, executor)
                    can_collect = not needs_backpressure
                    if not can_collect:
                        can_collect = ray.get(memory.can_sample.remote(self.version))

                if not can_collect:
                    time.sleep(0.001)
                    continue

                rollout = self.collection.run(self.policy, self.fragment_length)
                rollout["version"] = self.version
                if pending_add is not None:
                    ray.get(pending_add)
                pending_add = memory.add.remote(rollout)
