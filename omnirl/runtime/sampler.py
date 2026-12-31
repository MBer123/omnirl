import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import ray
import torch

from omnirl.utils import set_global_seed


@ray.remote
class Sampler:
    """
    Generic distributed sampling worker.

    Args:
        policy_builder: Callable that builds a policy on the given device.
        collection_builder: Callable that builds the collection loop in this worker.
        num_envs: Number of environments sharing each policy inference batch.
        collection_fragment_length: Number of steps collected per environment.
        device: Torch device to run the networks on.
        seed: Random seed used to ensure consistent results across runs.
    """

    def __init__(
        self,
        policy_builder: Callable[..., Any],
        collection_builder: Callable[[], Any],
        num_envs: int = 1,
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

        # Initialize policy and collection loop
        self.policy = policy_builder(device=device)
        self.collection = collection_builder()
        self.num_envs = num_envs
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

    def _request_collection(self, memory):
        """Request one fragment for all environments in this sampler."""
        return ray.get(memory.request_collection.remote(self.version, self.num_envs))

    def _prepare_collection(self, memory, weight_store):
        """Load the required weights and reserve one fragment."""
        observed = self.version
        required_version = 0 if self.version < 0 else None
        while True:
            if required_version is not None:
                weights, version = self._fetch_weights(weight_store, self.version)
                if weights is None or version < required_version:
                    return False
                self.policy.set_weights(weights, version)
                self.version = version
                observed = version

            decision = self._request_collection(memory)
            if decision["granted"]:
                return True

            required_version = decision["required_version"]
            if required_version is None:
                observed = ray.get(weight_store.wait_for_update.remote(observed))

    def rollout(self, memory, weight_store):
        """Continuously collect environment data and send it to the buffer."""
        pending_add = None
        capabilities = ray.get(memory.capabilities.remote())
        needs_backpressure = capabilities["needs_backpressure"]
        needs_fresh_weights = capabilities["needs_fresh_weights"]

        with ThreadPoolExecutor(max_workers=1) as executor:
            while True:
                if needs_fresh_weights:
                    can_collect = self._prepare_collection(memory, weight_store)
                else:
                    self.pending_weights = self._sync_weights(weight_store, executor)
                    can_collect = not needs_backpressure
                    if not can_collect:
                        can_collect = self._request_collection(memory)["granted"]

                if not can_collect:
                    time.sleep(0.001)
                    continue

                rollout = self.collection.run(self.policy, self.fragment_length)
                rollout["version"] = self.version

                if pending_add is not None:
                    ray.get(pending_add)
                pending_add = memory.add.remote(rollout)

                if needs_fresh_weights:
                    ray.get(pending_add)
                    pending_add = None
