import asyncio
from contextlib import suppress

import ray


@ray.remote
class WeightStore:
    """
    A lightweight Ray actor for storing and serving model weight references.

    Args:
        weights_refs: Single-item list preserving the initial weight reference.
        version: Initial model version.
    """

    def __init__(self, weights_refs: list[ray.ObjectRef], version: int):
        self.version = version
        self.weights_ref = weights_refs[0]
        self.updated = asyncio.Event()

    def set(self, weights_refs, version, restore=False):
        """Reject out-of-order publications unless restoring a checkpoint."""
        if not restore and version < self.version:
            return
        self.version = version
        self.weights_ref = weights_refs[0]
        self.updated.set()
        self.updated = asyncio.Event()

    async def wait_for_update(self, version):
        """Return the latest version after the next publication or timeout."""
        if self.version <= version:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.updated.wait(), timeout=0.05)
        return self.version

    def get(self, old_version):
        """Return the shared weight reference if a newer version exists."""
        weights = self.weights_ref if self.version > old_version else None
        return {"version": self.version, "weights_ref": weights}
