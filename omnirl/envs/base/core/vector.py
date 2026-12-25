import multiprocessing as mp
import pickle
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import suppress
from typing import Any

import numpy as np


class BaseVectorEnv(ABC):
    """Interact with a batch of environments in a fixed order."""

    @abstractmethod
    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
        indices: Iterable[int] | None = None,
    ) -> tuple:
        """Reset all environments or a subset in the requested order."""
        raise NotImplementedError

    @abstractmethod
    def step(self, actions: dict) -> tuple:
        """Step all environments with batched action fields without auto-reset."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close all environments and release their resources."""
        raise NotImplementedError

    @staticmethod
    def _batch_observations(observations):
        """Stack each observation field along the environment axis."""
        batch = {}
        for name in observations[0]:
            batch[name] = np.asarray([obs[name] for obs in observations])
        return batch

    @staticmethod
    def _batch_infos(infos):
        """Group info values by key and environment index."""
        if not any(infos):
            return {}

        batch = {}
        for i, info in enumerate(infos):
            for key, value in info.items():
                if key not in batch:
                    batch[key] = [None] * len(infos)
                batch[key][i] = value
        return batch


class SyncVectorEnv(BaseVectorEnv):
    """
    Run environments sequentially in the current process.

    Args:
        env_builder: Callable that builds a new environment instance.
        num_envs: Number of environments sharing each policy inference batch.
    """

    def __init__(self, env_builder: Callable[[], Any], num_envs: int = 1):
        self.envs = [env_builder() for _ in range(num_envs)]

    def reset(self, seed=None, options=None, indices=None):
        """Reset environments using their original indices for seeding."""
        if indices is None:
            indices = range(len(self.envs))

        observations = []
        infos = []
        kwargs = {} if options is None else {"options": options}
        for i in indices:
            env_seed = None if seed is None else seed + int(i)
            obs, info = self.envs[i].reset(seed=env_seed, **kwargs)
            observations.append(obs)
            infos.append(info)

        return self._batch_observations(observations), self._batch_infos(infos)

    def step(self, actions):
        """Return the observations and outcomes of the current step."""
        if len(actions) == 1:
            (name,) = actions
            values = actions[name]
            results = [env.step({name: values[i]}) for i, env in enumerate(self.envs)]
        else:
            results = []
            for i, env in enumerate(self.envs):
                action = {name: values[i] for name, values in actions.items()}
                results.append(env.step(action))

        observations, rewards, terminated, truncated, infos = zip(*results, strick=True)
        return (
            self._batch_observations(observations),
            np.asarray(rewards),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            self._batch_infos(infos),
        )

    def close(self):
        """Close all environments."""
        for env in self.envs:
            env.close()


class AsyncVectorEnv(BaseVectorEnv):
    """
    Run each environment in a separate process.

    Args:
        env_builder: Callable that builds a new environment instance.
        num_envs: Number of environments sharing each policy inference batch.
    """

    def __init__(self, env_builder: Callable[[], Any], num_envs: int = 1):
        from ray import cloudpickle

        context = mp.get_context("spawn")
        builder = cloudpickle.dumps(env_builder)
        self.conns = []
        self.processes = []
        for _ in range(num_envs):
            parent, child = context.Pipe()
            self.conns.append(parent)
            with child:
                target = self._worker
                args = (child, builder)
                process = context.Process(target=target, args=args, daemon=True)
                process.start()
            self.processes.append(process)

        for i in range(num_envs):
            self._receive(i)

    @staticmethod
    def _worker(conn, builder):
        """Run one environment and handle commands from the parent process."""
        env = None
        with conn:
            try:
                env_builder = pickle.loads(builder)
                env = env_builder()
                conn.send((True, None))
                while True:
                    command, data = conn.recv()
                    if command == "close":
                        break
                    if command == "step":
                        result = env.step(data)
                    elif command == "reset":
                        result = env.reset(**data)
                    conn.send((True, result))
            except Exception:
                with suppress(OSError):
                    conn.send((False, traceback.format_exc()))
            finally:
                if env is not None:
                    env.close()

    def _receive(self, index):
        """Receive a worker result or report the failing environment."""
        success, result = self.conns[index].recv()
        if not success:
            raise RuntimeError(f"Environment {index} failed:\n{result}")
        return result

    def _request(self, command, indices, payloads):
        """Send all commands before collecting results in the requested order."""
        try:
            for i, data in zip(indices, payloads, strict=True):
                self.conns[i].send((command, data))
            return [self._receive(i) for i in indices]
        except BaseException:
            self.close()
            raise

    def reset(self, seed=None, options=None, indices=None):
        """Reset environments using their original indices for seeding."""
        indices = range(len(self.conns)) if indices is None else list(indices)
        kwargs = {} if options is None else {"options": options}
        payloads = []
        for i in indices:
            env_seed = None if seed is None else seed + int(i)
            payloads.append({"seed": env_seed, **kwargs})

        observations = []
        infos = []
        for obs, info in self._request("reset", indices, payloads):
            observations.append(obs)
            infos.append(info)

        return self._batch_observations(observations), self._batch_infos(infos)

    def step(self, actions):
        """Step all environments in parallel and return results in index order."""
        indices = range(len(self.conns))
        payloads = []
        for i in indices:
            action = {name: values[i] for name, values in actions.items()}
            payloads.append(action)

        results = self._request("step", indices, payloads)
        observations, rewards, terminated, truncated, infos = zip(*results, strick=True)
        return (
            self._batch_observations(observations),
            np.asarray(rewards),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            self._batch_infos(infos),
        )

    def close(self):
        """Close all environments and wait for their processes to exit."""
        for conn in self.conns:
            with suppress(OSError):
                conn.send(("close", None))
            conn.close()
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
        self.conns.clear()
        self.processes.clear()
