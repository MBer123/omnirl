from collections.abc import Callable
from functools import cached_property
from itertools import islice
from time import sleep
from typing import Any

import numpy as np
import ray
from ray._private.state import state
from ray._raylet import GlobalStateAccessor
from ray.core.generated.gcs_pb2 import ActorTableData
from ray.util import get_current_placement_group

from omnirl.envs.base import BaseEvaluationLoop


class EvaluationLoop(BaseEvaluationLoop):
    """
    Evaluate the training and test levels assigned to this worker.

    Args:
        env_builder: Callable that builds a new environment instance.
        seed: Base seed for environment resets. Each environment adds its index.
        num_envs: Number of environments sharing each policy inference batch.
    """

    default_metrics = {
        f"{split}_return_{stat}": 0
        for split in ("train", "test")
        for stat in ("mean", "std", "max", "min")
    }

    def __init__(
        self,
        env_builder: Callable[[], Any],
        seed: int | None = None,
        num_envs: int = 1,
    ):
        self.envs = [env_builder() for _ in range(num_envs)]
        self.seeds = [None if seed is None else seed + i for i in range(num_envs)]

    def run(self, policy, num_episodes_per_env):
        """Play each assigned level the requested number of times."""
        returns = {"train": [], "test": []}
        for levels in self._assigned_batches():
            for episode_index in range(num_episodes_per_env):
                observations = self._reset_levels(levels, episode_index)
                scores = self._play_episode(policy, observations)
                for (split, _), score in zip(levels, scores):
                    returns[split].append(score)

        num_episodes = len(returns["train"]) + len(returns["test"])
        return {"num_episodes": num_episodes, "returns": returns}

    def _assigned_batches(self):
        """Batch this evaluator's fixed share of the levels for policy inference."""
        if not self.envs:
            return
        env = self.envs[0]
        batch_size = len(self.envs)
        levels = self._assigned_levels(env)
        while batch := list(islice(levels, batch_size)):
            yield batch

    def _assigned_levels(self, env):
        """Visit every assigned training and test level in the same order each round."""
        first, stride = self._shard
        if env.distribution_mode == "exploration":
            if first == 0:
                yield "train", None
            return

        levels_per_range = env.eval_num_levels
        total_levels = len(env.eval_start_levels) * levels_per_range
        for index in range(first, total_levels, stride):
            group, offset = divmod(index, levels_per_range)
            split = "train" if group == 0 else "test"
            yield split, env.eval_start_levels[group] + offset

    @cached_property
    def _shard(self):
        """Find this evaluator's position among its Runner's evaluators once."""
        group = get_current_placement_group() if ray.is_initialized() else None
        if group is None:
            return 0, 1
        context = ray.get_runtime_context()
        actor_id = context.get_actor_id()
        if actor_id is None:
            return 0, 1

        group_id = group.id.binary()
        group_cpus = sum(bundle.get("CPU", 0) for bundle in group.bundle_specs)
        cpu_key = f"CPU_group_{group.id.hex()}"
        job_id = ray.JobID.from_hex(context.get_job_id())
        accessor = GlobalStateAccessor(state.gcs_options)
        accessor.connect()

        while True:
            rows = accessor.get_actor_table(job_id, None)
            actors = map(ActorTableData.FromString, rows)
            members = {
                actor.actor_id.hex(): actor
                for actor in actors
                if actor.placement_group_id == group_id and actor.state != actor.DEAD
            }
            resources = (actor.required_resources for actor in members.values())
            registered_cpus = sum(request.get(cpu_key, 0) for request in resources)
            if actor_id in members and registered_cpus == group_cpus:
                break
            sleep(0.1)

        name = members[actor_id].class_name
        peers = sorted(key for key, peer in members.items() if peer.class_name == name)
        return peers.index(actor_id), len(peers)

    def _reset_levels(self, levels, episode_index):
        """Reset one environment per level and collect the starting observations."""
        observations = []
        for index, (_, level) in enumerate(levels):
            seed = self.seeds[index] if episode_index == 0 else None
            options = {"start_level": level}
            observation, _ = self.envs[index].reset(seed=seed, options=options)
            observations.append(observation)
            if level is None:
                self.seeds[index] = None
        return observations

    def _play_episode(self, policy, observations):
        """Play one episode per active environment and return scores in slot order."""
        scores = [0.0] * len(observations)
        active_envs = list(range(len(observations)))

        while active_envs:
            batch = np.stack([observations[index] for index in active_envs])
            actions = policy.choose_action(batch)["env_action"]
            still_playing = []
            for index, action in zip(active_envs, actions):
                env = self.envs[index]
                observation, reward, terminated, truncated, _ = env.step(action)
                scores[index] += float(reward)
                if not (terminated or truncated):
                    observations[index] = observation
                    still_playing.append(index)
            active_envs = still_playing
        return scores

    @staticmethod
    def aggregate(eval_infos):
        """Combine all workers' episode returns before computing split statistics."""
        result = {"num_episodes": sum(info["num_episodes"] for info in eval_infos)}
        for split in ("train", "test"):
            scores = []
            for info in eval_infos:
                scores.extend(info["returns"][split])
            if scores:
                returns = np.asarray(scores, dtype=np.float64)
                result[f"{split}_return_mean"] = float(returns.mean())
                result[f"{split}_return_std"] = float(returns.std())
                result[f"{split}_return_max"] = float(returns.max())
                result[f"{split}_return_min"] = float(returns.min())
        return result
