from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from omnirl.envs.base import BaseEvaluationLoop
from omnirl.utils import tree_map


class EvaluationLoop(BaseEvaluationLoop):
    """
    Evaluate the training and test levels assigned to this worker.

    Args:
        env_builder: Callable that builds a new environment instance.
        seed: Base seed for environment resets. Required for multiple evaluators.
        num_envs: Number of environments sharing each policy inference batch.
        start_levels: First level of the training range and each test range.
        num_levels: Number of levels to evaluate in each range.
        num_evaluators: Number of evaluators sharing the levels, as set in runtime.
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
        start_levels: Sequence[int] = (0, 1000),
        num_levels: int = 100,
        num_evaluators: int = 1,
    ):
        self.envs = [env_builder() for _ in range(num_envs)]
        self.seeds = [None if seed is None else seed + i for i in range(num_envs)]
        self.batches = []

        if self.envs[0].distribution_mode == "exploration":
            levels = [("train", None)]
        else:
            levels = []
            for i, start in enumerate(start_levels):
                split = "train" if i == 0 else "test"
                for level in range(start, start + num_levels):
                    levels.append((split, level))

        if num_evaluators > 1:
            worker_index = seed // num_envs
            rank = worker_index % num_evaluators
            levels = levels[rank::num_evaluators]

        for i in range(0, len(levels), num_envs):
            self.batches.append(levels[i : i + num_envs])

    def run(self, policy, num_episodes_per_env):
        """Play each assigned level the requested number of times."""
        returns = {"train": [], "test": []}
        for levels in self.batches:
            num_envs = len(levels)
            for episode in range(num_episodes_per_env):
                active = list(range(num_envs))
                observations = [None] * num_envs
                current_returns = [0.0] * num_envs
                states = None
                for i, (_, level) in enumerate(levels):
                    seed = self.seeds[i] if episode == 0 else None
                    options = {"start_level": level, "num_levels": 1}
                    observation, _ = self.envs[i].reset(seed=seed, options=options)
                    observations[i] = observation
                    if level is None:
                        self.seeds[i] = None

                while active:
                    active_obs = [observations[i] for i in active]
                    batch = {}
                    for name in active_obs[0]:
                        batch[name] = np.asarray([obs[name] for obs in active_obs])

                    if states is None:
                        decision = policy.choose_action(batch)
                    else:
                        decision = policy.choose_action(batch, hidden_states=states)

                    actions = decision["env_action"]
                    states = decision.get("hidden_states")

                    rows = []
                    for row, i in enumerate(active):
                        env = self.envs[i]
                        action = {name: values[row] for name, values in actions.items()}
                        observation, reward, terminated, truncated, _ = env.step(action)
                        current_returns[i] += float(reward)
                        if terminated or truncated:
                            continue
                        observations[i] = observation
                        rows.append(row)

                    if len(rows) < len(active):
                        if states is not None and rows:
                            states = tree_map(lambda state: state[:, rows], states)
                        active = [active[row] for row in rows]

                for i, (split, _) in enumerate(levels):
                    returns[split].append(current_returns[i])

        num_episodes = len(returns["train"]) + len(returns["test"])
        return {"num_episodes": num_episodes, "returns": returns}

    @staticmethod
    def aggregate(eval_infos):
        """Combine all workers' episode returns before computing split statistics."""
        num_episodes = sum(info["num_episodes"] for info in eval_infos)
        result = {"num_episodes": num_episodes}
        for split in ("train", "test"):
            episode_returns = []
            for info in eval_infos:
                episode_returns.extend(info["returns"][split])

            if episode_returns:
                returns = np.asarray(episode_returns, dtype=np.float64)
                result[f"{split}_return_mean"] = float(returns.mean())
                result[f"{split}_return_std"] = float(returns.std())
                result[f"{split}_return_max"] = float(returns.max())
                result[f"{split}_return_min"] = float(returns.min())
        return result
