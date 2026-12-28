import unittest
from functools import partial
from unittest.mock import Mock, patch

import gym
import numpy as np
import torch

from omnirl.envs.procgen import CollectionLoop, EnvAdapter, EvaluationLoop


class ProcgenLevel:
    """
    A short legacy Gym episode whose return identifies the level.

    Args:
        id: Registered environment ID.
        start_level: Level used to generate observations and the episode return.
        **kwargs: Additional options passed to gym.make.
    """

    def __init__(self, id, start_level=0, **kwargs):
        self.level = start_level
        self.observation_space = gym.spaces.Box(0, 255, (2, 3, 3), np.uint8)
        self.action_space = gym.spaces.Discrete(15)
        self.actions = []
        self.close = Mock()
        self.render = Mock()

    def reset(self):
        self.steps = 0
        return np.full(self.observation_space.shape, self.level, dtype=np.uint8)

    def step(self, action):
        self.actions.append(action)
        self.steps += 1
        done = self.steps == 1 + self.level % 2
        value = self.level + self.steps
        observation = np.full(self.observation_space.shape, value, dtype=np.uint8)
        return observation, float(self.level) if done else 0.0, done, {}


class ProcgenEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "id": "procgen:procgen-coinrun-v0",
            "distribution_mode": "easy",
            "num_stack": 2,
        }
        self.evaluation_kwargs = {"start_levels": [11, 20], "num_levels": 3}
        factory = patch.object(gym, "make", side_effect=ProcgenLevel)
        self.make = factory.start()
        self.addCleanup(factory.stop)

    def test_render_uses_configured_mode_after_lazy_initialization(self):
        env = EnvAdapter(**self.config, render_mode="rgb_array")
        self.addCleanup(env.close)
        self.assertEqual(env.render_mode, "rgb_array")
        self.make.assert_not_called()

        env.reset()
        self.assertIs(env.render(), env.env.render.return_value)
        env.env.render.assert_called_once_with(mode="rgb_array")

    def test_spec_matches_batched_stacked_collection(self):
        self.config["render_mode"] = "human"
        builder = partial(EnvAdapter, **self.config)
        spec = EnvAdapter.get_spec(builder)
        obs_spec = {"state": {"shape": (2, 3, 6), "dtype": np.uint8}}
        action_spec = {
            "action": {"type": "discrete", "shape": (), "dtype": np.int64, "n": 15}
        }
        self.assertEqual(spec, {"obs_spec": obs_spec, "action_spec": action_spec})
        self.assertEqual(self.make.call_args.kwargs["render_mode"], "human")
        self.assertNotIn("start_level", self.make.call_args.kwargs)
        self.assertNotIn("num_levels", self.make.call_args.kwargs)
        self.make.reset_mock()

        collection_kwargs = {"start_level": 3, "num_levels": 3}
        collection = CollectionLoop(builder, seed=7, num_envs=2, **collection_kwargs)
        self.addCleanup(collection.vector_env.close)
        policy = Mock()
        actions = np.array([0, 1])
        policy.sample_action.return_value = {
            "action": {"action": actions},
            "env_action": {"action": actions + 5},
            "extra_data": {"log_probs": np.array([-0.5, -0.2])},
        }
        rollout = collection.run(policy, num_steps=3)
        self.assertEqual(self.make.call_count, 2)
        seeds = set()
        for call in self.make.call_args_list:
            self.assertEqual(call.args[0], self.config["id"])
            self.assertEqual(call.kwargs["start_level"], 3)
            self.assertEqual(call.kwargs["num_levels"], 3)
            self.assertEqual(call.kwargs["distribution_mode"], "easy")
            self.assertEqual(call.kwargs["render_mode"], "human")
            if call.kwargs.get("rand_seed") is not None:
                seeds.add(call.kwargs["rand_seed"])
        self.assertEqual(seeds, {7, 8})
        self.assertEqual(self.config["render_mode"], "human")

        frames = {
            "states": [[3, 3], [3, 4], [3, 3]],
            "next_states": [[3, 4], [4, 5], [3, 4]],
        }
        for name, pixels in frames.items():
            channels = np.repeat(pixels, 3, axis=-1).astype(np.uint8)
            expected = channels.reshape(1, 3, 1, 1, 6)
            expected = np.broadcast_to(expected, (2, 3, 2, 3, 6))
            np.testing.assert_array_equal(rollout[name]["state"], expected, strict=True)
        done = [[False, True, False]] * 2
        np.testing.assert_array_equal(rollout["dones"], done)
        np.testing.assert_array_equal(rollout["terminals"], done)
        np.testing.assert_array_equal(rollout["rewards"], [[0, 3, 0]] * 2)
        np.testing.assert_array_equal(rollout["action"]["action"], [[0] * 3, [1] * 3])
        scores = rollout["extra_data"]["log_probs"]
        np.testing.assert_array_equal(scores, [[-0.5] * 3, [-0.2] * 3])
        for index, env in enumerate(collection.vector_env.envs):
            self.assertEqual(env.env.actions, [5 + index] * 3)

    def test_collection_default_and_unlimited_ranges(self):
        builder = partial(EnvAdapter, **self.config)
        for kwargs, count in (({}, 500), ({"num_levels": 0}, 0)):
            with self.subTest(num_levels=count):
                collection = CollectionLoop(builder, **kwargs)
                self.addCleanup(collection.vector_env.close)
                self.assertEqual(self.make.call_args.kwargs["start_level"], 0)
                self.assertEqual(self.make.call_args.kwargs["num_levels"], count)

    def test_procgen_done_marks_termination(self):
        env = EnvAdapter(**self.config)
        self.addCleanup(env.close)
        env.reset()
        frame = np.full((2, 3, 3), 255, dtype=np.uint8)
        info = {"prev_level_complete": 0, "prev_level_seed": 3, "level_seed": 4}
        step_result = (frame, 2.0, np.bool_(True), info)
        with patch.object(env.env, "step", return_value=step_result):
            obs, reward, terminated, truncated, step_info = env.step({"action": 0})
        self.assertIs(terminated, True)
        self.assertIs(truncated, False)
        self.assertEqual(step_info, info)
        self.assertEqual(reward, 2.0)
        state = obs["state"]
        space = gym.spaces.Box(0, 255, (2, 3, 6), np.uint8)
        self.assertTrue(space.contains(state))
        np.testing.assert_array_equal(state[..., 3:], frame, strict=True)

    def test_exploration_uses_one_fixed_level_for_collection_and_evaluation(self):
        self.config["distribution_mode"] = "exploration"
        fixed_level = 42

        def make_coinrun(id, **kwargs):
            self.assertEqual(id, self.config["id"])
            self.assertEqual(kwargs["distribution_mode"], "exploration")
            self.assertNotIn("start_level", kwargs)
            self.assertNotIn("num_levels", kwargs)
            return ProcgenLevel(id, fixed_level)

        self.make.side_effect = make_coinrun
        builder = partial(EnvAdapter, **self.config)
        spec = EnvAdapter.get_spec(builder)
        env = builder()
        self.addCleanup(env.close)
        shape = spec["obs_spec"]["state"]["shape"]
        expected = np.full(shape, fixed_level, dtype=np.uint8)
        for options in (None, {"start_level": 20}):
            observation, _ = env.reset(seed=7, options=options)
            np.testing.assert_array_equal(observation["state"], expected, strict=True)

        evaluation = EvaluationLoop(builder, seed=7)
        self.addCleanup(evaluation.envs[0].close)
        policy = Mock()
        policy.choose_action.return_value = {"env_action": {"action": np.array([0])}}
        info = evaluation.run(policy, num_episodes_per_env=2)
        self.assertEqual(info["returns"], {"train": [fixed_level] * 2, "test": []})
        result = EvaluationLoop.aggregate([info])
        self.assertEqual(result["num_episodes"], 2)
        self.assertEqual(result["train_return_mean"], fixed_level)
        self.assertNotIn("test_return_mean", result)

    def test_evaluators_keep_their_levels_and_combine_split_returns(self):
        builder = partial(EnvAdapter, **self.config)
        kwargs = {**self.evaluation_kwargs, "num_envs": 2, "num_evaluators": 2}
        first = EvaluationLoop(builder, seed=2000, **kwargs)
        second = EvaluationLoop(builder, seed=2002, **kwargs)
        policy = Mock()

        def choose_action(observations, hidden_states=None):
            self.assertIsNone(hidden_states)
            states = observations["state"]
            self.assertEqual(states.shape[1:], (2, 3, 6))
            self.assertEqual(states.dtype, np.uint8)
            return {"env_action": {"action": np.zeros(len(states), dtype=np.int64)}}

        policy.choose_action.side_effect = choose_action
        loops = (first, second)
        infos = [loop.run(policy, num_episodes_per_env=2) for loop in loops]
        next_round = [loop.run(policy, num_episodes_per_env=2) for loop in loops[::-1]]
        self.assertEqual(next_round, infos[::-1])
        first_returns = {"train": [11, 13] * 2, "test": [21] * 2}
        second_returns = {"train": [12] * 2, "test": [20, 20, 22, 22]}
        self.assertEqual(infos[0]["returns"], first_returns)
        self.assertEqual(infos[1]["returns"], second_returns)
        self.assertEqual([info["num_episodes"] for info in infos], [6, 6])
        result = EvaluationLoop.aggregate(infos)
        self.assertEqual(result["num_episodes"], 12)
        returns = {"train": [11, 12, 13] * 2, "test": [20, 21, 22] * 2}
        for split, values in returns.items():
            levels = [level for info in infos for level in info["returns"][split]]
            self.assertCountEqual(levels, values)
            self.assertAlmostEqual(result[f"{split}_return_mean"], np.mean(values))
            self.assertAlmostEqual(result[f"{split}_return_std"], np.std(values))
            self.assertEqual(result[f"{split}_return_max"], max(values))
            self.assertEqual(result[f"{split}_return_min"], min(values))
        calls = policy.choose_action.call_args_list
        batch_sizes = [len(call.args[0]["state"]) for call in calls]
        self.assertIn(1, batch_sizes)
        self.assertIn(2, batch_sizes)
        policy.sample_action.assert_not_called()

    def test_evaluation_keeps_lstm_states_for_active_levels_only(self):
        builder = partial(EnvAdapter, **self.config)
        evaluation = EvaluationLoop(builder, num_envs=3, **self.evaluation_kwargs)
        for env in evaluation.envs:
            self.addCleanup(env.close)

        def choose_action(observations, hidden_states=None):
            levels = observations["state"][:, 0, 0, 0]
            hidden = torch.tensor(levels, dtype=torch.float32).view(1, -1, 1)
            actions = {"action": np.zeros(len(levels), dtype=np.int64)}
            return {"env_action": actions, "hidden_states": (hidden, -hidden)}

        policy = Mock()
        policy.choose_action.side_effect = choose_action
        evaluation.run(policy, num_episodes_per_env=2)

        calls = policy.choose_action.call_args_list
        self.assertEqual(len(calls), 8)
        for i, levels in enumerate(([11, 13], [11, 13], [21], [21])):
            self.assertIsNone(calls[2 * i].kwargs["hidden_states"])
            expected = torch.tensor(levels, dtype=torch.float32).view(1, -1, 1)
            states = calls[2 * i + 1].kwargs["hidden_states"]
            torch.testing.assert_close(states, (expected, -expected))

    def test_evaluator_without_assigned_levels_skips_policy(self):
        empty_info = {"num_episodes": 0, "returns": {"train": [], "test": []}}
        for mode, rank, count in (("easy", 6, 7), ("exploration", 1, 2)):
            with self.subTest(mode=mode):
                config = {**self.config, "distribution_mode": mode}
                builder = partial(EnvAdapter, **config)
                evaluation = EvaluationLoop(
                    builder,
                    seed=rank * 2,
                    num_envs=2,
                    num_evaluators=count,
                    **self.evaluation_kwargs,
                )
                policy = Mock()
                info = evaluation.run(policy, num_episodes_per_env=2)
                self.assertEqual(info, empty_info)
                policy.choose_action.assert_not_called()

    def test_evaluation_repeats_the_full_level_range_on_each_run(self):
        builder = partial(EnvAdapter, **self.config)
        policy = Mock()
        policy.choose_action.return_value = {"env_action": {"action": np.array([0])}}
        evaluation = EvaluationLoop(builder, start_levels=[11, 20, 30], num_levels=3)
        for _ in range(2):
            info = evaluation.run(policy, num_episodes_per_env=2)
            self.assertEqual(info["num_episodes"], 18)
            self.assertCountEqual(info["returns"]["train"], [11, 12, 13] * 2)
            self.assertCountEqual(info["returns"]["test"], [20, 21, 22, 30, 31, 32] * 2)

    def test_evaluation_returns_empty_splits_for_zero_episodes(self):
        builder = partial(EnvAdapter, **self.config)
        evaluation = EvaluationLoop(builder, seed=5, num_envs=2)
        policy = Mock()
        info = evaluation.run(policy, num_episodes_per_env=0)
        expected = {"num_episodes": 0, "returns": {"train": [], "test": []}}
        self.assertEqual(info, expected)
        self.assertEqual(EvaluationLoop.aggregate([info]), {"num_episodes": 0})
        policy.choose_action.assert_not_called()

    def test_evaluation_skips_empty_level_ranges(self):
        builder = partial(EnvAdapter, **self.config)
        expected = {"num_episodes": 0, "returns": {"train": [], "test": []}}
        for key, value in (("start_levels", []), ("num_levels", 0)):
            with self.subTest(key=key):
                evaluation = EvaluationLoop(builder, **{key: value})
                policy = Mock()
                info = evaluation.run(policy, num_episodes_per_env=1)
                self.assertEqual(info, expected)
                policy.choose_action.assert_not_called()

    def test_human_evaluation_uses_eval_ranges_without_training_options(self):
        config = {"id": self.config["id"], "render_mode": "human"}
        builder = partial(EnvAdapter, **config)
        evaluation = EvaluationLoop(
            builder, seed=7, num_envs=2, start_levels=[11, 20], num_levels=1
        )
        policy = Mock()
        policy.choose_action.return_value = {"env_action": {"action": np.array([0, 1])}}
        for episodes in (2, 1):
            info = evaluation.run(policy, num_episodes_per_env=episodes)
            result = EvaluationLoop.aggregate([info])
            self.assertEqual(result["num_episodes"], 2 * episodes)
            self.assertEqual(result["train_return_mean"], 11)
            self.assertEqual(result["test_return_mean"], 20)
        calls = self.make.call_args_list
        self.assertEqual([call.kwargs["rand_seed"] for call in calls], [7, 8] * 2)
        self.assertEqual([call.kwargs["start_level"] for call in calls], [11, 20] * 2)
        for call in calls:
            self.assertEqual(call.kwargs["render_mode"], "human")
            self.assertEqual(call.kwargs["num_levels"], 1)


if __name__ == "__main__":
    unittest.main()
