import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np

from omnirl.algorithms.off_policy import c51_dqn, dqn, dueling_dqn, qr_dqn
from omnirl.envs.gymnasium import CollectionLoop, EvaluationLoop
from omnirl.envs.gymnasium import EnvAdapter, EnvProvider


class GymnasiumEnvironmentTest(unittest.TestCase):
    def test_collection_accepts_vector_settings_as_keywords(self):
        env_builder = Mock()
        with patch("omnirl.envs.base.collection.AsyncVectorEnv") as vector_env:
            vector_env.return_value.reset.return_value = (np.zeros((3, 4)), {})
            collection = CollectionLoop(
                env_builder=env_builder, seed=17, num_envs=3, vector_mode="async"
            )

        vector_env.assert_called_once_with(env_builder, 3)
        self.assertIs(collection.vector_env, vector_env.return_value)
        collection.vector_env.reset.assert_called_once_with(seed=17)

    def test_collection_returns_batched_trajectories(self):
        for num_envs in (1, 3):
            for is_continuous in (False, True):
                with self.subTest(num_envs=num_envs, continuous=is_continuous):
                    envs = []
                    expected_states = []
                    expected_next_states = []
                    for i in range(num_envs):
                        observations = [[i, 0], [i, 1], [i, -1], [i, 2]]
                        observations = np.asarray(observations, dtype=np.float32)
                        env = Mock()
                        env.reset.side_effect = [
                            (observations[0], {}),
                            (observations[2], {}),
                        ]
                        env.step.side_effect = [
                            (observations[1], 1.0, i % 2 == 0, i % 2 == 1, {}),
                            (observations[3], 2.0, False, False, {}),
                        ]
                        envs.append(env)
                        expected_states.append(observations[[0, 2]])
                        expected_next_states.append(observations[[1, 3]])

                    actions = np.arange(num_envs)
                    if is_continuous:
                        actions = np.stack((actions, -actions), axis=-1)
                        actions = actions.astype(np.float32)
                    hidden_state = np.arange(num_envs * 3, dtype=np.float32)
                    hidden_state = hidden_state.reshape(num_envs, 3)
                    policy = Mock()
                    policy.sample_action.return_value = {
                        "action": actions,
                        "env_action": actions + 10,
                        "extra_data": {
                            "log_probs": np.full(num_envs, -0.5, dtype=np.float32),
                            "hidden_state": hidden_state,
                        },
                    }
                    env_builder = Mock(side_effect=envs)
                    collection = CollectionLoop(env_builder, seed=10, num_envs=num_envs)

                    rollout = collection.run(policy, num_steps=2)

                    np.testing.assert_array_equal(rollout["states"], expected_states)
                    next_states = rollout["next_states"]
                    np.testing.assert_array_equal(next_states, expected_next_states)
                    self.assertEqual(rollout["states"].dtype, np.float32)
                    expected_rewards = np.tile([1.0, 2.0], (num_envs, 1))
                    expected_terminals = [[i % 2 == 0, False] for i in range(num_envs)]
                    expected_dones = np.tile([True, False], (num_envs, 1))
                    expected_actions = np.stack((actions, actions), axis=1)
                    terminals = rollout["terminals"]
                    np.testing.assert_array_equal(rollout["rewards"], expected_rewards)
                    np.testing.assert_array_equal(terminals, expected_terminals)
                    np.testing.assert_array_equal(rollout["dones"], expected_dones)
                    np.testing.assert_array_equal(rollout["action"], expected_actions)

                    extra_data = rollout["extra_data"]
                    expected_log_probs = np.full((num_envs, 2), -0.5, dtype=np.float32)
                    expected_hidden = np.arange(num_envs * 3, dtype=np.float32)
                    expected_hidden = expected_hidden.reshape(num_envs, 1, 3)
                    expected_hidden = np.repeat(expected_hidden, 2, axis=1)
                    log_probs = extra_data["log_probs"]
                    hidden_state = extra_data["hidden_state"]
                    np.testing.assert_array_equal(log_probs, expected_log_probs)
                    np.testing.assert_array_equal(hidden_state, expected_hidden)
                    self.assertEqual(policy.sample_action.call_count, 2)

    def test_recurrent_dqn_collection_resets_only_finished_envs(self):
        envs = [gym.make("CartPole-v1", max_episode_steps=limit) for limit in (1, 3)]
        for env in envs:
            self.addCleanup(env.close)
        network = {"layer_type": "LSTM", "lstm_hidden_dim": 3}
        for agent in (dqn, dueling_dqn, c51_dqn, qr_dqn):
            with self.subTest(agent=agent.__name__):
                collection = CollectionLoop(Mock(side_effect=envs), seed=10, num_envs=2)
                policy = agent.Policy(state_dim=4, action_dim=2, network_kwargs=network)

                first = collection.run(policy, num_steps=1)
                second = collection.run(policy, num_steps=1)

                np.testing.assert_array_equal(first["dones"], [[True], [False]])
                decision = policy.choose_action(first["states"][:, 0])
                for index, state in enumerate(decision["hidden_states"]):
                    initial = first["initial_hidden_states"][index]
                    carried = second["initial_hidden_states"][index]
                    self.assertEqual(initial.shape, (2, 1, 3))
                    np.testing.assert_array_equal(initial, 0)
                    np.testing.assert_array_equal(carried[0], 0)
                    np.testing.assert_array_equal(carried[1], state[:, 1].numpy())

    def test_collection_preserves_reused_observations_across_resets_and_runs(self):
        frame = np.zeros((2, 3, 1), dtype=np.uint8)
        frames = iter(range(1, 5))

        def reset(seed=None):
            frame.fill(40)
            return frame, {}

        def step(action):
            number = next(frames)
            frame.fill(number)
            return frame, float(number), number == 4, number == 2, {}

        env = Mock()
        env.reset.side_effect = reset
        env.step.side_effect = step
        actions = np.zeros(1, dtype=np.int32)
        policy = Mock()
        policy.sample_action.return_value = {
            "action": actions,
            "env_action": actions,
            "extra_data": {"scores": actions},
        }
        collection = CollectionLoop(lambda: env, seed=17)
        first = collection.run(policy, 2)
        actions.fill(8)
        second = collection.run(policy, 2)
        frame.fill(77)
        cases = [(first, [40, 1], [1, 2]), (second, [40, 3], [3, 4])]
        for rollout, states, next_states in cases:
            for field, expected in (("states", states), ("next_states", next_states)):
                values = np.asarray(expected, dtype=np.uint8).reshape(1, 2, 1, 1, 1)
                values = np.broadcast_to(values, (1, 2, 2, 3, 1))
                np.testing.assert_array_equal(rollout[field], values, strict=True)
        np.testing.assert_array_equal(first["terminals"], [[False, False]])
        np.testing.assert_array_equal(first["dones"], [[False, True]])
        np.testing.assert_array_equal(second["terminals"], [[False, True]])
        np.testing.assert_array_equal(first["action"], [[0, 0]])
        np.testing.assert_array_equal(first["extra_data"]["scores"], [[0, 0]])

    def test_collection_disables_rendering(self):
        raw_env = Mock(action_space=gym.spaces.Discrete(2))
        config = {"id": "Example-v0", "render_mode": "human"}
        make_target = "omnirl.envs.gymnasium.backend.gym.make"

        with patch(make_target, return_value=raw_env) as make:
            env = EnvProvider.build(config, role="collection")

        make.assert_called_once_with("Example-v0", render_mode=None)
        self.assertIsInstance(env, EnvAdapter)
        self.assertIs(env.env, raw_env)

    def test_evaluation_preserves_rendering(self):
        raw_env = Mock(action_space=gym.spaces.Discrete(2))
        config = {"id": "Example-v0", "render_mode": "human"}
        make_target = "omnirl.envs.gymnasium.backend.gym.make"

        with patch(make_target, return_value=raw_env) as make:
            env = EnvProvider.build(config, role="evaluation")

        make.assert_called_once_with("Example-v0", render_mode="human")
        self.assertIsInstance(env, EnvAdapter)
        self.assertIs(env.env, raw_env)

    def test_specification_disables_rendering(self):
        raw_env = Mock(action_space=gym.spaces.Discrete(2))
        config = {"id": "Example-v0", "render_mode": "human"}
        make_target = "omnirl.envs.gymnasium.backend.gym.make"

        with patch(make_target, return_value=raw_env) as make:
            env = EnvProvider.build(config, role="specification")

        make.assert_called_once_with("Example-v0", render_mode=None)
        self.assertIsInstance(env, EnvAdapter)
        self.assertIs(env.env, raw_env)

    def test_provider_forwards_environment_options(self):
        config = {"id": "Example-v0", "render_mode": "human", "max_episode_steps": 7}
        raw_env = Mock(action_space=gym.spaces.Discrete(2))
        make_target = "omnirl.envs.gymnasium.backend.gym.make"
        with patch(make_target, return_value=raw_env) as make:
            EnvProvider.build(config, role="collection")
        expected_options = {"render_mode": None, "max_episode_steps": 7}
        make.assert_called_once_with("Example-v0", **expected_options)
        self.assertEqual(config["render_mode"], "human")
        self.assertEqual(config["max_episode_steps"], 7)

    def test_toy_text_observations_match_spec_on_reset_and_step(self):
        for env_id, state_dim in (("FrozenLake-v1", 16), ("Blackjack-v1", 45)):
            with self.subTest(env_id=env_id):
                config = {"id": env_id}
                spec = EnvProvider.get_spec(config)
                self.assertEqual(spec["env_spec"]["state_dim"], state_dim)

                raw_env = gym.make(env_id)
                env = EnvProvider.build(config)
                self.addCleanup(raw_env.close)
                self.addCleanup(env.close)
                reset_pair = env.reset(seed=7)[0], raw_env.reset(seed=7)[0]
                step_pair = env.step(0)[0], raw_env.step(0)[0]
                expected_dtype = spec["state_spec"]["state_dtype"]
                for observation, raw in (reset_pair, step_pair):
                    expected = gym.spaces.flatten(raw_env.observation_space, raw)
                    np.testing.assert_array_equal(observation, expected)
                    self.assertEqual(observation.dtype, expected_dtype)

    def test_scalar_integer_box_observation_encoding(self):
        one_hot = {"one_hot_observation": True}
        cases = [
            ((1,), {}, [-2], [1], np.int32),
            ((1,), one_hot, [1, 0, 0, 0], [0, 0, 0, 1], np.int64),
            ((), one_hot, [1, 0, 0, 0], [0, 0, 0, 1], np.int64),
        ]
        for shape, options, initial, final, dtype in cases:
            with self.subTest(shape=shape, options=options):
                raw_env = gym.Env()
                raw_env.observation_space = gym.spaces.Box(-2, 1, shape, np.int32)
                raw_env.action_space = gym.spaces.Box(-1, 2, (1,), np.int32)
                raw_env.reset = Mock(return_value=(np.full(shape, -2, np.int32), {}))
                transition = (np.full(shape, 1, np.int32), 0.0, False, False, {})
                raw_env.step = Mock(return_value=transition)
                config = {"id": "Example-v0", **options}
                with patch("gymnasium.make", return_value=raw_env):
                    spec = EnvProvider.get_spec(config)
                    env = EnvProvider.build(config)
                self.addCleanup(env.close)

                self.assertEqual(spec["state_spec"]["state_dim"], len(initial))
                self.assertEqual(spec["state_spec"]["state_dtype"], dtype)
                self.assertEqual(env.action_space, gym.spaces.Discrete(4))
                observations = env.reset()[0], env.step(0)[0]
                for observation, values in zip(observations, (initial, final)):
                    expected = np.array(values, dtype=dtype)
                    np.testing.assert_array_equal(observation, expected, strict=True)
                    self.assertTrue(env.observation_space.contains(observation))
                raw_action = raw_env.step.call_args.args[0]
                np.testing.assert_array_equal(raw_action, np.array([-1], np.int32))

    def test_box_observations_are_preserved_by_default(self):
        for shape, dtype in (((1,), np.float32), ((2,), np.int32)):
            with self.subTest(shape=shape, dtype=dtype):
                raw_env = gym.Env()
                raw_env.observation_space = gym.spaces.Box(-2, 1, shape, dtype)
                raw_env.action_space = gym.spaces.Discrete(2)
                config = {"id": "Example-v0"}
                with patch("gymnasium.make", return_value=raw_env):
                    env = EnvProvider.build(config)
                self.addCleanup(env.close)
                self.assertIs(env.observation_space, raw_env.observation_space)

    def test_integer_box_actions_preserve_bounds_shape_and_dtype(self):
        raw_env = gym.Env()
        raw_env.observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        raw_env.action_space = gym.spaces.Box(-1, 2, (1,), np.int32)
        config = {"id": "Example-v0"}
        with patch("omnirl.envs.gymnasium.backend.gym.make", return_value=raw_env):
            spec = EnvProvider.get_spec(config)
            env = EnvProvider.build(config)
        self.addCleanup(env.close)
        self.assertFalse(spec["env_spec"]["is_continuous"])
        self.assertEqual(spec["env_spec"]["action_dim"], 4)

        with patch.object(raw_env, "step") as step:
            for index in range(4):
                env.step(np.int64(index))
                action = step.call_args.args[0]
                self.assertTrue(raw_env.action_space.contains(action))
                expected = np.array([index - 1], dtype=np.int32)
                np.testing.assert_array_equal(action, expected, strict=True)

    def test_spec_uses_provider_and_closes_environment(self):
        class CustomProvider(EnvProvider):
            pass

        cases = [("CartPole-v1", 4, 2, False), ("Pendulum-v1", 3, 1, True)]
        for env_id, state_dim, action_dim, is_continuous in cases:
            with self.subTest(env_id=env_id):
                config = {"id": env_id}
                env = EnvProvider.build(config)
                try:
                    build_kwargs = {"autospec": True, "return_value": env}
                    with patch.object(CustomProvider, "build", **build_kwargs) as build:
                        with patch.object(env, "close", wraps=env.close) as close:
                            spec = CustomProvider.get_spec(config)
                            close.assert_called_once_with()
                    build.assert_called_once_with(config, role="specification")
                finally:
                    env.close()

                env_spec = {
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                    "is_continuous": is_continuous,
                }
                self.assertEqual(set(spec), {"env_spec", "state_spec", "action_spec"})
                self.assertEqual(spec["env_spec"], env_spec)
                state_spec = {**env_spec, "state_dtype": np.dtype(np.float32)}
                self.assertEqual(spec["state_spec"], state_spec)
                for key, value in env_spec.items():
                    self.assertEqual(spec["action_spec"][key], value)
                for name, bound in [("action_low", -2.0), ("action_high", 2.0)]:
                    if is_continuous:
                        action_bound = spec["action_spec"][name]
                        np.testing.assert_array_equal(action_bound, [bound])
                    else:
                        self.assertIsNone(spec["action_spec"][name])

    def test_evaluation_resets_metrics_between_runs(self):
        for render_mode in (None, "human", "rgb_array"):
            with self.subTest(render_mode=render_mode):
                observation = np.zeros(2, dtype=np.float32)
                env = Mock(render_mode=render_mode)
                env.reset.return_value = (observation, {})
                env.step.side_effect = [
                    (observation, 1.0, False, False, {}),
                    (observation, 2.0, True, False, {}),
                    (observation, 5.0, False, True, {}),
                    (observation, 9.0, True, False, {}),
                ]
                policy = Mock()
                policy.choose_action.return_value = {"env_action": np.array([0])}
                evaluation = EvaluationLoop(env_builder=lambda: env, seed=10)

                first = evaluation.run(policy, num_episodes_per_env=2)
                second = evaluation.run(policy, num_episodes_per_env=1)

                expected_first = {
                    "num_episodes": 2,
                    "metrics": {
                        "return_mean": 4.0,
                        "return_std": 1.0,
                        "return_max": 5.0,
                        "return_min": 3.0,
                    },
                }
                expected_second = {
                    "num_episodes": 1,
                    "metrics": {
                        "return_mean": 9.0,
                        "return_std": 0.0,
                        "return_max": 9.0,
                        "return_min": 9.0,
                    },
                }
                self.assertEqual(first, expected_first)
                self.assertEqual(second, expected_second)
                self.assertEqual(env.reset.call_count, 4)
                self.assertEqual(policy.choose_action.call_count, 4)
                env.render.assert_not_called()

    def test_evaluation_batches_equal_episodes_per_env(self):
        cases = [(2, 10, [2, 3, 2, 3, 3, 3]), (1, None, [2, 3, 3])]
        for num_episodes, seed, returns in cases:
            for is_continuous in (False, True):
                with self.subTest(episodes=num_episodes, continuous=is_continuous):
                    envs = []
                    for i in range(3):
                        observation = np.array([i, 0], dtype=np.float32)
                        env = Mock(render_mode="human")
                        env.reset.return_value = (observation, {})
                        steps = []
                        length = 3 if i == 0 else 1
                        reward = float(i + 1)
                        for _ in range(num_episodes):
                            for step in range(1, length + 1):
                                done = step == length
                                obs = np.array([i, step], dtype=np.float32)
                                terminated = done and i % 2 == 0
                                truncated = done and i % 2 == 1
                                transition = (obs, reward, terminated, truncated, {})
                                steps.append(transition)
                        env.step.side_effect = steps
                        envs.append(env)

                    def choose_action(observations):
                        actions = observations[:, 0].astype(np.int64)
                        if is_continuous:
                            actions = np.stack((actions, -actions), axis=-1)
                        return {"env_action": actions}

                    policy = Mock()
                    policy.choose_action.side_effect = choose_action
                    env_builder = Mock(side_effect=envs)
                    evaluation = EvaluationLoop(env_builder, seed=seed, num_envs=3)
                    result = evaluation.run(policy, num_episodes)

                    returns = np.asarray(returns, dtype=np.float32)
                    expected_metrics = {
                        "return_mean": float(returns.mean()),
                        "return_std": float(returns.std()),
                        "return_max": float(returns.max()),
                        "return_min": float(returns.min()),
                    }
                    self.assertEqual(result["num_episodes"], 3 * num_episodes)
                    self.assertEqual(result["metrics"], expected_metrics)
                    expected_batches = [[0, 1, 2]] * num_episodes
                    expected_batches += [[0]] * (2 * num_episodes)
                    calls = policy.choose_action.call_args_list
                    self.assertEqual(len(calls), len(expected_batches))
                    for call, expected in zip(calls, expected_batches):
                        np.testing.assert_array_equal(call.args[0][:, 0], expected)
                    policy.sample_action.assert_not_called()
                    for i, env in enumerate(envs):
                        expected_seed = None if seed is None else seed + i
                        reset_kwargs = env.reset.call_args_list[0].kwargs
                        expected_steps = num_episodes * (3 if i == 0 else 1)
                        self.assertEqual(reset_kwargs, {"seed": expected_seed})
                        self.assertEqual(env.reset.call_count, num_episodes + 1)
                        self.assertEqual(env.step.call_count, expected_steps)
                        env.render.assert_not_called()
                        expected_action = np.array([i, -i]) if is_continuous else i
                        for call in env.step.call_args_list:
                            np.testing.assert_array_equal(call.args[0], expected_action)


if __name__ == "__main__":
    unittest.main()
