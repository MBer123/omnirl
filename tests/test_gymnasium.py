import unittest
from functools import partial
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np

from omnirl.algorithms.off_policy import qr_dqn, rainbow
from omnirl.envs.base.core.vector import SyncVectorEnv
from omnirl.envs.gymnasium import CollectionLoop, EnvAdapter, EvaluationLoop


class GymnasiumEnvironmentTest(unittest.TestCase):
    def test_sync_vector_preserves_named_actions_and_observation_shapes(self):
        envs = [Mock(), Mock()]
        images = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
        scores = np.array([4, 5], dtype=np.int32)
        for i, env in enumerate(envs):
            obs = {"image": images[i], "score": scores[i]}
            info = {"level": 2} if i else {}
            env.step.return_value = (obs, 0.0, False, False, info)

        vector = SyncVectorEnv(Mock(side_effect=envs), num_envs=2)
        self.addCleanup(vector.close)
        moves = np.array([1, 0])
        speeds = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        for actions in ({"move": moves}, {"move": moves, "speed": speeds}):
            with self.subTest(fields=tuple(actions)):
                obs, _, _, _, infos = vector.step(actions)
                np.testing.assert_array_equal(obs["image"], images, strict=True)
                np.testing.assert_array_equal(obs["score"], scores, strict=True)
                self.assertEqual(infos, {"level": [None, 2]})
                for i, env in enumerate(envs):
                    action = env.step.call_args.args[0]
                    self.assertEqual(action.keys(), actions.keys())
                    for name, values in actions.items():
                        np.testing.assert_array_equal(action[name], values[i])

    def test_collection_accepts_vector_settings_as_keywords(self):
        env_builder = Mock()
        with patch("omnirl.envs.base.collection.AsyncVectorEnv") as vector_env:
            observation = {"state": np.zeros((3, 4))}
            vector_env.return_value.reset.return_value = (observation, {})
            collection = CollectionLoop(
                env_builder=env_builder, seed=17, num_envs=3, vector_mode="async"
            )

        vector_env.assert_called_once_with(env_builder, 3)
        self.assertIs(collection.vector_env, vector_env.return_value)
        collection.vector_env.reset.assert_called_once_with(seed=17, options=None)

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
                        initial, first, reset, last = [
                            {"state": state} for state in observations
                        ]
                        env = Mock()
                        env.reset.side_effect = [(initial, {}), (reset, {})]
                        env.step.side_effect = [
                            (first, 1.0, i % 2 == 0, i % 2 == 1, {}),
                            (last, 2.0, False, False, {}),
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
                        "action": {"action": actions},
                        "env_action": {"action": actions + 10},
                        "extra_data": {
                            "log_probs": np.full(num_envs, -0.5, dtype=np.float32),
                            "hidden_state": hidden_state,
                        },
                    }
                    env_builder = Mock(side_effect=envs)
                    collection = CollectionLoop(env_builder, seed=10, num_envs=num_envs)

                    rollout = collection.run(policy, num_steps=2)

                    states = rollout["states"]["state"]
                    next_states = rollout["next_states"]["state"]
                    np.testing.assert_array_equal(states, expected_states)
                    np.testing.assert_array_equal(next_states, expected_next_states)
                    self.assertEqual(states.dtype, np.float32)
                    expected_rewards = np.tile([1.0, 2.0], (num_envs, 1))
                    expected_terminals = [[i % 2 == 0, False] for i in range(num_envs)]
                    expected_dones = np.tile([True, False], (num_envs, 1))
                    expected_actions = np.stack((actions, actions), axis=1)
                    terminals = rollout["terminals"]
                    np.testing.assert_array_equal(rollout["rewards"], expected_rewards)
                    np.testing.assert_array_equal(terminals, expected_terminals)
                    np.testing.assert_array_equal(rollout["dones"], expected_dones)
                    stored_actions = rollout["action"]["action"]
                    np.testing.assert_array_equal(stored_actions, expected_actions)
                    for i, env in enumerate(envs):
                        for call in env.step.call_args_list:
                            action = call.args[0]["action"]
                            np.testing.assert_array_equal(action, actions[i] + 10)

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
                    for call in policy.sample_action.call_args_list:
                        self.assertIsNone(call.kwargs["hidden_states"])

    def test_recurrent_dqn_collection_resets_only_finished_envs(self):
        builder = partial(EnvAdapter, id="CartPole-v1")
        spec = EnvAdapter.get_spec(builder)
        envs = [builder(max_episode_steps=limit) for limit in (1, 3)]
        for env in envs:
            self.addCleanup(env.close)
        network = {"layer_type": "LSTM", "lstm_hidden_dim": 3}
        cases = (
            (rainbow, {}),
            (rainbow, {"dueling": True}),
            (rainbow, {"num_atoms": 51}),
            (qr_dqn, {}),
        )
        for agent, options in cases:
            with self.subTest(agent=agent.__name__, options=options):
                collection = CollectionLoop(Mock(side_effect=envs), seed=10, num_envs=2)
                policy = agent.Policy(**spec, network_kwargs={**network, **options})

                first = collection.run(policy, num_steps=1)
                second = collection.run(policy, num_steps=1)

                np.testing.assert_array_equal(first["dones"], [[True], [False]])
                observations = {"state": first["states"]["state"][:, 0]}
                decision = policy.choose_action(observations)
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
            return {"state": frame}, {}

        def step(action):
            number = next(frames)
            frame.fill(number)
            return {"state": frame}, float(number), number == 4, number == 2, {}

        env = Mock()
        env.reset.side_effect = reset
        env.step.side_effect = step
        actions = np.zeros(1, dtype=np.int32)
        policy = Mock()
        policy.sample_action.return_value = {
            "action": {"action": actions},
            "env_action": {"action": actions},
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
                actual = rollout[field]["state"]
                np.testing.assert_array_equal(actual, values, strict=True)
        np.testing.assert_array_equal(first["terminals"], [[False, False]])
        np.testing.assert_array_equal(first["dones"], [[False, True]])
        np.testing.assert_array_equal(second["terminals"], [[False, True]])
        np.testing.assert_array_equal(first["action"]["action"], [[0, 0]])
        np.testing.assert_array_equal(first["extra_data"]["scores"], [[0, 0]])

    def test_adapter_forwards_environment_options(self):
        for render_mode in (None, "human", "rgb_array"):
            with self.subTest(render_mode=render_mode):
                options = {"render_mode": render_mode, "max_episode_steps": 7}
                config = {"id": "Example-v0", **options}
                raw_env = Mock(action_space=gym.spaces.Discrete(2))
                raw_env.render_mode = render_mode
                with patch.object(gym, "make", return_value=raw_env) as make:
                    env = EnvAdapter(**config)

                make.assert_called_once_with("Example-v0", **options)
                self.assertIsInstance(env, EnvAdapter)
                self.assertIs(env.env, raw_env)
                self.assertEqual(env.env.render_mode, render_mode)
                self.assertIs(env.render(), raw_env.render.return_value)
                raw_env.render.assert_called_once_with()
                self.assertEqual(config, {"id": "Example-v0", **options})

    def test_spec_preserves_render_mode(self):
        builder = partial(EnvAdapter, id="Example-v0", render_mode="human")
        raw_env = Mock(action_space=gym.spaces.Discrete(2))
        raw_env.observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        with patch.object(gym, "make", return_value=raw_env) as make:
            EnvAdapter.get_spec(builder)

        make.assert_called_once_with("Example-v0", render_mode="human")
        raw_env.close.assert_called_once_with()

    def test_adapter_preserves_dict_observations(self):
        raw_env = gym.Env()
        raw_env.observation_space = gym.spaces.Dict(
            image=gym.spaces.Box(0, 255, (4, 4, 3), np.uint8),
            position=gym.spaces.Box(-1, 1, (2,), np.float32),
        )
        raw_env.action_space = gym.spaces.Box(-2, 3, (2,), np.float32)
        initial = raw_env.observation_space.sample()
        final = raw_env.observation_space.sample()
        action = raw_env.action_space.sample()
        raw_env.reset = Mock(return_value=(initial, {"seed": 7}))
        raw_env.step = Mock(return_value=(final, 1.0, True, False, {"score": 1}))
        builder = partial(EnvAdapter, id="Example-v0")
        with patch.object(gym, "make", return_value=raw_env):
            spec = EnvAdapter.get_spec(builder)
            env = builder()
        self.addCleanup(env.close)

        expected_obs = {
            "image": {"shape": (4, 4, 3), "dtype": np.uint8},
            "position": {"shape": (2,), "dtype": np.float32},
        }
        self.assertEqual(spec["obs_spec"], expected_obs)
        self.assertEqual(set(spec["action_spec"]), {"action"})
        action_spec = spec["action_spec"]["action"]
        self.assertEqual(action_spec["type"], "continuous")
        self.assertEqual(action_spec["shape"], (2,))
        self.assertEqual(action_spec["dtype"], np.float32)
        np.testing.assert_array_equal(action_spec["low"], [-2, -2])
        np.testing.assert_array_equal(action_spec["high"], [3, 3])

        obs, info = env.reset(seed=7)
        self.assertIs(obs, initial)
        self.assertEqual(info, {"seed": 7})
        obs, reward, terminated, truncated, info = env.step({"action": action})
        raw_env.step.assert_called_once_with(action)
        self.assertIs(obs, final)
        outcome = reward, terminated, truncated, info
        self.assertEqual(outcome, (1.0, True, False, {"score": 1}))

    def test_toy_text_observations_match_spec_on_reset_and_step(self):
        for env_id, state_dim in (("FrozenLake-v1", 16), ("Blackjack-v1", 45)):
            with self.subTest(env_id=env_id):
                builder = partial(EnvAdapter, id=env_id)
                spec = EnvAdapter.get_spec(builder)
                state_spec = spec["obs_spec"]["state"]
                self.assertEqual(state_spec["shape"], (state_dim,))

                raw_env = gym.make(env_id)
                env = builder()
                self.addCleanup(raw_env.close)
                self.addCleanup(env.close)
                reset_pair = env.reset(seed=7)[0], raw_env.reset(seed=7)[0]
                step_pair = env.step({"action": 0})[0], raw_env.step(0)[0]
                expected_dtype = state_spec["dtype"]
                for obs, raw in (reset_pair, step_pair):
                    observation = obs["state"]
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
                builder = partial(EnvAdapter, id="Example-v0", **options)
                with patch("gymnasium.make", return_value=raw_env):
                    spec = EnvAdapter.get_spec(builder)
                    env = builder()
                self.addCleanup(env.close)

                state_spec = spec["obs_spec"]["state"]
                self.assertEqual(state_spec["shape"], (len(initial),))
                self.assertEqual(state_spec["dtype"], dtype)
                self.assertEqual(env.env.action_space, gym.spaces.Discrete(4))
                observations = env.reset()[0], env.step({"action": 0})[0]
                for obs, values in zip(observations, (initial, final)):
                    observation = obs["state"]
                    expected = np.array(values, dtype=dtype)
                    np.testing.assert_array_equal(observation, expected, strict=True)
                    self.assertTrue(env.env.observation_space.contains(observation))
                raw_action = raw_env.step.call_args.args[0]
                np.testing.assert_array_equal(raw_action, np.array([-1], np.int32))

    def test_box_observations_are_preserved_by_default(self):
        for shape, dtype in (((1,), np.float32), ((2,), np.int32)):
            with self.subTest(shape=shape, dtype=dtype):
                raw_env = gym.Env()
                raw_env.observation_space = gym.spaces.Box(-2, 1, shape, dtype)
                raw_env.action_space = gym.spaces.Discrete(2)
                with patch("gymnasium.make", return_value=raw_env):
                    env = EnvAdapter(id="Example-v0")
                self.addCleanup(env.close)
                self.assertIs(env.env.observation_space, raw_env.observation_space)

    def test_integer_box_actions_preserve_bounds_shape_and_dtype(self):
        raw_env = gym.Env()
        raw_env.observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        raw_env.action_space = gym.spaces.Box(-1, 2, (1,), np.int32)
        builder = partial(EnvAdapter, id="Example-v0")
        with patch.object(gym, "make", return_value=raw_env):
            spec = EnvAdapter.get_spec(builder)
            env = builder()
        self.addCleanup(env.close)
        action_spec = spec["action_spec"]["action"]
        self.assertEqual(action_spec["type"], "discrete")
        self.assertEqual(action_spec["n"], 4)

        transition = (np.zeros(2, dtype=np.float32), 0.0, False, False, {})
        with patch.object(raw_env, "step", return_value=transition) as step:
            for index in range(4):
                env.step({"action": np.int64(index)})
                action = step.call_args.args[0]
                self.assertTrue(raw_env.action_space.contains(action))
                expected = np.array([index - 1], dtype=np.int32)
                np.testing.assert_array_equal(action, expected, strict=True)

    def test_spec_uses_builder_and_closes_environment(self):
        cases = [("CartPole-v1", 4, 2, False), ("Pendulum-v1", 3, 1, True)]
        for env_id, state_dim, action_dim, is_continuous in cases:
            with self.subTest(env_id=env_id):
                env = EnvAdapter(id=env_id)
                builder = Mock(return_value=env)
                with patch.object(env, "close", wraps=env.close) as close:
                    spec = EnvAdapter.get_spec(builder)
                builder.assert_called_once_with()
                close.assert_called_once_with()

                self.assertEqual(set(spec), {"obs_spec", "action_spec"})
                state = {"shape": (state_dim,), "dtype": np.dtype(np.float32)}
                self.assertEqual(spec["obs_spec"], {"state": state})
                self.assertEqual(set(spec["action_spec"]), {"action"})
                action = spec["action_spec"]["action"]
                if is_continuous:
                    self.assertEqual(action["type"], "continuous")
                    self.assertEqual(action["shape"], (action_dim,))
                    self.assertEqual(action["dtype"], np.float32)
                    np.testing.assert_array_equal(action["low"], [-2.0])
                    np.testing.assert_array_equal(action["high"], [2.0])
                else:
                    expected = {
                        "type": "discrete",
                        "shape": (),
                        "dtype": np.int64,
                        "n": action_dim,
                    }
                    self.assertEqual(action, expected)

    def test_evaluation_resets_metrics_between_runs(self):
        for render_mode in (None, "human", "rgb_array"):
            with self.subTest(render_mode=render_mode):
                observation = {"state": np.zeros(2, dtype=np.float32)}
                env = Mock(render_mode=render_mode)
                env.reset.return_value = (observation, {})
                env.step.side_effect = [
                    (observation, 1.0, False, False, {}),
                    (observation, 2.0, True, False, {}),
                    (observation, 5.0, False, True, {}),
                    (observation, 9.0, True, False, {}),
                ]
                policy = Mock()
                env_action = {"action": np.array([0])}
                policy.choose_action.return_value = {"env_action": env_action}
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
                        env.reset.return_value = ({"state": observation}, {})
                        steps = []
                        length = 3 if i == 0 else 1
                        reward = float(i + 1)
                        for _ in range(num_episodes):
                            for step in range(1, length + 1):
                                done = step == length
                                state = np.array([i, step], dtype=np.float32)
                                obs = {"state": state}
                                terminated = done and i % 2 == 0
                                truncated = done and i % 2 == 1
                                transition = (obs, reward, terminated, truncated, {})
                                steps.append(transition)
                        env.step.side_effect = steps
                        envs.append(env)

                    def choose_action(observations, hidden_states=None):
                        actions = observations["state"][:, 0].astype(np.int64)
                        if is_continuous:
                            actions = np.stack((actions, -actions), axis=-1)
                        return {"env_action": {"action": actions}}

                    policy = Mock()
                    policy.choose_action.side_effect = choose_action
                    env_builder = Mock(side_effect=envs)
                    evaluation = EvaluationLoop(env_builder, seed=seed, num_envs=3)
                    result = evaluation.run(policy, num_episodes)

                    returns = np.asarray(returns, dtype=np.float64)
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
                        self.assertIsNone(call.kwargs["hidden_states"])
                        batch = call.args[0]["state"]
                        np.testing.assert_array_equal(batch[:, 0], expected)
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
                            action = call.args[0]["action"]
                            np.testing.assert_array_equal(action, expected_action)


if __name__ == "__main__":
    unittest.main()
