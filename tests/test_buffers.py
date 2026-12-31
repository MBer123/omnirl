import subprocess
import sys
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

import numpy as np

from omnirl.algorithms.base.policy import StochasticPolicy
from omnirl.algorithms.off_policy import ddpg, sac, tqc
from omnirl.buffers.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer
from omnirl.buffers.rollout_buffer import RolloutBuffer
from omnirl.envs.base.collection import GymnasiumCollectionLoop
from omnirl.utils import tree_map

OBS_SPEC = {"state": {"shape": (1,), "dtype": np.float32}}
DISCRETE_SPEC = {"action": {"type": "discrete", "shape": (), "dtype": np.int64, "n": 2}}
CONTINUOUS_SPEC = {"action": {"type": "continuous", "shape": (2,), "dtype": np.float32}}


def make_rollout(start, count):
    values = np.arange(start, start + count, dtype=np.float32).reshape(1, count)
    return {
        "states": {"state": values[..., None]},
        "next_states": {"state": values[..., None] + 1},
        "action": {"action": np.stack((values, -values), axis=-1)},
        "rewards": values,
        "terminals": values % 2 == 0,
        "extra_data": {"hidden_state": values[..., None] * 2},
    }


class RolloutBufferTest(unittest.TestCase):
    def test_flat_rollout_does_not_import_torch(self):
        script = dedent(
            """
            import sys
            import numpy as np
            from omnirl.buffers.rollout_buffer import RolloutBuffer

            rewards = np.array([[1.0]], dtype=np.float32)
            states = rewards[..., None]
            dones = np.array([[False]])
            rollout = {
                "states": {"state": states},
                "next_states": {"state": states},
                "action": {"action": np.array([[0]])},
                "rewards": rewards,
                "dones": dones,
                "terminals": dones,
                "version": 0,
                "extra_data": {"log_probs": -rewards},
            }
            obs_spec = {"state": {"shape": (1,), "dtype": np.float32}}
            action_spec = {
                "action": {"type": "discrete", "shape": (), "dtype": np.int64, "n": 2}
            }
            memory = RolloutBuffer(obs_spec, action_spec, batch_size=1)
            memory.add(rollout)
            batch = memory.get_batch(0, 1)
            np.testing.assert_array_equal(batch["log_probs"], -rewards)
            assert "torch" not in sys.modules, "Flat rollout loaded PyTorch"
            """
        )
        root = Path(__file__).resolve().parents[1]
        subprocess.run([sys.executable, "-c", script], cwd=root, check=True)

    def test_collection_stores_lstm_state_at_fragment_start(self):
        envs = [Mock(), Mock()]
        for i, env in enumerate(envs):
            obs = {"state": np.array([i + 1], dtype=np.float32)}
            env.reset.return_value = (obs, {})
            env.step.side_effect = [
                (obs, 0.0, i == 0 and step == 2, False, {}) for step in range(1, 5)
            ]
        collection = GymnasiumCollectionLoop(Mock(side_effect=envs), num_envs=2)
        network = {"actor": {"layer_type": "LSTM", "lstm_hidden_dim": 3}}
        policy = StochasticPolicy(OBS_SPEC, DISCRETE_SPEC, network_kwargs=network)
        memory_kwargs = {
            "batch_size": 8,
            "collection_fragment_length": 2,
            "track_version": False,
        }
        memory = RolloutBuffer(OBS_SPEC, DISCRETE_SPEC, **memory_kwargs)

        memory.add(collection.run(policy, 2))
        states = collection.hidden_states
        expected = tuple(state.transpose(0, 1).numpy().copy() for state in states)
        memory.add(collection.run(policy, 2))

        first = memory.get_batch(0, 2)["initial_hidden_states"]
        second = memory.get_batch(1, 2)["initial_hidden_states"]
        for initial, resumed, state in zip(first, second, expected, strict=True):
            self.assertEqual(initial.shape, (2, 1, 3))
            np.testing.assert_array_equal(initial, np.zeros_like(state))
            np.testing.assert_array_equal(resumed, state)
            self.assertFalse(state[0].any())
            self.assertTrue(state[1].any())

    def test_batch_preserves_single_and_nested_initial_hidden_states(self):
        values = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        counts = np.arange(2, dtype=np.int64).reshape(2, 1, 1)
        for nested in (False, True):
            with self.subTest(nested=nested):
                memory = RolloutBuffer(OBS_SPEC, CONTINUOUS_SPEC, batch_size=2)
                for i in range(2):
                    rollout = make_rollout(i, 1)
                    rollout.update(version=0, dones=rollout["terminals"])
                    state = values[i : i + 1]
                    if nested:
                        state = {"memory": state, "info": {"count": counts[i : i + 1]}}
                    rollout["initial_hidden_states"] = state
                    memory.add(rollout)

                stored = memory.get_batch(0, 1)["initial_hidden_states"]
                if nested:
                    count = stored["info"]["count"]
                    np.testing.assert_array_equal(count, counts, strict=True)
                    stored = stored["memory"]
                np.testing.assert_array_equal(stored, values, strict=True)

    def test_collection_requests_across_rounds(self):
        granted = {"granted": True, "required_version": None}
        waiting = {"granted": False, "required_version": None}
        for track_version in (True, False):
            with self.subTest(track_version=track_version):
                memory = RolloutBuffer(
                    OBS_SPEC,
                    CONTINUOUS_SPEC,
                    batch_size=1,
                    track_version=track_version,
                )
                expected = {
                    "needs_backpressure": True,
                    "supports_prefetch": False,
                    "needs_fresh_weights": track_version,
                }
                self.assertEqual(memory.capabilities(), expected)
                for count, version in enumerate((7, 8), start=1):
                    memory.on_learn([{"version": version}])
                    stale = {"granted": False, "required_version": version}
                    decision = memory.request_collection(version - 1, 1)
                    self.assertEqual(decision, stale if track_version else granted)
                    self.assertEqual(memory.request_collection(version, 1), granted)

                    rollout = make_rollout(0, 1)
                    rollout.update(version=version, dones=rollout["terminals"])
                    memory.add(rollout)
                    self.assertEqual(memory.request_collection(version, 1), waiting)
                    expected_stats = {"available_data": 1, "collected_data": count}
                    self.assertEqual(memory.stats(), expected_stats)

    def test_reservations_include_inflight_fragments_and_partial_tail(self):
        def fragment(start):
            rollout = make_rollout(start, 2)
            rollout = tree_map(lambda values: values.swapaxes(0, 1), rollout)
            rollout.update(version=96, dones=rollout["terminals"])
            return rollout

        memory = RolloutBuffer(OBS_SPEC, CONTINUOUS_SPEC, batch_size=5)
        waiting = {"granted": False, "required_version": None}
        stale = {"granted": False, "required_version": 96}
        self.assertTrue(memory.request_collection(96, 2)["granted"])
        self.assertEqual(memory.request_collection(95, 2), stale)
        self.assertEqual(memory.request_collection(97, 2), waiting)
        self.assertTrue(memory.request_collection(96, 2)["granted"])

        # The fast sampler finishes twice before the first fragment arrives.
        memory.add(fragment(2))
        self.assertTrue(memory.request_collection(96, 2)["granted"])
        self.assertEqual(memory.request_collection(96, 2), waiting)
        self.assertEqual(memory.request_collection(95, 2), waiting)
        memory.add(fragment(4))
        self.assertFalse(memory.ready())
        self.assertEqual(memory.stats()["available_data"], 4)
        memory.add(fragment(0))
        self.assertTrue(memory.ready())
        rewards = memory.get_batch(0, 1)["rewards"]
        np.testing.assert_array_equal(rewards[:, 0], [2, 3, 4, 5, 0])


class ReplayBufferTest(unittest.TestCase):
    def test_ddpg_collection_replays_actions_and_actor_state(self):
        self.check_collection_replay(ddpg, is_continuous=True)

    def test_sac_collection_replays_actions_and_actor_state(self):
        for is_continuous in (False, True):
            with self.subTest(is_continuous=is_continuous):
                self.check_collection_replay(sac, is_continuous)

    def test_tqc_collection_replays_actions_and_actor_state(self):
        self.check_collection_replay(tqc, is_continuous=True)

    def check_collection_replay(self, agent, is_continuous):
        observations = np.arange(5, dtype=np.float32).reshape(5, 1)
        env = Mock()
        env.reset.return_value = ({"state": observations[0]}, {})
        env.step.side_effect = [
            ({"state": observations[t]}, float(t), False, t == 3, {})
            for t in range(1, 5)
        ]
        collection = GymnasiumCollectionLoop(lambda: env)
        network = {"actor": {"layer_type": "LSTM", "lstm_hidden_dim": 3}}
        action_spec = DISCRETE_SPEC
        if is_continuous:
            action_spec = {
                "action": {
                    "type": "continuous",
                    "shape": (1,),
                    "dtype": np.float32,
                    "low": np.array([-2.0], dtype=np.float32),
                    "high": np.array([2.0], dtype=np.float32),
                }
            }
        policy = agent.Policy(OBS_SPEC, action_spec, network_kwargs=network)
        policy.set_weights(policy.actor.state_dict(), version=0)
        options = {"collection_fragment_length": 2, "batch_size": 2, "max_size": 2}
        memory = ReplayBuffer(OBS_SPEC, action_spec, **options)

        memory.add(collection.run(policy, 2))
        first = memory.get_batch(0, 1)
        np.testing.assert_array_equal(first["states"]["state"], observations[None, :2])
        for initial in first["initial_hidden_states"]:
            np.testing.assert_array_equal(initial, 0)
        expected = policy.choose_action(first["states"])["hidden_states"]

        policy.set_weights(policy.actor.state_dict(), version=1)
        memory.add(collection.run(policy, 2))
        second = memory.get_batch(0, 1)
        states = second["states"]["state"]
        next_states = second["next_states"]["state"]
        np.testing.assert_array_equal(states, observations[[2, 0]][None])
        np.testing.assert_array_equal(next_states, observations[None, 3:5])
        np.testing.assert_array_equal(second["dones"], [[True, False]])
        np.testing.assert_array_equal(second["terminals"], [[False, False]])
        calls = env.step.call_args_list[-2:]
        env_actions = [call.args[0]["action"] for call in calls]
        actions = second["actions"]["action"][0]
        self.assertEqual(actions.dtype, np.float32 if is_continuous else np.int64)
        expected_env_actions = actions * 2 if is_continuous else actions
        np.testing.assert_array_equal(env_actions, expected_env_actions)
        initial_states = second["initial_hidden_states"]
        for initial, state in zip(initial_states, expected, strict=True):
            batch_first = state.transpose(0, 1).numpy()
            np.testing.assert_allclose(initial, batch_first, atol=1e-6)

    def test_recurrent_replay_preserves_fragments_across_ring_writes(self):
        replay_kwargs = {"batch_size": 13, "max_size": 13, "replay_ratio": 0.6}
        memory = ReplayBuffer(
            OBS_SPEC, DISCRETE_SPEC, collection_fragment_length=4, **replay_kwargs
        )
        steps = np.arange(4, dtype=np.float32)
        next_fragment = 0
        writes = [(2, [0, 1]), (2, [3, 1, 2]), (4, [6, 7, 5])]
        for num_envs, expected_slots in writes:
            start = 4 * next_fragment
            values = np.arange(start, start + 4 * num_envs, dtype=np.float32)
            values = values.reshape(num_envs, 4)
            hidden = values[:, :2, None]
            terminals = values % 5 == 2
            rollout = {
                "states": {"state": values[..., None]},
                "next_states": {"state": values[..., None] + 1},
                "action": {"action": (values % 2).astype(np.int64)},
                "rewards": values,
                "terminals": terminals,
                "dones": terminals | (values % 7 == 1),
                "initial_hidden_states": (hidden, hidden + 100),
                "extra_data": {"scores": (values + 5)[..., None]},
            }
            memory.add(rollout)
            next_fragment += num_envs

            expected = 4 * np.asarray(expected_slots)[:, None] + steps
            rows = expected.flatten()
            size = rows.size
            self.assertEqual(memory.available_size, size)
            self.assertEqual(memory.collected_size, next_fragment * 4)
            states = memory.state_memory["state"][:size, 0]
            next_states = memory.next_state_memory["state"][:size, 0]
            actions = memory.action_memory["action"][:size]
            np.testing.assert_array_equal(states, rows)
            np.testing.assert_array_equal(next_states, rows + 1)
            np.testing.assert_array_equal(actions, rows % 2)
            np.testing.assert_array_equal(memory.reward_memory[:size], rows)
            terminals = rows % 5 == 2
            dones = terminals | (rows % 7 == 1)
            np.testing.assert_array_equal(memory.terminal_memory[:size], terminals)
            count = len(expected_slots)
            stored_dones = memory.fragment_memory["dones"][:count]
            np.testing.assert_array_equal(stored_dones, dones.reshape(count, 4))
            stored_hidden, stored_cell = memory.fragment_memory["initial_hidden_states"]
            expected_hidden = expected[:, :2, None]
            np.testing.assert_array_equal(stored_hidden[:count], expected_hidden)
            np.testing.assert_array_equal(stored_cell[:count], expected_hidden + 100)

        for world_size, rank, count in ((1, 0, 3), (2, 0, 1), (2, 1, 2)):
            batch = memory.get_batch(rank, world_size)
            self.assertIsNotNone(batch)
            rewards = batch["rewards"]
            self.assertEqual(rewards.shape, (count, 4))
            starts = rewards[:, 0]
            self.assertEqual(len(np.unique(starts)), count)
            self.assertTrue(np.isin(starts, expected[:, 0]).all())
            sampled = starts[:, None] + steps
            np.testing.assert_array_equal(rewards, sampled)
            next_states = batch["next_states"]["state"]
            np.testing.assert_array_equal(batch["states"]["state"], sampled[..., None])
            np.testing.assert_array_equal(next_states, sampled[..., None] + 1)
            np.testing.assert_array_equal(batch["actions"]["action"], sampled % 2)
            np.testing.assert_array_equal(batch["scores"], sampled[..., None] + 5)
            terminals = sampled % 5 == 2
            dones = terminals | (sampled % 7 == 1)
            np.testing.assert_array_equal(batch["terminals"], terminals)
            np.testing.assert_array_equal(batch["dones"], dones)
            hidden, cell = batch["initial_hidden_states"]
            expected_hidden = sampled[:, :2, None]
            np.testing.assert_array_equal(hidden, expected_hidden)
            np.testing.assert_array_equal(cell, expected_hidden + 100)

        memory.on_learn([{}, {}])
        self.assertEqual(memory.replayed_size, 12)
        self.assertFalse(memory.ready())

    def test_replay_ratio_is_optional(self):
        for buffer_class in (ReplayBuffer, PrioritizedReplayBuffer):
            memory_kwargs = {
                "obs_spec": OBS_SPEC,
                "action_spec": CONTINUOUS_SPEC,
                "batch_size": 5,
                "max_size": 7,
            }
            memory = buffer_class(**memory_kwargs)
            expected = {
                "needs_backpressure": False,
                "supports_prefetch": True,
                "needs_fresh_weights": False,
            }
            self.assertEqual(memory.capabilities(), expected)
            memory.add(make_rollout(0, 5))
            self.assertTrue(memory.ready())
            granted = {"granted": True, "required_version": None}
            self.assertEqual(memory.request_collection(0, 1), granted)

    def test_replay_ratio_prefill_and_exact_update_count(self):
        memory_kwargs = {
            "obs_spec": OBS_SPEC,
            "action_spec": CONTINUOUS_SPEC,
            "batch_size": 256,
            "warmup_size": 1024,
            "max_size": 2048,
            "replay_ratio": 32,
        }
        memory = ReplayBuffer(**memory_kwargs)
        memory.add(make_rollout(0, 1024))
        self.assertFalse(memory.ready())
        self.assertTrue(memory.request_collection(0, 1)["granted"])
        memory.add(make_rollout(1024, 64))
        for _ in range(8):
            self.assertTrue(memory.ready())
            self.assertTrue(memory.request_collection(0, 1)["granted"])
            batch = memory.get_batch(0, 1)
            self.assertEqual(len(batch["rewards"]), 256)
            memory.on_learn([{}])
        self.assertFalse(memory.ready())
        self.assertIsNone(memory.get_batch(0, 1))
        self.assertTrue(memory.request_collection(0, 1)["granted"])

    def test_replay_ratio_allows_collection_during_learning(self):
        cases = ((0.25, 128, 1), (2, 16, 1), (32, 1, 1), (32, 8, 8))
        for buffer_class in (ReplayBuffer, PrioritizedReplayBuffer):
            for ratio, fragment, updates_per_fragment in cases:
                case = {"buffer": buffer_class.__name__, "ratio": ratio}
                with self.subTest(**case, fragment=fragment):
                    memory_kwargs = {
                        "obs_spec": OBS_SPEC,
                        "action_spec": CONTINUOUS_SPEC,
                        "batch_size": 32,
                        "warmup_size": 64,
                        "max_size": 64,
                        "replay_ratio": ratio,
                    }
                    memory = buffer_class(**memory_kwargs)
                    memory.add(make_rollout(0, 64))
                    self.assertFalse(memory.ready())
                    self.assertTrue(memory.request_collection(0, 1)["granted"])
                    memory.add(make_rollout(64, fragment))

                    for update in range(2 * updates_per_fragment):
                        self.assertTrue(memory.ready())
                        can_collect = update == 0 or update >= updates_per_fragment
                        decision = memory.request_collection(0, 1)
                        self.assertEqual(decision["granted"], can_collect)
                        self.assertIsNone(decision["required_version"])
                        batches = [memory.get_batch(rank, 2) for rank in range(2)]
                        if update == 0:
                            # The next fragment arrives before training completes.
                            memory.add(make_rollout(64 + fragment, fragment))
                            self.assertEqual(memory.replayed_size, 0)
                            decision = memory.request_collection(0, 1)
                            self.assertFalse(decision["granted"])

                        train_infos = []
                        for batch in batches:
                            train_info = {
                                "indices": batch.get("indices", []),
                                "generations": batch.get("generations", []),
                                "priorities": np.ones(len(batch["rewards"])),
                            }
                            train_infos.append(train_info)
                        memory.on_learn(train_infos)
                        self.assertEqual(memory.replayed_size, 32 * (update + 1))

                    self.assertFalse(memory.ready())
                    self.assertIsNone(memory.get_batch(0, 2))
                    self.assertTrue(memory.request_collection(0, 1)["granted"])

    def test_replay_ratio_progress_with_fragments_and_multiple_ranks(self):
        for buffer_class in (ReplayBuffer, PrioritizedReplayBuffer):
            for ratio in (0.25, 8, 32):
                for fragment in (1, 3, 16):
                    for warmup in (0, 11):
                        case = {
                            "buffer": buffer_class.__name__,
                            "ratio": ratio,
                            "fragment": fragment,
                            "warmup": warmup,
                        }
                        with self.subTest(**case):
                            memory_kwargs = {
                                "obs_spec": OBS_SPEC,
                                "action_spec": CONTINUOUS_SPEC,
                                "batch_size": 5,
                                "warmup_size": warmup,
                                "max_size": 7,
                                "replay_ratio": ratio,
                            }
                            memory = buffer_class(**memory_kwargs)
                            capabilities = memory.capabilities()
                            self.assertTrue(capabilities["needs_backpressure"])
                            self.assertFalse(capabilities["supports_prefetch"])
                            self.assertFalse(capabilities["needs_fresh_weights"])
                            message = "sampling and training stopped making progress"
                            for _ in range(200):
                                decision = memory.request_collection(0, 1)
                                self.assertTrue(decision["granted"])
                                # Four samplers can receive permission before any add.
                                for _ in range(4):
                                    start = memory.collected_size
                                    rollout = make_rollout(start, fragment)
                                    memory.add(rollout)
                                while memory.ready():
                                    batches = [memory.get_batch(r, 2) for r in range(2)]
                                    sizes = [len(batch["rewards"]) for batch in batches]
                                    self.assertEqual(sizes, [2, 3])
                                    learn_infos = []
                                    for batch in batches:
                                        empty_indices = np.array([], dtype=int)
                                        indices = batch.get("indices", empty_indices)
                                        priorities = np.ones(len(batch["rewards"]))
                                        learn_info = {
                                            "indices": indices,
                                            "generations": batch.get("generations"),
                                            "priorities": priorities,
                                        }
                                        learn_infos.append(learn_info)
                                    memory.on_learn(learn_infos)
                                    prefill_size = max(5, warmup)
                                    new_samples = memory.collected_size - prefill_size
                                    budget = ratio * max(0, new_samples)
                                    self.assertLessEqual(memory.replayed_size, budget)
                                if memory.replayed_size >= 100:
                                    self.assertLess(budget - memory.replayed_size, 5)
                                    break
                            else:
                                self.fail(message)

    def test_wraparound_and_oversized_rollouts(self):
        for buffer_class in (ReplayBuffer, PrioritizedReplayBuffer):
            with self.subTest(buffer=buffer_class.__name__):
                memory_kwargs = {
                    "obs_spec": OBS_SPEC,
                    "action_spec": CONTINUOUS_SPEC,
                    "batch_size": 5,
                    "warmup_size": 6,
                    "max_size": 5,
                }
                memory = buffer_class(**memory_kwargs)
                memory.add(make_rollout(0, 5))
                self.assertFalse(memory.ready())
                self.assertIsNone(memory.get_batch(0, 1))
                learn_info = {
                    "indices": np.arange(5),
                    "generations": np.ones(5, dtype=np.int64),
                    "priorities": np.arange(1, 6),
                }
                memory.on_learn([learn_info])
                self.assertEqual(memory.replayed_size, 5)

                memory.add(make_rollout(5, 2))
                self.assertTrue(memory.ready())
                np.testing.assert_array_equal(memory.reward_memory, [5, 6, 2, 3, 4])
                if isinstance(memory, PrioritizedReplayBuffer):
                    expected_priorities = np.array([5, 5, 3, 4, 5]) + 1e-6
                    priorities = memory.priority_memory
                    np.testing.assert_allclose(priorities, expected_priorities)

                memory.add(make_rollout(7, 8))
                expected = np.arange(10, 15, dtype=np.float32)
                states = memory.state_memory["state"][:, 0]
                next_states = memory.next_state_memory["state"][:, 0]
                np.testing.assert_array_equal(states, expected)
                np.testing.assert_array_equal(next_states, expected + 1)
                actions = memory.action_memory["action"]
                expected_actions = np.stack((expected, -expected), axis=-1)
                np.testing.assert_array_equal(actions, expected_actions)
                np.testing.assert_array_equal(memory.reward_memory, expected)
                np.testing.assert_array_equal(memory.terminal_memory, expected % 2 == 0)
                hidden_states = memory.extra_data_memory["hidden_state"][:, 0]
                np.testing.assert_array_equal(hidden_states, expected * 2)
                expected_stats = {"available_data": 5, "collected_data": 15}
                self.assertEqual(memory.stats(), expected_stats)
                if isinstance(memory, PrioritizedReplayBuffer):
                    np.testing.assert_allclose(memory.priority_memory, 5 + 1e-6)

    def test_rank_batches_keep_sample_fields_aligned(self):
        position_spec = {"shape": (), "dtype": np.int32}
        obs_spec = {**OBS_SPEC, "position": position_spec}
        action_spec = {**CONTINUOUS_SPEC, "mode": DISCRETE_SPEC["action"]}
        for buffer_class in (ReplayBuffer, PrioritizedReplayBuffer):
            with self.subTest(buffer=buffer_class.__name__):
                memory_kwargs = {
                    "obs_spec": obs_spec,
                    "action_spec": action_spec,
                    "batch_size": 5,
                    "max_size": 5,
                }
                memory = buffer_class(**memory_kwargs)
                rollout = make_rollout(0, 5)
                positions = rollout["rewards"].astype(np.int32)
                rollout["states"]["position"] = positions
                rollout["next_states"]["position"] = positions + 1
                rollout["action"]["mode"] = (positions % 2).astype(np.int64)
                memory.add(rollout)
                for rank, size in enumerate((2, 3)):
                    batch = memory.get_batch(rank, 2)
                    self.assertNotIn("n_steps", batch)
                    self.assertNotIn("future_rewards", batch)
                    states = batch["states"]["state"]
                    self.assertEqual(states.shape, (size, 1))
                    rewards = batch["rewards"]
                    np.testing.assert_array_equal(states[:, 0], rewards)
                    positions = batch["states"]["position"]
                    next_positions = batch["next_states"]["position"]
                    self.assertEqual(positions.dtype, np.int32)
                    np.testing.assert_array_equal(positions, rewards)
                    np.testing.assert_array_equal(next_positions, rewards + 1)
                    hidden_states = batch["hidden_state"][:, 0]
                    np.testing.assert_array_equal(hidden_states, rewards * 2)
                    expected_actions = np.stack((rewards, -rewards), axis=-1)
                    actions = batch["actions"]["action"]
                    modes = batch["actions"]["mode"]
                    self.assertEqual(modes.dtype, np.int64)
                    np.testing.assert_array_equal(actions, expected_actions)
                    np.testing.assert_array_equal(modes, rewards % 2)
                    if isinstance(memory, PrioritizedReplayBuffer):
                        np.testing.assert_array_equal(batch["indices"], rewards)
                        np.testing.assert_allclose(batch["weights"], np.ones(size))
                        expected_generations = np.ones(size, dtype=np.int64)
                        generations = batch["generations"]
                        np.testing.assert_array_equal(generations, expected_generations)
                    else:
                        self.assertEqual(np.unique(batch["rewards"]).size, size)
                        self.assertNotIn("weights", batch)
                        self.assertNotIn("indices", batch)
                        self.assertNotIn("generations", batch)

    def test_n_step_replay_stops_at_episode_and_fragment_boundaries(self):
        rewards = np.arange(1, 11, dtype=np.float64).reshape(2, 5)
        rollout = {
            "states": {"state": rewards[..., None]},
            "next_states": {"state": rewards[..., None] + 10},
            "action": {"action": (rewards % 2).astype(np.int64)},
            "rewards": rewards,
            "terminals": rewards == 2,
            "dones": (rewards == 2) | (rewards == 9),
            "extra_data": {"scores": -rewards},
        }
        options = dict(n_step=3, batch_size=10, max_size=10)
        memory = ReplayBuffer(OBS_SPEC, DISCRETE_SPEC, **options)
        memory.add(rollout)
        batch = memory.get_batch(0, 1)

        order = np.argsort(batch["states"]["state"][:, 0])
        future = [
            [2, 0], [0, 0], [4, 5], [5, 0], [0, 0],
            [7, 8], [8, 9], [9, 0], [0, 0], [0, 0],
        ]
        steps = [2, 1, 3, 2, 1, 3, 3, 2, 1, 1]
        endpoints = np.array([2, 2, 5, 5, 5, 8, 9, 9, 9, 10])
        self.assertEqual(batch["future_rewards"].dtype, np.float32)
        self.assertEqual(batch["n_steps"].dtype, np.int32)
        np.testing.assert_array_equal(batch["rewards"][order], rewards.flatten())
        np.testing.assert_array_equal(batch["scores"][order], -rewards.flatten())
        np.testing.assert_array_equal(batch["future_rewards"][order], future)
        np.testing.assert_array_equal(batch["n_steps"][order], steps)
        np.testing.assert_array_equal(batch["terminals"][order], endpoints == 2)
        next_states = batch["next_states"]["state"][order, 0]
        np.testing.assert_array_equal(next_states, endpoints + 10)

    def test_n_step_recurrent_replay_keeps_one_step_successors(self):
        rollout = make_rollout(1, 5)
        dones = rollout["rewards"] == 3
        rollout.update(dones=dones, terminals=dones)
        rollout["initial_hidden_states"] = np.zeros((1, 1, 2), dtype=np.float32)
        options = dict(n_step=3, batch_size=5, max_size=5, collection_fragment_length=5)
        memory = PrioritizedReplayBuffer(OBS_SPEC, CONTINUOUS_SPEC, **options)
        memory.add(rollout)
        batch = memory.get_batch(0, 1)

        next_states = batch["next_states"]["state"][..., 0]
        np.testing.assert_array_equal(next_states, [[2, 3, 4, 5, 6]])
        np.testing.assert_array_equal(batch["dones"], dones)
        np.testing.assert_array_equal(batch["terminals"], rollout["rewards"] <= 3)
        np.testing.assert_array_equal(batch["n_steps"], [[3, 2, 1, 2, 1]])
        np.testing.assert_array_equal(batch["indices"], [0])

    def test_prioritized_updates_rebuild_deep_ancestor_paths(self):
        memory = PrioritizedReplayBuffer(
            obs_spec=OBS_SPEC,
            action_spec=CONTINUOUS_SPEC,
            max_size=257,
            alpha=1.0,
        )
        memory.add(make_rollout(0, 257))
        updated_slots = ([12], [13, 14, 15], [0, 128, 256])
        priorities = np.ones(257, dtype=np.float64)
        for slots in updated_slots:
            indices = np.array(slots)
            updates = 1.0 / (indices + 2).astype(np.float32)
            learn_info = {
                "indices": indices,
                "generations": np.ones(len(slots), dtype=np.int64),
                "priorities": updates,
            }
            memory.on_learn([learn_info])
            priorities[indices] = updates + 1e-6

            width = memory.tree_capacity
            sums = np.zeros(width)
            minimums = np.full(width, np.inf)
            sums[: len(priorities)] = priorities
            minimums[: len(priorities)] = priorities
            while width > 1:
                width //= 2
                sums = sums.reshape(width, 2).sum(axis=1)
                minimums = minimums.reshape(width, 2).min(axis=1)
                np.testing.assert_array_equal(memory.sum_tree[width : 2 * width], sums)
                min_level = memory.min_tree[width : 2 * width]
                np.testing.assert_array_equal(min_level, minimums)

    def test_prioritized_sampling_probabilities_and_weights(self):
        for alpha in (0.0, 0.6, 1.0):
            for capacity, count in ((1, 1), (5, 3), (5, 5)):
                with self.subTest(alpha=alpha, capacity=capacity, count=count):
                    memory_kwargs = {
                        "obs_spec": OBS_SPEC,
                        "action_spec": CONTINUOUS_SPEC,
                        "batch_size": 1,
                        "max_size": capacity,
                        "alpha": alpha,
                    }
                    memory = PrioritizedReplayBuffer(**memory_kwargs)
                    memory.rng = np.random.default_rng(7)
                    memory.add(make_rollout(0, count))
                    priorities = np.arange(1, count + 1, dtype=np.float32)
                    learn_info = {
                        "indices": np.arange(count),
                        "generations": np.ones(count, dtype=np.int64),
                        "priorities": priorities,
                    }
                    memory.on_learn([learn_info])

                    indices, sample_info = memory._sample(30000)
                    self.assertTrue(np.all(indices < count))
                    scaled_priorities = (priorities + 1e-6).astype(np.float64) ** alpha
                    probabilities = scaled_priorities / scaled_priorities.sum()
                    frequencies = np.bincount(indices, minlength=count) / indices.size
                    np.testing.assert_allclose(frequencies, probabilities, atol=0.01)
                    expected_weights = probabilities[indices] / probabilities.min()
                    expected_weights = expected_weights ** (-memory.beta)
                    weights = sample_info["weights"]
                    np.testing.assert_allclose(weights, expected_weights, rtol=1e-6)
                    self.assertEqual(weights.dtype, np.float32)

                    empty_indices, empty_info = memory._sample(0)
                    self.assertEqual(empty_indices.size, 0)
                    self.assertEqual(empty_info["weights"].size, 0)
                    self.assertEqual(empty_info["generations"].size, 0)

    def test_prioritized_sampling_roundoff_cannot_select_padding(self):
        memory_kwargs = {
            "obs_spec": OBS_SPEC,
            "action_spec": CONTINUOUS_SPEC,
            "batch_size": 1,
            "max_size": 3,
            "alpha": 1.0,
        }
        memory = PrioritizedReplayBuffer(**memory_kwargs)
        memory.add(make_rollout(0, 3))
        priorities = np.array([2**34, 1 + 3 * 2**-17, 5 * 2**34], dtype=np.float32)
        learn_info = {
            "indices": np.arange(3),
            "generations": np.ones(3, dtype=np.int64),
            "priorities": priorities,
        }
        memory.on_learn([learn_info])
        memory.rng = Mock()
        memory.rng.random.return_value = np.array([np.nextafter(1.0, 0.0)])

        indices, sample_info = memory._sample(1)

        np.testing.assert_array_equal(indices, [2])
        self.assertTrue(np.all(np.isfinite(sample_info["weights"])))
        self.assertTrue(np.all(sample_info["weights"] > 0))

    def test_prioritized_updates_filter_stale_rows_before_duplicate_reduction(self):
        memory_kwargs = {
            "obs_spec": OBS_SPEC,
            "action_spec": CONTINUOUS_SPEC,
            "batch_size": 5,
            "max_size": 5,
            "alpha": 1.0,
        }
        memory = PrioritizedReplayBuffer(**memory_kwargs)
        memory.add(make_rollout(0, 5))
        old_info = {
            "indices": np.array([0, 1, 3]),
            "generations": np.ones(3, dtype=np.int64),
            "priorities": np.array([99, 98, 4], dtype=np.float32),
        }
        memory.add(make_rollout(5, 2))
        new_info = {
            "indices": np.array([0, 0, 1, 3]),
            "generations": np.array([2, 2, 2, 1], dtype=np.int64),
            "priorities": np.array([2, 3, 5, 2], dtype=np.float32),
        }
        memory.on_learn([old_info, new_info])

        expected_priorities = np.array([3, 5, 1, 4, 1], dtype=np.float32)
        expected_priorities[[0, 1, 3]] += 1e-6
        np.testing.assert_allclose(memory.priority_memory, expected_priorities)
        self.assertAlmostEqual(memory.max_priority, 5 + 1e-6)
        self.assertAlmostEqual(memory.sum_tree[1], expected_priorities.sum(), places=5)
        self.assertEqual(memory.min_tree[1], 1)
        indices, sample_info = memory._sample(100)
        expected_weights = expected_priorities[indices] ** (-memory.beta)
        np.testing.assert_allclose(sample_info["weights"], expected_weights, rtol=1e-6)

    def test_prioritized_oversized_rollout_invalidates_sampled_generations(self):
        memory_kwargs = {
            "obs_spec": OBS_SPEC,
            "action_spec": CONTINUOUS_SPEC,
            "batch_size": 5,
            "max_size": 5,
            "beta_anneal_steps": 2,
        }
        memory = PrioritizedReplayBuffer(**memory_kwargs)
        memory.add(make_rollout(0, 5))
        batch = memory.get_batch(0, 1)
        memory.add(make_rollout(5, 12))
        np.testing.assert_array_equal(batch["generations"], np.ones(5, dtype=np.int64))
        np.testing.assert_array_equal(memory.generation_memory, np.full(5, 2))
        learn_info = {
            "indices": batch["indices"],
            "generations": batch["generations"],
            "priorities": np.full(5, 1000, dtype=np.float32),
        }
        memory.on_learn([learn_info])

        np.testing.assert_array_equal(memory.priority_memory, np.ones(5))
        self.assertEqual(memory.max_priority, 1)
        self.assertEqual(memory.sum_tree[1], 5)
        self.assertEqual(memory.min_tree[1], 1)
        self.assertEqual(memory.replayed_size, 5)
        self.assertAlmostEqual(memory.beta, 0.7)


if __name__ == "__main__":
    unittest.main()
