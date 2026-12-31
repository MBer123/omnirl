import copy
import tempfile
import threading
import unittest
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from unittest.mock import Mock, call, patch

import numpy as np
import ray
import torch

from omnirl.algorithms.base import BaseLearner
from omnirl.buffers import PrioritizedReplayBuffer, ReplayBuffer, RolloutBuffer
from omnirl.envs.gymnasium import EvaluationLoop
from omnirl.runtime import Runner
from omnirl.runtime.evaluator import Evaluator
from omnirl.runtime.sampler import Sampler
from omnirl.runtime.weight_store import WeightStore
from omnirl.utils import tree_map


SCALAR_OBS = {"state": {"shape": (1,), "dtype": np.float32}}
VECTOR_OBS = {"state": {"shape": (4,), "dtype": np.float32}}
DISCRETE = {"action": {"type": "discrete", "shape": (), "dtype": np.int64, "n": 2}}
CONTINUOUS = {"action": {"type": "continuous", "shape": (1,), "dtype": np.float32}}
CONTINUOUS_PAIR = {"action": {**CONTINUOUS["action"], "shape": (2,)}}


@ray.remote
class MetricEvaluator:
    """Evaluator double returning fixed metrics.

    Args:
        metrics: Evaluation metrics returned by the double.
        num_episodes: Number of episodes represented by the metrics.
    """

    def __init__(self, metrics: dict, num_episodes: int):
        self.metrics = metrics
        self.num_episodes = num_episodes

    def evaluate(self, weights, version):
        self.weight = weights["weight"].item()
        return {
            "version": version,
            "num_episodes": self.num_episodes,
            "metrics": self.metrics,
        }

    def get_weight(self):
        """Return the weight received by the evaluator."""
        return self.weight


class SamplerCollectionTest(unittest.TestCase):
    def setUp(self):
        sampler_class = Sampler.__ray_metadata__.modified_class
        self.sampler = sampler_class.__new__(sampler_class)
        self.sampler.policy = Mock()
        self.sampler.collection = Mock()
        self.sampler.collection.run.return_value = {}
        self.sampler.fragment_length = 1
        self.sampler.num_envs = 2
        self.sampler.version = -1
        self.sampler.pending_weights = None
        self.memory = Mock()
        self.capabilities = {
            "needs_backpressure": True,
            "supports_prefetch": False,
            "needs_fresh_weights": True,
        }
        self.memory.capabilities.remote.return_value = self.capabilities
        self.granted = {"granted": True, "required_version": None}
        self.waiting = {"granted": False, "required_version": None}
        self.memory.request_collection.remote.return_value = self.granted
        self.memory.add.remote.side_effect = RuntimeError("fragment accepted")
        self.store = Mock()

    def collect_one_fragment(self):
        with patch.object(ray, "get", side_effect=lambda result: result):
            with self.assertRaisesRegex(RuntimeError, "fragment accepted"):
                self.sampler.rollout(self.memory, self.store)
        self.memory.capabilities.remote.assert_called_once_with()
        self.memory.stats.remote.assert_not_called()
        self.sampler.collection.run.assert_called_once()

    def test_sampler_failure_reaches_runner_while_waiting_for_data(self):
        """Surface rollout failures even when a buffer never becomes ready."""
        runner = Runner.__new__(Runner)
        runner.samplers = [Mock()]
        runner.memories = [Mock()]
        runner.weight_store = Mock()
        runner.inflight_updates = deque()
        runner._start_samplers()
        task = runner.samplers[0].rollout.remote.return_value
        results = [[False], RuntimeError("collection failed")]
        with (
            patch.object(ray, "get", side_effect=results) as get,
            patch.object(ray, "wait", return_value=([task], [])),
            self.assertRaisesRegex(RuntimeError, "collection failed"),
        ):
            runner._train_one_step()
        get.assert_called_with([task])

    def test_sampler_initializes_policy_and_collection_from_builders(self):
        policy_builder = Mock()
        collection_builder = Mock()
        with patch("omnirl.runtime.sampler.torch"):
            self.sampler.__init__(policy_builder, collection_builder, num_envs=3)

        policy_builder.assert_called_once_with(device="cpu")
        collection_builder.assert_called_once_with()
        self.assertIs(self.sampler.policy, policy_builder.return_value)
        self.assertIs(self.sampler.collection, collection_builder.return_value)
        self.assertEqual(self.sampler.num_envs, 3)

    def test_collection_waits_for_weights_and_admission(self):
        refresh = {"granted": False, "required_version": 8}
        decisions = [self.waiting] * 2 + [refresh] * 3 + [self.granted]
        self.memory.request_collection.remote.side_effect = decisions
        self.store.wait_for_update.remote.side_effect = [1, 2]
        snapshots = [({"w": 0}, 0), (None, 0), ({"w": 6}, 6), ({"w": 9}, 9)]
        self.sampler._fetch_weights = Mock(side_effect=snapshots)

        self.collect_one_fragment()

        waits = self.store.wait_for_update.remote.call_args_list
        self.assertEqual(waits, [call(0), call(1)])
        expected_queries = [call(self.store, v) for v in (-1, 0, 0, 0)]
        self.assertEqual(self.sampler._fetch_weights.call_args_list, expected_queries)
        expected_loads = [call({"w": 0}, 0), call({"w": 9}, 9)]
        self.assertEqual(self.sampler.policy.set_weights.call_args_list, expected_loads)
        expected_requests = [call(0, 2)] * 5 + [call(9, 2)]
        requests = self.memory.request_collection.remote.call_args_list
        self.assertEqual(requests, expected_requests)
        self.memory.add.remote.assert_called_once_with({"version": 9})

    def test_initial_request_uses_checkpoint_version(self):
        self.sampler._fetch_weights = Mock(return_value=({"w": 96}, 96))

        self.collect_one_fragment()

        self.sampler.policy.set_weights.assert_called_once_with({"w": 96}, 96)
        self.memory.request_collection.remote.assert_called_once_with(96, 2)
        self.memory.add.remote.assert_called_once_with({"version": 96})

    def test_admitted_version_skips_stats_and_weight_lookup(self):
        self.capabilities["needs_backpressure"] = False
        self.sampler.version = 7
        self.sampler._fetch_weights = Mock()

        self.collect_one_fragment()

        self.memory.request_collection.remote.assert_called_once_with(7, 2)
        self.sampler._fetch_weights.assert_not_called()
        self.memory.add.remote.assert_called_once_with({"version": 7})

    def test_untracked_collection_uses_prefetch_and_admission(self):
        self.capabilities["needs_fresh_weights"] = False
        self.memory.request_collection.remote.side_effect = [self.waiting, self.granted]
        self.sampler.version = 7
        self.sampler._sync_weights = Mock()

        self.collect_one_fragment()

        self.assertEqual(self.sampler._sync_weights.call_count, 2)
        requests = self.memory.request_collection.remote.call_args_list
        self.assertEqual(requests, [call(7, 2), call(7, 2)])
        self.memory.add.remote.assert_called_once_with({"version": 7})

    def test_collection_skips_admission_without_backpressure(self):
        self.capabilities["needs_fresh_weights"] = False
        self.capabilities["needs_backpressure"] = False
        self.capabilities["supports_prefetch"] = True
        self.sampler._sync_weights = Mock()

        self.collect_one_fragment()

        self.memory.request_collection.remote.assert_not_called()

    def test_tracked_collection_checks_add_before_next_request(self):
        self.sampler.version = 7
        pending = Mock()
        self.memory.add.remote.side_effect = [pending]
        results = [self.capabilities, self.granted, RuntimeError("write failed")]
        with (
            patch.object(ray, "get", side_effect=results) as get,
            self.assertRaisesRegex(RuntimeError, "write failed"),
        ):
            self.sampler.rollout(self.memory, self.store)

        get.assert_called_with(pending)
        self.memory.request_collection.remote.assert_called_once_with(7, 2)
        self.sampler.collection.run.assert_called_once()

    def test_async_collection_overlaps_pending_add(self):
        self.capabilities["needs_fresh_weights"] = False
        self.capabilities["needs_backpressure"] = False
        self.capabilities["supports_prefetch"] = True
        self.sampler._sync_weights = Mock()
        self.sampler.collection.run.side_effect = [{}, {}]
        pending = Mock()
        self.memory.add.remote.side_effect = [pending]
        results = [self.capabilities, RuntimeError("write failed")]
        with (
            patch.object(ray, "get", side_effect=results) as get,
            self.assertRaisesRegex(RuntimeError, "write failed"),
        ):
            self.sampler.rollout(self.memory, self.store)

        get.assert_called_with(pending)
        self.memory.request_collection.remote.assert_not_called()
        self.assertEqual(self.sampler.collection.run.call_count, 2)
        self.memory.add.remote.assert_called_once()


class EvaluatorTest(unittest.TestCase):
    def test_evaluator_initializes_policy_and_evaluation_from_builders(self):
        evaluator_class = Evaluator.__ray_metadata__.modified_class
        policy_builder = Mock()
        evaluation_builder = Mock()
        with patch("omnirl.runtime.evaluator.torch"):
            evaluator = evaluator_class(
                policy_builder, evaluation_builder, num_episodes_per_env=3, device="cpu"
            )

        policy_builder.assert_called_once_with(device="cpu")
        evaluation_builder.assert_called_once_with()
        self.assertIs(evaluator.policy, policy_builder.return_value)
        self.assertIs(evaluator.evaluation, evaluation_builder.return_value)

        evaluator.evaluation.run.return_value = {"num_episodes": 6}
        result = evaluator.evaluate({"weight": 1}, version=7)
        evaluator.policy.set_weights.assert_called_once_with({"weight": 1}, 7)
        evaluator.evaluation.run.assert_called_once_with(evaluator.policy, 3)
        self.assertEqual(result, {"version": 7, "num_episodes": 6})


class BufferRoutingTest(unittest.TestCase):
    def test_merge_preserves_nested_fragment_states(self):
        rewards = np.arange(9, dtype=np.float32).reshape(3, 3)
        hidden = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
        steps = np.array([5, 8, 3], dtype=np.int64)
        batches = []
        for rows in (slice(0, 2), slice(2, 3)):
            states = {"memory": (hidden[rows], -hidden[rows]), "steps": steps[rows]}
            batches.append({"rewards": rewards[rows], "initial_hidden_states": states})
        learner = Mock()
        learner.learn.return_value = {"memory": {"scores": rewards[:, 0]}}

        result = BaseLearner.learn_from_batches(learner, *batches)

        merged = learner.learn.call_args.args[0]
        np.testing.assert_array_equal(merged["rewards"], rewards, strict=True)
        states = merged["initial_hidden_states"]
        self.assertIsInstance(states["memory"], tuple)
        np.testing.assert_array_equal(states["memory"][0], hidden, strict=True)
        np.testing.assert_array_equal(states["memory"][1], -hidden, strict=True)
        np.testing.assert_array_equal(states["steps"], steps, strict=True)
        first, second = result["memory"]
        np.testing.assert_array_equal(first["scores"], rewards[:2, 0])
        np.testing.assert_array_equal(second["scores"], rewards[2:, 0])

    def test_merged_rows_and_feedback_with_overlapping_indices(self):
        first = {"rewards": np.array([11, 12]), "indices": np.array([0, 1])}
        second = {"rewards": np.array([21]), "indices": np.array([0])}
        feedback = {"priorities": np.array([1.5, 2.5, 3.5]), "version": 7}
        learner = Mock()
        learner.learn.return_value = {"memory": feedback}

        result = BaseLearner.learn_from_batches(learner, first, second)

        learner.learn.assert_called_once()
        batch = learner.learn.call_args.args[0]
        np.testing.assert_array_equal(batch["rewards"], [11, 12, 21])
        np.testing.assert_array_equal(batch["indices"], [0, 1, 0])
        first_info, second_info = result["memory"]
        np.testing.assert_array_equal(first_info["priorities"], [1.5, 2.5])
        np.testing.assert_array_equal(second_info["priorities"], [3.5])
        self.assertEqual((first_info["version"], second_info["version"]), (7, 7))


class NStepReplayTest(unittest.TestCase):
    def test_learners_match_precomputed_three_step_returns(self):
        from omnirl.algorithms.off_policy import ddpg, qr_dqn, rainbow, sac, td3, tqc

        discrete = (rainbow, qr_dqn)
        mlp = {"layer_type": "MLP", "mlp_hidden_dims": (8,)}
        actor_critic = {"actor": mlp, "critic": mlp}
        double = {"double_q": True}
        cases = [
            (rainbow, mlp, {}, False),
            (rainbow, mlp, double, False),
            (rainbow, {**mlp, "dueling": True}, double, False),
            (rainbow, mlp, double, True),
            (rainbow, {**mlp, "num_atoms": 51}, {}, False),
            (qr_dqn, mlp, {}, False),
        ]
        for agent in (ddpg, td3, sac, tqc):
            cases.append((agent, actor_critic, {}, False))

        states = np.arange(4, dtype=np.float32).reshape(4, 1)
        returns = np.array([2.75, 4.5, 5, 4], dtype=np.float32)
        future = np.array([[2, 3], [3, 4], [4, 0], [0, 0]], dtype=np.float32)
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        for agent, network, options, prioritized in cases:
            with (
                self.subTest(
                    agent=agent.__name__, network=network, per=prioritized, **options
                ),
                tempfile.TemporaryDirectory() as ckpt_dir,
                torch.random.fork_rng(devices=[]),
                patch.multiple(torch, **settings),
            ):
                spec = DISCRETE if agent in discrete else CONTINUOUS
                actions = np.arange(4) % 2 if agent in discrete else states / 4
                batch = {
                    "states": {"state": states},
                    "actions": {"action": actions},
                    "next_states": {"state": np.minimum(states + 3, 4)},
                    "terminals": np.array([False, True, True, True]),
                }
                if prioritized:
                    batch["weights"] = np.ones(4, dtype=np.float32)
                    batch["indices"] = np.arange(4)
                    batch["generations"] = np.ones(4, dtype=np.int64)

                learner_class = agent.Learner.__ray_metadata__.modified_class
                args = (SCALAR_OBS, spec, network, ckpt_dir)
                torch.manual_seed(47)
                reference = learner_class(*args, gamma=0.5**3, **options)
                expected = reference.learn({**batch, "rewards": returns})

                batch["rewards"] = np.arange(1, 5, dtype=np.float32)
                batch["future_rewards"] = future
                batch["n_steps"] = np.array([3, 3, 2, 1], dtype=np.int32)
                torch.manual_seed(47)
                learner = learner_class(*args, gamma=0.5, **options)
                torch.testing.assert_close(learner.learn(batch), expected)


class RecurrentReplayTestCase(unittest.TestCase):
    def setUp(self):
        states = np.array([[1, -3, -2], [-4, 0.5, 4]], dtype=np.float32)
        next_states = np.array([[8, -2, 3], [0.5, -7, 5]], dtype=np.float32)
        hidden = np.array([[[0.3, -0.7]], [[-0.5, 0.9]]], dtype=np.float32)
        actions = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
        self.states = {"state": torch.from_numpy(states).reshape(-1, 1)}
        self.next_states = {"state": torch.from_numpy(next_states).reshape(-1, 1)}
        self.batch = {
            "states": {"state": states[..., None]},
            "next_states": {"state": next_states[..., None]},
            "actions": {"action": actions},
            "rewards": np.array([[0, -1, 2], [1, 2, -1]], dtype=np.float32),
            "terminals": np.array([[False, False, False], [False, True, False]]),
            "dones": np.array([[True, False, False], [False, True, False]]),
            "initial_hidden_states": (hidden, -hidden),
        }

    def episode_outputs(self, network, successor=False):
        states = torch.from_numpy(self.batch["states"]["state"])
        next_states = torch.from_numpy(self.batch["next_states"]["state"])
        outputs = []
        for row, starts in enumerate(((0, 1, 1), (0, 0, 2))):
            for step, start in enumerate(starts):
                initial = None
                if start == 0:
                    initial = tuple(
                        torch.from_numpy(state[row : row + 1])
                        for state in self.batch["initial_hidden_states"]
                    )
                prefix = states[row : row + 1, start : step + 1]
                if successor:
                    following = next_states[row : row + 1, step : step + 1]
                    prefix = torch.cat((prefix, following), dim=1)
                values, _ = network({"state": prefix}, initial)
                outputs.append(values)
        return tree_map(lambda *steps: torch.cat(steps), *outputs)


class RecurrentDQNTest(RecurrentReplayTestCase):
    def make_learner(self, agent, network_options, **kwargs):
        learner_class = agent.Learner.__ray_metadata__.modified_class
        network = {"layer_type": "LSTM", "lstm_hidden_dim": 2, **network_options}
        thread_settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
            patch.multiple(torch, **thread_settings),
        ):
            # Double Q's greedy action depends on which network supplies the history.
            torch.manual_seed(947)
            options = dict(network_kwargs=network, ckpt_dir=ckpt_dir, **kwargs)
            learner = learner_class(SCALAR_OBS, DISCRETE, **options)
        with torch.no_grad():
            for parameter in learner.q_target.parameters():
                parameter.add_(0.8)
        return learner

    def check_update(self, learner, losses, priorities=None):
        from omnirl.algorithms.off_policy import rainbow

        batch = self.batch
        if priorities is not None:
            batch = batch.copy()
            batch["weights"] = np.array([1.0, 0.25], dtype=np.float32)
            batch["indices"] = np.array([0, 1])
            batch["generations"] = np.ones(2, dtype=np.int64)
            weights = torch.from_numpy(batch["weights"])
            losses = losses.view(2, 3) * weights[:, None]
        expected_loss = losses.mean()
        weight = learner.q_eval.layers.lstm.weight_hh_l0
        expected_gradient = torch.autograd.grad(expected_loss, weight)[0]
        old_weight = weight.detach().clone()
        target_weight = learner.q_target.layers.lstm.weight_hh_l0
        old_target = target_weight.detach().clone()

        result = learner.learn(batch)

        self.assertAlmostEqual(result["log"]["loss"], expected_loss.item(), places=6)
        self.assertEqual(result["trained_samples"], 6)
        self.assertEqual(result["version"], 1)
        torch.testing.assert_close(weight.grad, expected_gradient)
        self.assertFalse(torch.equal(weight, old_weight))
        torch.testing.assert_close(target_weight, old_target.lerp(weight, learner.tau))
        if priorities is None:
            self.assertEqual(result["memory"], {})
            return

        feedback = result["memory"]
        priorities = priorities.detach().numpy().reshape(2, 3)
        self.assertTrue((feedback["priorities"] >= 0).all())
        np.testing.assert_allclose(feedback["priorities"], priorities, atol=1e-6)
        memory_actor = rainbow.Memory["prioritized"]
        memory_class = memory_actor.__ray_metadata__.modified_class
        config = dict(max_size=6, collection_fragment_length=3)
        memory = memory_class(SCALAR_OBS, DISCRETE, **config)
        memory.add({**batch, "action": batch["actions"], "extra_data": {}})
        memory.on_learn([feedback])
        expected = priorities.max(axis=1) + 1e-6
        np.testing.assert_allclose(memory.priority_memory, expected)

    def check_c51(self, learner, current, following, rewards, discounts, prioritized):
        support = learner.q_eval.support
        atoms = rewards[:, None] + discounts[:, None] * support
        atoms = atoms.clamp(support[0], support[-1])
        distances = (atoms[..., None] - support).abs()
        weights = (1 - distances / (support[1] - support[0])).clamp_min(0)
        probabilities = following.softmax(dim=-1)
        targets = (probabilities[..., None] * weights).sum(dim=1)
        logs = current.log_softmax(dim=-1)
        losses = -(targets * logs).sum(dim=-1)
        priorities = None
        if prioritized:
            kl = torch.nn.functional.kl_div(logs, targets, reduction="none")
            priorities = kl.sum(dim=-1).clamp_min(0)
        self.check_update(learner, losses, priorities)

    def test_noisy_update_refreshes_both_networks_and_trains_scales(self):
        from omnirl.algorithms.off_policy import rainbow

        network = {"noisy_net": True, "sigma0": 0.3, "num_atoms": 5}
        learner = self.make_learner(rainbow, network, double_q=True)
        online = learner.q_eval.output
        target = learner.q_target.output
        self.assertAlmostEqual(online.weight_sigma[0, 0].item(), 0.3 / 2**0.5)

        weights = learner.get_weights()
        self.assertIn("output.weight_sigma", weights)
        self.assertNotIn("output.noise", weights)

        for _ in range(2):
            previous = online.noise.clone()
            previous_target = target.noise.clone()
            learner.learn(self.batch)

            self.assertFalse(torch.equal(previous, online.noise))
            self.assertFalse(torch.equal(previous_target, target.noise))
            self.assertFalse(torch.equal(online.noise, target.noise))
            self.assertGreater(online.weight_sigma.grad.abs().sum().item(), 0)
            self.assertGreater(online.bias_sigma.grad.abs().sum().item(), 0)

    def test_learn_matches_episode_prefixes_across_resets(self):
        from omnirl.algorithms.off_policy import rainbow

        batch = self.batch
        for double_q, dueling, prioritized in product((False, True), repeat=3):
            network = {"dueling": dueling}
            with self.subTest(double_q=double_q, prioritized=prioritized, **network):
                learner = self.make_learner(rainbow, network, double_q=double_q)
                with torch.no_grad():
                    next_values = self.episode_outputs(learner.q_target, successor=True)
                    next_actions = next_values.argmax(dim=-1)
                    if double_q:
                        online = self.episode_outputs(learner.q_eval, successor=True)
                        next_actions = online.argmax(dim=-1)
                    successors = next_values[torch.arange(6), next_actions]
                    terminals = torch.from_numpy(batch["terminals"].flatten())
                    rewards = torch.from_numpy(batch["rewards"].flatten())
                    successors = successors.masked_fill(terminals, 0)
                    targets = rewards + learner.gamma * successors

                predictions = self.episode_outputs(learner.q_eval)
                actions = batch["actions"]["action"].flatten()
                predictions = predictions[torch.arange(6), actions]
                losses = torch.nn.functional.smooth_l1_loss(
                    predictions, targets, reduction="none"
                )
                priorities = (targets - predictions).abs() if prioritized else None
                self.check_update(learner, losses, priorities)

    def test_n_step_targets_use_the_last_successor_in_each_window(self):
        from omnirl.algorithms.off_policy import rainbow

        self.batch["n_steps"] = np.array([[1, 2, 1], [2, 1, 1]], dtype=np.int32)
        future = [[[0], [2], [0]], [[2], [0], [0]]]
        self.batch["future_rewards"] = np.array(future, dtype=np.float32)
        self.batch["terminals"][1, 0] = True

        rows = torch.arange(6)
        endpoints = [0, 2, 2, 4, 4, 5]
        actions = self.batch["actions"]["action"].flatten()
        returns = torch.tensor([0.0, 0.0, 2.0, 2.0, 2.0, -1.0])
        discounts = torch.tensor([0.5, 0.25, 0.5, 0.0, 0.0, 0.5])
        flags = (False, True)
        for num_atoms, double_q, prioritized in product((1, 5), flags, flags):
            network = {"num_atoms": num_atoms, "v_min": -4, "v_max": 4}
            options = dict(gamma=0.5, double_q=double_q)
            with self.subTest(num_atoms=num_atoms, prioritized=prioritized, **options):
                learner = self.make_learner(rainbow, network, **options)
                current = self.episode_outputs(learner.q_eval)[rows, actions]
                with torch.no_grad():
                    target = self.episode_outputs(learner.q_target, successor=True)
                    selection = target
                    if double_q:
                        selection = self.episode_outputs(learner.q_eval, successor=True)
                    greedy = learner.q_eval.q_values(selection).argmax(dim=-1)
                    following = target[endpoints, greedy[endpoints]]

                if num_atoms == 1:
                    targets = returns + discounts * following
                    losses = torch.nn.functional.smooth_l1_loss(
                        current, targets, reduction="none"
                    )
                    priorities = (targets - current).abs() if prioritized else None
                    self.check_update(learner, losses, priorities)
                else:
                    self.check_c51(
                        learner, current, following, returns, discounts, prioritized
                    )

    def test_distributional_losses_match_episode_prefixes(self):
        from omnirl.algorithms.off_policy import qr_dqn, rainbow

        c51 = {"num_atoms": 5, "v_min": -2, "v_max": 2}
        support = torch.linspace(c51["v_min"], c51["v_max"], c51["num_atoms"])
        quantile_network = {"num_quantiles": 4}
        cases = [
            (qr_dqn, quantile_network, {}, False),
            (qr_dqn, quantile_network, {"double_q": True}, False),
        ]
        for double_q, dueling, prioritized in product((False, True), repeat=3):
            network = {**c51, "dueling": dueling}
            cases.append((rainbow, network, {"double_q": double_q}, prioritized))
        batch = self.batch
        rows = torch.arange(6)
        actions = batch["actions"]["action"].flatten()
        rewards = torch.from_numpy(batch["rewards"].flatten())
        terminals = torch.from_numpy(batch["terminals"].flatten())
        for agent, network, options, prioritized in cases:
            with self.subTest(network=network, prioritized=prioritized, **options):
                learner = self.make_learner(agent, network, **options)
                current = self.episode_outputs(learner.q_eval)[rows, actions]
                discounts = learner.gamma * (~terminals).float()
                with torch.no_grad():
                    following = self.episode_outputs(learner.q_target, successor=True)
                    selection = following
                    if options.get("double_q"):
                        selection = self.episode_outputs(learner.q_eval, successor=True)

                if agent is rainbow:
                    values = (selection.softmax(dim=-1) * support).sum(dim=-1)
                    distribution = following[rows, values.argmax(dim=-1)]
                    self.check_c51(
                        learner, current, distribution, rewards, discounts, prioritized
                    )
                else:
                    values = selection.mean(dim=-1)
                    quantiles = following[rows, values.argmax(dim=-1)]
                    targets = rewards[:, None] + discounts[:, None] * quantiles
                    errors = targets[:, None, :] - current[:, :, None]
                    huber = torch.nn.functional.smooth_l1_loss(
                        errors, torch.zeros_like(errors), reduction="none"
                    )
                    count = network["num_quantiles"]
                    taus = (torch.arange(count) + 0.5) / count
                    weights = (taus[:, None] - (errors < 0).float()).abs()
                    losses = (weights * huber).sum(dim=-1)
                    self.check_update(learner, losses)


class RecurrentActorCriticTestCase(RecurrentReplayTestCase):
    def make_learner(self, agent, action_spec=CONTINUOUS, **kwargs):
        network = {
            "actor": {"layer_type": "LSTM", "lstm_hidden_dim": 2},
            "critic": {"layer_type": "MLP", "mlp_hidden_dims": [4]},
        }
        thread_settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        learner_class = agent.Learner.__ray_metadata__.modified_class
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
            patch.multiple(torch, **thread_settings),
        ):
            torch.manual_seed(37)
            kwargs.setdefault("network_kwargs", network)
            kwargs.setdefault("ckpt_dir", ckpt_dir)
            return learner_class(SCALAR_OBS, action_spec, **kwargs)


class RecurrentIMPALATest(RecurrentActorCriticTestCase):
    def test_single_step_bootstraps_truncation_but_not_termination(self):
        from omnirl.algorithms.off_policy import impala

        learner = self.make_learner(impala, DISCRETE, gamma=0.5)
        with torch.no_grad():
            for parameter in learner.actor.parameters():
                parameter.zero_()
            learner.critic.output.weight.zero_()
            learner.critic.output.bias.fill_(2.0)

        batch = tree_map(lambda values: values[:, :1], self.batch)
        batch["rewards"] = np.full((2, 1), 2.0, dtype=np.float32)
        batch["log_probs"] = np.full((2, 1), -np.log(2), dtype=np.float32)
        batch["dones"] = np.ones((2, 1), dtype=np.bool_)
        batch["terminals"] = np.array([[False], [True]])
        result = learner.learn(batch)

        # With V = 2, the truncated and terminal targets are 3 and 2.
        self.assertEqual(result["trained_samples"], 2)
        self.assertAlmostEqual(result["log"]["actor_loss"], np.log(2) / 2)
        self.assertAlmostEqual(result["log"]["critic_loss"], 0.5)


class RecurrentDDPGTest(RecurrentActorCriticTestCase):
    def test_shared_encoder_gradient_sources(self):
        from omnirl.algorithms.off_policy import ddpg

        encoders = {"layer_type": "LSTM", "lstm_hidden_dim": 2}
        head = {"layer_type": "MLP", "mlp_hidden_dims": [8]}
        network = {"encoders": encoders, "actor": head, "critic": head}
        action = {**CONTINUOUS["action"], "low": -1.0, "high": 1.0}
        args = SCALAR_OBS, {"action": action}, network
        batch = self.batch
        batch["actions"] = {"action": batch["states"]["state"] / 5}
        learner_class = ddpg.Learner.__ray_metadata__.modified_class
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        gradients = {}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
            patch.multiple(torch, **settings),
        ):
            options = dict(ckpt_dir=ckpt_dir, actor_lr=0.001, critic_lr=0.002, tau=0.25)
            for source in ("actor", "critic", "both"):
                torch.manual_seed(37)
                learner = learner_class(*args, encoder_grad=source, **options)
                weight = learner.encoder.fusion.lstm.weight_ih_l0
                initial = weight.detach().clone()
                learner.learn(batch)
                gradients[source] = weight.grad
                self.assertGreater(weight.grad.norm().item(), 0)
                optimizer = learner.encoder_optimizer
                self.assertEqual(optimizer.state[weight]["step"], 1)
                lr = 0.001 if source == "actor" else 0.002
                self.assertEqual(optimizer.param_groups[0]["lr"], lr)
                target = learner.target_encoder.fusion.lstm.weight_ih_l0
                torch.testing.assert_close(target, initial.lerp(weight, learner.tau))

            expected = gradients["actor"] + gradients["critic"]
            torch.testing.assert_close(gradients["both"], expected)

            learner.save_checkpoint()
            restored = learner_class(*args, **options)
            checkpoint = restored.load_checkpoint()
            encoders = ("encoder", "target_encoder", "encoder_optimizer")
            critics = ("critic", "target_critic", "critic_optimizer")
            for name in encoders + critics:
                expected = getattr(learner, name).state_dict()
                actual = getattr(restored, name).state_dict()
                torch.testing.assert_close(actual, expected)

            policy = ddpg.Policy(*args)
            policy.set_weights(**checkpoint)
            inputs = tree_map(lambda values: values[:, 0], batch["states"])
            chosen = policy.choose_action(inputs)
            with torch.no_grad():
                encoded, hidden = learner.encoder(tree_map(torch.from_numpy, inputs))
                expected = learner.actor(encoded)["action"]
            torch.testing.assert_close(chosen["hidden_states"], hidden)
            np.testing.assert_allclose(chosen["env_action"]["action"], expected.numpy())

    @torch.no_grad()
    def test_target_actor_history_uses_target_encoder(self):
        from omnirl.algorithms.off_policy import ddpg

        head = {"layer_type": "MLP", "mlp_hidden_dims": [4]}
        actor = {"layer_type": "LSTM", "lstm_hidden_dim": 2}
        network = {"encoders": head, "actor": actor, "critic": head}
        learner = self.make_learner(ddpg, network_kwargs=network)
        states = tree_map(torch.from_numpy, self.batch["states"])
        next_states = tree_map(torch.from_numpy, self.batch["next_states"])
        dones = torch.from_numpy(self.batch["dones"])
        args = states, next_states, dones, self.batch["initial_hidden_states"]

        actions, targets, *_ = learner._sequence_actions(*args)
        learner.encoder.fusion[0].bias.add_(1.0)
        updated, new_targets, *_ = learner._sequence_actions(*args)
        self.assertFalse(torch.equal(actions["action"], updated["action"]))
        torch.testing.assert_close(targets, new_targets)

    def test_replay_update_matches_episode_prefixes(self):
        from omnirl.algorithms.off_policy import ddpg

        critic_lr = 0.03
        learner = self.make_learner(ddpg, critic_lr=critic_lr)
        with torch.no_grad():
            for target in (learner.target_actor, learner.target_critic):
                for parameter in target.parameters():
                    parameter.add_(0.3)

        batch = self.batch
        actions = batch["states"]["state"] / 5
        replay_options = dict(batch_size=6, max_size=6, collection_fragment_length=3)
        memory_class = ddpg.Memory["uniform"].__ray_metadata__.modified_class
        memory = memory_class(SCALAR_OBS, CONTINUOUS, **replay_options)
        memory.add({**batch, "action": {"action": actions}, "extra_data": {}})
        states = self.states
        next_states = self.next_states
        rewards = torch.from_numpy(batch["rewards"]).flatten()
        terminals = torch.from_numpy(batch["terminals"]).flatten()
        with torch.no_grad():
            following = self.episode_outputs(learner.target_actor, successor=True)
            next_q = learner.target_critic(next_states, action=following).flatten()
            targets = rewards + learner.gamma * next_q.masked_fill(terminals, 0)

        reference_critic = copy.deepcopy(learner.critic)
        optimizer = torch.optim.Adam(reference_critic.parameters(), lr=critic_lr)
        replay_actions = {"action": torch.from_numpy(actions).flatten(0, 1)}
        predicted = reference_critic(states, action=replay_actions).flatten()
        critic_loss = torch.nn.functional.mse_loss(predicted, targets)
        critic_loss.backward()
        optimizer.step()
        policy_actions = self.episode_outputs(learner.actor)
        actor_loss = -reference_critic(states, action=policy_actions).mean()
        actor_weight = learner.actor.layers.lstm.weight_hh_l0
        actor_gradient = torch.autograd.grad(actor_loss, actor_weight)[0]
        critic_gradient = reference_critic.layers[0].weight.grad
        self.assertGreater(actor_gradient.norm().item(), 0)
        self.assertGreater(critic_gradient.norm().item(), 0)

        result = learner.learn(memory.get_batch(0, 1))

        self.assertEqual(result["trained_samples"], targets.numel())
        self.assertEqual(result["version"], 1)
        log = result["log"]
        np.testing.assert_allclose(log["critic_loss"], critic_loss.item(), rtol=1e-6)
        np.testing.assert_allclose(log["actor_loss"], actor_loss.item(), rtol=1e-6)
        critic_weight = learner.critic.layers[0].weight
        torch.testing.assert_close(critic_weight.grad, critic_gradient)
        torch.testing.assert_close(actor_weight.grad, actor_gradient)


class RecurrentTD3Test(RecurrentActorCriticTestCase):
    def test_delayed_actor_update_and_checkpoint(self):
        from omnirl.algorithms.off_policy import td3

        obs_spec = {**SCALAR_OBS, "speed": SCALAR_OBS["state"]}
        bounds = {"low": -1.0, "high": 1.0}
        action_spec = {
            "turn": {**CONTINUOUS["action"], **bounds},
            "thrust": {**CONTINUOUS_PAIR["action"], **bounds},
        }
        fields = {"state": None, "speed": None}
        actor = {**fields, "layer_type": "LSTM", "lstm_hidden_dim": 2}
        critic = {**fields, "layer_type": "MLP", "mlp_hidden_dims": [4]}
        head = {"layer_type": "MLP", "mlp_hidden_dims": [8]}
        network = {
            "actor": {**head, "encoders": actor},
            "critic": {**head, "encoders": critic},
        }
        batch = self.batch
        for key in ("states", "next_states"):
            batch[key]["speed"] = batch[key]["state"] / 2
        turn = batch["states"]["state"] / 5
        thrust = np.concatenate((turn, -turn), axis=2)
        batch["actions"] = {"thrust": thrust, "turn": turn}
        learner_class = td3.Learner.__ray_metadata__.modified_class
        thread_settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
            patch.multiple(torch, **thread_settings),
        ):
            torch.manual_seed(37)
            options = dict(ckpt_dir=ckpt_dir, tau=0.25)
            learner = learner_class(obs_spec, action_spec, network, **options)
            weight = learner.actor.encoder.fusion.lstm.weight_ih_l0
            initial = weight.detach().clone()
            learner.learn(batch)
            torch.testing.assert_close(weight, initial)
            self.assertFalse(learner.actor_optimizer.state)
            learner.learn(batch)
            self.assertFalse(torch.equal(weight, initial))
            target = learner.target_actor.encoder.fusion.lstm.weight_ih_l0
            torch.testing.assert_close(target, initial.lerp(weight, learner.tau))

            learner.save_checkpoint()
            restored = learner_class(obs_spec, action_spec, network, **options)
            checkpoint = restored.load_checkpoint()
            self.assertEqual(checkpoint["version"], 2)
            torch.testing.assert_close(checkpoint["weights"], learner.get_weights())
            for name in ("actor", "critic_1", "critic_2"):
                for key in (name, f"target_{name}", f"{name}_optimizer"):
                    expected = getattr(learner, key).state_dict()
                    actual = getattr(restored, key).state_dict()
                    torch.testing.assert_close(actual, expected)

            policy = td3.Policy(obs_spec, action_spec, network)
            policy.set_weights(**checkpoint)
            inputs = tree_map(lambda values: values[:, 0], batch["states"])
            chosen = policy.choose_action(inputs)
            with torch.no_grad():
                states = tree_map(torch.from_numpy, inputs)
                expected, hidden = learner.actor(states)
            torch.testing.assert_close(chosen["hidden_states"], hidden)
            for name, value in expected.items():
                np.testing.assert_allclose(chosen["env_action"][name], value.numpy())

    def test_smoothed_twin_targets_and_delayed_updates(self):
        from omnirl.algorithms.off_policy import td3

        learner = self.make_learner(td3, tau=0.25, delay_time=2)
        batch = self.batch
        batch["actions"] = {"action": batch["states"]["state"] / 5}
        states = self.states
        next_states = self.next_states
        actions = {"action": torch.from_numpy(batch["actions"]["action"]).flatten(0, 1)}
        rewards = torch.from_numpy(batch["rewards"]).flatten()
        terminals = torch.from_numpy(batch["terminals"]).flatten()
        draws = torch.tensor([4.0, -4.0, 0.4, -0.5, 0.3, 3.0])[:, None]
        with torch.no_grad():
            # Exercise action clipping and make both critics supply target values.
            learner.target_actor.heads["action"].bias.add_(0.9)
            learner.target_critic_2.output.bias.sub_(0.6)
            following = self.episode_outputs(learner.target_actor, successor=True)
            clip = learner.noise_clip
            noise = (learner.policy_noise * draws).clamp(-clip, clip)
            smoothed = {"action": (following["action"] + noise).clamp(-1, 1)}
            q1 = learner.target_critic_1(next_states, action=smoothed).flatten()
            q2 = learner.target_critic_2(next_states, action=smoothed).flatten()
            targets = rewards + learner.gamma * q1.minimum(q2).masked_fill(terminals, 0)

        online = (learner.actor, learner.critic_1, learner.critic_2)
        target_nets = (
            learner.target_actor,
            learner.target_critic_1,
            learner.target_critic_2,
        )
        vector = torch.nn.utils.parameters_to_vector
        before = [vector(net.parameters()).detach() for net in target_nets]
        reference_actor = copy.deepcopy(learner.actor)
        original_actor = vector(reference_actor.parameters()).detach()
        for version in (1, 2):
            with torch.no_grad():
                predicted = [
                    net(states, action=actions).flatten() for net in online[1:]
                ]
                errors = torch.stack(predicted) - targets
                critic_loss = errors.square().mean().item()
            forward = Mock(wraps=learner.actor.forward)
            with (
                patch.object(torch, "randn_like", side_effect=draws.reshape_as),
                patch.object(learner.actor, "forward", forward),
            ):
                result = learner.learn(batch)

            self.assertEqual(result["trained_samples"], rewards.numel())
            self.assertEqual(result["version"], version)
            log = result["log"]
            np.testing.assert_allclose(log["critic_loss"], critic_loss, rtol=1e-6)
            actor_weights = vector(learner.actor.parameters())
            if version == 1:
                forward.assert_not_called()
                self.assertEqual(log["actor_loss"], 0)
                torch.testing.assert_close(actor_weights, original_actor)
            else:
                self.assertEqual(forward.call_count, batch["states"]["state"].shape[1])
                self.assertFalse(torch.equal(actor_weights, original_actor))
            tau = 0 if version == 1 else learner.tau
            for initial, source, target in zip(before, online, target_nets):
                expected = initial.lerp(vector(source.parameters()), tau)
                torch.testing.assert_close(vector(target.parameters()), expected)

        policy_actions = self.episode_outputs(reference_actor)
        actor_loss = -learner.critic_1(states, action=policy_actions).mean()
        weight = reference_actor.layers.lstm.weight_hh_l0
        gradient = torch.autograd.grad(actor_loss, weight)[0]
        self.assertGreater(gradient.norm().item(), 0)
        np.testing.assert_allclose(log["actor_loss"], actor_loss.item(), rtol=1e-6)
        actor_weight = learner.actor.layers.lstm.weight_hh_l0
        torch.testing.assert_close(actor_weight.grad, gradient)


class HybridSACTest(unittest.TestCase):
    def test_joint_action_order_and_soft_value(self):
        from omnirl.algorithms.off_policy import sac

        learner_class = sac.Learner.__ray_metadata__.modified_class
        action_spec = {
            "gear": DISCRETE["action"],
            "force": CONTINUOUS["action"],
            "mode": {**DISCRETE["action"], "n": 3},
        }
        mlp = {"layer_type": "MLP", "mlp_hidden_dims": [4]}
        network = {"actor": mlp, "critic": mlp}
        alpha = {"mode": 0.125, "force": 0.5, "gear": 0.25}
        targets = {"mode": 0.6, "force": -1.5, "gear": 0.65}
        thread_settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
            patch.multiple(torch, **thread_settings),
        ):
            options = dict(ckpt_dir=ckpt_dir, gamma=1.0, critic_lr=0.0)
            options.update(alpha=alpha, target_entropy=targets)
            learner = learner_class(SCALAR_OBS, action_spec, network, **options)

        temperatures = torch.tensor([0.25, 0.5, 0.125])
        target = torch.tensor([0.65, -1.5, 0.6])
        torch.testing.assert_close(learner.log_alpha.exp(), temperatures)
        torch.testing.assert_close(learner.target_entropy, target)

        gear = torch.tensor([[0.25, 0.75]]).log().requires_grad_()
        mode = torch.tensor([[0.2, 0.3, 0.5]]).log().requires_grad_()
        mean = torch.tensor([[0.4]], requires_grad=True)
        output = {
            "gear": {"logits": gear},
            "force": {"mean": mean, "log_std": torch.zeros_like(mean)},
            "mode": {"logits": mode},
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(53)
            actions, weights, logs = learner._sample_actions(output, True)

        joint = torch.tensor([[0.05, 0.075, 0.125, 0.15, 0.225, 0.375]])
        force = actions["force"]
        self.assertTrue(force.requires_grad)
        normal = torch.distributions.Normal(mean, 1.0)
        log_force = normal.log_prob(force.atanh()) - (1 - force.square() + 1e-6).log()
        log_gear = (gear.exp() * gear).sum()
        log_mode = (mode.exp() * mode).sum()
        expected_logs = torch.stack([log_gear, log_force.squeeze(), log_mode])
        torch.testing.assert_close(weights, joint)
        torch.testing.assert_close(logs, expected_logs[None, :])

        q1 = torch.arange(6, dtype=torch.float32).unsqueeze(0)
        q2 = 5 - q1
        with torch.no_grad():
            for critic in (learner.critic_1, learner.target_critic_1):
                critic.output.weight.zero_()
                critic.output.bias.copy_(q1[0])
            for critic in (learner.critic_2, learner.target_critic_2):
                critic.output.weight.zero_()
                critic.output.bias.copy_(q2[0])

        expected = (joint * q1.minimum(q2)).sum() - temperatures @ expected_logs
        # Gear 1 and mode 0 select index 3. Offset the soft value for a target of 3.
        batch = {
            "states": {"state": [[0.0]]},
            "next_states": {"state": [[0.0]]},
            "actions": {"gear": [1], "force": force.detach().numpy(), "mode": [0]},
            "rewards": [3.0 - expected.item()],
            "terminals": [False],
        }
        samples = actions, weights, logs
        with patch.object(learner, "_sample_actions", return_value=samples):
            result = learner.learn(batch)

        value = -torch.tensor(result["log"]["actor_loss"])
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(learner.log_alpha.grad, -expected_logs - target)
        updated = learner.log_alpha.exp()
        self.assertGreater(updated[0], temperatures[0])
        self.assertLess(updated[2], temperatures[2])
        for parameter in (gear, mode, mean):
            self.assertGreater(parameter.grad.norm().item(), 0)
        self.assertEqual(2 * result["log"]["critic_loss"], 1.0)
        expected_grad = torch.zeros(6)
        expected_grad[3] = -2.0
        torch.testing.assert_close(learner.critic_2.output.bias.grad, expected_grad)


class RecurrentSACTest(RecurrentActorCriticTestCase):
    def test_checkpoint_resumes_twin_critics(self):
        """Restore both critics, their targets and independent optimizer states."""
        from omnirl.algorithms.off_policy import sac

        self.batch["actions"] = {"action": self.batch["states"]["state"] / 5}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
        ):
            learner = self.make_learner(sac, ckpt_dir=ckpt_dir)
            learner.learn(self.batch)
            learner.save_checkpoint()
            restored = self.make_learner(sac, ckpt_dir=ckpt_dir)
            restored.load_checkpoint()

            for name in ("critic_1", "critic_2"):
                for key in (name, f"target_{name}", f"{name}_optimizer"):
                    expected = getattr(learner, key).state_dict()
                    actual = getattr(restored, key).state_dict()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_default_field_temperatures(self):
        from omnirl.algorithms.off_policy import sac

        spec = {"gear": DISCRETE["action"], "move": CONTINUOUS_PAIR["action"]}
        learner = self.make_learner(sac, spec)
        params = learner.alpha_optimizer.param_groups[0]["params"]
        self.assertIs(params[0], learner.log_alpha)
        torch.testing.assert_close(learner.log_alpha.exp(), torch.tensor([0.1, 0.1]))
        expected = [0.6 * np.log(2), -2.0]
        np.testing.assert_allclose(learner.target_entropy, expected)

    def policy_terms(self, actor, successor=False):
        output = self.episode_outputs(actor, successor)["action"]
        if "mean" in output:
            mean, log_std = output["mean"], output["log_std"]
            dist = torch.distributions.Normal(mean, log_std.exp())
            sample = dist.sample() if successor else dist.rsample()
            action = sample.tanh()
            correction = (1 - action.square() + 1e-6).log()
            log_probs = (dist.log_prob(sample) - correction).sum(-1, keepdim=True)
            return {"action": action}, 1, log_probs
        log_probs = output["logits"].log_softmax(dim=-1)
        return None, log_probs.exp(), log_probs

    @staticmethod
    def policy_expectations(critics, states, policy):
        action, weights, log_probs = policy
        q1, q2 = (critic(states, action=action) for critic in critics)
        return (weights * q1.minimum(q2)).sum(-1), (weights * log_probs).sum(-1)

    def test_losses_and_gradients_match_episode_prefixes(self):
        from omnirl.algorithms.off_policy import sac

        states = self.states
        next_states = self.next_states
        rewards = torch.from_numpy(self.batch["rewards"]).flatten()
        terminals = torch.from_numpy(self.batch["terminals"]).flatten()
        for continuous in (True, False):
            with self.subTest(continuous=continuous), torch.random.fork_rng(devices=[]):
                spec = CONTINUOUS_PAIR if continuous else DISCRETE
                learner = self.make_learner(sac, action_spec=spec)
                actor = copy.deepcopy(learner.actor)
                log_alpha = learner.log_alpha.detach().clone()
                alpha = log_alpha.exp()
                critics = (learner.critic_1, learner.critic_2)
                targets = (learner.target_critic_1, learner.target_critic_2)
                batch = self.batch.copy()
                if continuous:
                    features = batch["states"]["state"] / 5
                    pair = np.concatenate((features, -features), axis=-1)
                    batch["actions"] = {"action": pair}
                actions = torch.from_numpy(batch["actions"]["action"]).flatten(0, 1)
                torch.manual_seed(53)
                with torch.no_grad():
                    for target in targets:
                        for parameter in target.parameters():
                            parameter.add_(0.3)
                    following = self.policy_terms(actor, successor=True)
                    next_q, next_log = self.policy_expectations(
                        targets, next_states, following
                    )
                    soft_value = (next_q - alpha * next_log).masked_fill(terminals, 0)
                    expected = rewards + learner.gamma * soft_value
                    if continuous:
                        inputs = {"action": actions}
                        predicted = [
                            net(states, action=inputs).flatten() for net in critics
                        ]
                    else:
                        rows = torch.arange(len(actions))
                        predicted = [net(states)[rows, actions] for net in critics]
                    critic_loss = (torch.stack(predicted) - expected).square().mean()
                policy = self.policy_terms(actor)
                torch.manual_seed(53)
                result = learner.learn(batch)

                q, log_probs = self.policy_expectations(critics, states, policy)
                actor_loss = (alpha * log_probs - q).mean()
                temp_loss = -log_alpha * (log_probs.mean() + learner.target_entropy)
                weight = actor.layers.lstm.weight_hh_l0
                gradient = torch.autograd.grad(actor_loss, weight)[0]
                self.assertGreater(gradient.norm().item(), 0)
                actor_weight = learner.actor.layers.lstm.weight_hh_l0
                torch.testing.assert_close(actor_weight.grad, gradient)
                losses = {
                    "critic_loss": critic_loss,
                    "actor_loss": actor_loss,
                    "temp_loss": temp_loss,
                }
                for name, loss in losses.items():
                    actual = result["log"][name]
                    np.testing.assert_allclose(actual, loss.item(), rtol=1e-5)
                self.assertEqual(result["trained_samples"], rewards.numel())


class RecurrentTQCTest(RecurrentActorCriticTestCase):
    def test_checkpoint_resumes_ensemble_and_temperature(self):
        """Match an uninterrupted update after restoring all trainable components."""
        from omnirl.algorithms.off_policy import tqc

        self.batch["actions"] = {"action": self.batch["states"]["state"] / 5}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            torch.random.fork_rng(devices=[]),
        ):
            options = dict(ckpt_dir=ckpt_dir, num_critics=2, num_quantiles=4)
            learner = self.make_learner(tqc, **options)
            learner.learn(self.batch)
            learner.save_checkpoint()
            restored = self.make_learner(tqc, **options)
            checkpoint = restored.load_checkpoint()
            self.assertEqual(checkpoint["version"], 1)
            torch.testing.assert_close(checkpoint["weights"], learner.get_weights())

            with torch.random.fork_rng(devices=[]):
                expected = learner.learn(self.batch)
            torch.testing.assert_close(restored.learn(self.batch), expected)
            torch.testing.assert_close(restored.log_alpha, learner.log_alpha)
            for name in ("actor", "critics", "target_critics"):
                actual_state = getattr(restored, name).state_dict()
                expected_state = getattr(learner, name).state_dict()
                torch.testing.assert_close(actual_state, expected_state)

    def sample_actions(self, actor, successor=False):
        output = self.episode_outputs(actor, successor)
        actions = {}
        logs = []
        for name, params in output.items():
            mean, log_std = params["mean"], params["log_std"]
            dist = torch.distributions.Normal(mean, log_std.exp())
            sample = dist.sample() if successor else dist.rsample()
            actions[name] = sample.tanh()
            correction = (1 - actions[name].square() + 1e-6).log()
            logs.append((dist.log_prob(sample) - correction).sum(-1))
        return actions, torch.stack(logs, dim=1)

    def test_sequence_quantile_targets_and_policy_gradient(self):
        from omnirl.algorithms.off_policy import tqc

        learner = self.make_learner(tqc, num_critics=2, num_quantiles=3, drop_per_net=1)
        self.batch["actions"] = {"action": self.batch["states"]["state"] / 5}
        self.check_update(learner)

    def test_multiple_continuous_fields(self):
        from omnirl.algorithms.off_policy import tqc

        spec = {"turn": CONTINUOUS["action"], "thrust": CONTINUOUS_PAIR["action"]}
        alpha = {"thrust": 0.5, "turn": 0.25}
        options = dict(num_critics=2, num_quantiles=3, drop_per_net=1)
        learner = self.make_learner(tqc, spec, alpha=alpha, **options)
        torch.testing.assert_close(learner.log_alpha.exp(), torch.tensor([0.25, 0.5]))
        torch.testing.assert_close(learner.target_entropy, torch.tensor([-1.0, -2.0]))
        turn = self.batch["states"]["state"] / 5
        thrust = np.concatenate((turn, -turn), axis=2)
        self.batch["actions"] = {"turn": turn, "thrust": thrust}
        self.check_update(learner)

    def check_update(self, learner):
        states = self.states
        next_states = self.next_states
        rewards = torch.from_numpy(self.batch["rewards"]).reshape(-1, 1)
        terminals = torch.from_numpy(self.batch["terminals"]).reshape(-1, 1)
        actor = copy.deepcopy(learner.actor)
        log_alpha = learner.log_alpha.detach().clone()
        alpha = log_alpha.exp()[:, None]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(53)
            with torch.no_grad():
                # The two largest quantiles can both come from the same critic.
                learner.target_critics[0].output.bias.add_(2.0)
                next_actions, next_logs = self.sample_actions(actor, successor=True)
                critics = learner.target_critics
                quantiles = [
                    net(next_states, action=next_actions).squeeze(1) for net in critics
                ]
                kept = torch.cat(quantiles, dim=1).topk(4, largest=False).values
                following = kept - next_logs @ alpha
                targets = rewards + learner.gamma * following.masked_fill(terminals, 0)
            current_actions, logs = self.sample_actions(actor)
            torch.manual_seed(53)
            loss = Mock(wraps=learner._quantile_huber_loss)
            with patch.object(learner, "_quantile_huber_loss", loss):
                result = learner.learn(self.batch)

        self.assertEqual(result["trained_samples"], rewards.numel())
        self.assertEqual(loss.call_count, learner.num_critics)
        for loss_call in loss.call_args_list:
            torch.testing.assert_close(loss_call.args[1], targets)
        current = [
            net(states, action=current_actions).squeeze(1) for net in learner.critics
        ]
        mean_q = torch.cat(current, dim=1).mean(dim=1, keepdim=True)
        actor_loss = (logs @ alpha - mean_q).mean()
        temp_grad = -logs.detach().mean(dim=0) - learner.target_entropy
        temp_loss = log_alpha @ temp_grad
        torch.testing.assert_close(learner.log_alpha.grad, temp_grad)
        weight = actor.layers.lstm.weight_hh_l0
        gradient = torch.autograd.grad(actor_loss, weight)[0]
        self.assertGreater(gradient.norm().item(), 0)
        actor_weight = learner.actor.layers.lstm.weight_hh_l0
        torch.testing.assert_close(actor_weight.grad, gradient)
        log = result["log"]
        np.testing.assert_allclose(log["actor_loss"], actor_loss.item(), rtol=1e-5)
        np.testing.assert_allclose(log["temp_loss"], temp_loss.item(), rtol=1e-5)


class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ray.init(num_cpus=8, include_dashboard=False, log_to_driver=False)

    @classmethod
    def tearDownClass(cls):
        ray.shutdown()

    def test_weight_store(self):
        weights = {"weight": torch.tensor([1.0])}
        weights_ref = ray.put(weights)
        store = WeightStore.remote([weights_ref], 0)
        self.addCleanup(ray.kill, store)

        initial_result = ray.get(store.get.remote(-1))
        self.assertEqual(initial_result["weights_ref"], weights_ref)
        self.assertIsNone(ray.get(store.get.remote(0))["weights_ref"])
        del weights_ref

        updated_ref = ray.put({"weight": torch.tensor([2.0])})
        waiters = [store.wait_for_update.remote(0) for _ in range(2)]
        ray.get(store.set.remote([updated_ref], 1))
        ray.get(waiters, timeout=10)

        # A delayed publication must not replace the newer policy.
        ray.get(store.set.remote([initial_result["weights_ref"]], 0))
        results = ray.get([store.get.remote(0) for _ in range(2)])
        for result in results:
            self.assertEqual(result["version"], 1)
            self.assertIsInstance(result["weights_ref"], ray.ObjectRef)
            self.assertEqual(result["weights_ref"], updated_ref)
            weights = ray.get(result["weights_ref"])
            self.assertEqual(weights["weight"].item(), 2.0)
        self.assertIsNone(ray.get(store.get.remote(1))["weights_ref"])
        initial_weights = ray.get(initial_result["weights_ref"])
        self.assertEqual(initial_weights["weight"].item(), 1.0)

    def test_sampler_sync_weights(self):
        weights = {"weight": torch.tensor([2.0])}
        weights_ref = ray.put(weights)
        store = WeightStore.remote([weights_ref], 1)
        self.addCleanup(ray.kill, store)
        sampler_class = Sampler.__ray_metadata__.modified_class
        sampler = sampler_class.__new__(sampler_class)
        sampler.policy = Mock()
        sampler.pending_weights = None
        sampler.version = -1

        with ThreadPoolExecutor(max_workers=1) as executor:
            sampler.pending_weights = sampler._sync_weights(store, executor)
            sampler.pending_weights.result(timeout=10)
            sampler.pending_weights = sampler._sync_weights(store, executor)

        sampler.policy.set_weights.assert_called_once()
        loaded_weights, version = sampler.policy.set_weights.call_args.args
        torch.testing.assert_close(loaded_weights["weight"], weights["weight"])
        self.assertEqual(version, 1)
        self.assertEqual(sampler.version, 1)

    def test_weight_publish_interval_with_prefetch(self):
        runner = Runner.__new__(Runner)
        runner.learner = Mock()
        runner.learners = [runner.learner]
        memory = Mock()
        memory.ready.remote.return_value = ray.put(True)
        runner.memories = [memory]
        runner.weight_store = Mock()
        runner.weight_publish_interval = 3
        runner.prefetch_depth = 4
        runner.max_updates = 8

        for start, expected in ((0, [1, 3, 6, 8]), (4, [6, 8])):
            with self.subTest(start=start):
                runner.learner.reset_mock()
                runner.weight_store.reset_mock()
                memory.reset_mock()
                runner.version = start
                runner.trained_samples = 0
                runner.inflight_updates = deque()
                learn = runner.learner.learn_from_batches.remote
                learn.side_effect = [
                    ray.put(dict(version=v, memory=[{}], log={}, trained_samples=1))
                    for v in range(start + 1, runner.max_updates + 1)
                ]
                export = runner.learner.get_weights.remote
                export.side_effect = lambda: ray.put(start + learn.call_count)

                while runner.version < runner.max_updates:
                    runner._train_one_step()

                self.assertEqual(export.call_count, len(expected))
                calls = runner.weight_store.set.remote.call_args_list
                self.assertEqual([call.args[1] for call in calls], expected)
                weights = ray.get([call.args[0][0] for call in calls])
                self.assertEqual(weights, expected)
                updates = runner.max_updates - start
                self.assertEqual(memory.on_learn.remote.call_count, updates)

    def test_sampler_prefetch_weights(self):
        sampler_class = Sampler.__ray_metadata__.modified_class
        sampler = sampler_class.__new__(sampler_class)
        sampler.policy = Mock()
        sampler.pending_weights = None
        sampler.version = -1
        sampler._fetch_weights = Mock(return_value=({"weight": 1}, 0))
        store, executor = Mock(), Mock()

        sampler.pending_weights = sampler._sync_weights(store, executor)
        pending = sampler.pending_weights
        sampler.policy.set_weights.assert_called_once_with({"weight": 1}, 0)
        executor.submit.assert_called_once_with(sampler._fetch_weights, store, 0)

        pending.done.return_value = False
        self.assertIs(sampler._sync_weights(store, executor), pending)
        pending.result.assert_not_called()
        executor.submit.assert_called_once()
        self.assertEqual(sampler.version, 0)

        pending.done.return_value = True
        pending.result.return_value = ({"weight": 2}, 3)
        next_pending = Mock()
        next_pending.done.return_value = False
        executor.submit.return_value = next_pending
        sampler.pending_weights = sampler._sync_weights(store, executor)
        self.assertIs(sampler._sync_weights(store, executor), next_pending)
        pending.result.assert_called_once_with()
        sampler.policy.set_weights.assert_called_with({"weight": 2}, 3)
        self.assertEqual(sampler.policy.set_weights.call_count, 2)
        self.assertEqual(sampler.version, 3)
        executor.submit.assert_called_with(sampler._fetch_weights, store, 3)
        self.assertEqual(executor.submit.call_count, 2)

    def test_checkpoint_weight_store(self):
        weights = {"weight": torch.tensor([3.0])}
        checkpoint_result = {"version": 7, "weights": weights}
        learner = Mock()
        learner.load_checkpoint.remote.return_value = ray.put(checkpoint_result)
        initial_ref = ray.put({"weight": torch.tensor([1.0])})
        runner = Runner.__new__(Runner)
        runner.load_checkpoint = True
        runner.learners = [learner]
        runner.log = Mock()
        runner.weight_store = WeightStore.remote([initial_ref], 0)
        self.addCleanup(ray.kill, runner.weight_store)

        with tempfile.NamedTemporaryFile() as checkpoint:
            runner.ckpt_path = checkpoint.name
            runner._load_checkpoint()
            initial = ray.get(runner.weight_store.get.remote(0))
            self.assertEqual(initial["version"], 7)

            # Explicit restores may select an earlier version than the current one.
            ray.get(runner.weight_store.set.remote([initial_ref], 11))
            runner._load_checkpoint()

        result = ray.get(runner.weight_store.get.remote(0))
        self.assertEqual(runner.version, 7)
        self.assertEqual(result["version"], 7)
        self.assertIsInstance(result["weights_ref"], ray.ObjectRef)
        restored_weights = ray.get(result["weights_ref"])
        torch.testing.assert_close(restored_weights["weight"], weights["weight"])

    def test_evaluation_metrics(self):
        runner = Runner.__new__(Runner)
        runner.stop_event = threading.Event()
        runner.eval_version = -1
        runner.latest_eval_info = {}
        weights_ref = ray.put({"weight": torch.tensor([1.0])})
        runner.weight_store = WeightStore.remote([weights_ref], 0)
        first_metrics = {
            "return_mean": 2.0,
            "return_std": 1.0,
            "return_max": 3.0,
            "return_min": 1.0,
        }
        second_metrics = {
            "return_mean": 5.0,
            "return_std": 0.0,
            "return_max": 5.0,
            "return_min": 5.0,
        }
        first_evaluator = MetricEvaluator.remote(first_metrics, 2)
        second_evaluator = MetricEvaluator.remote(second_metrics, 1)
        runner.evaluators = [first_evaluator, second_evaluator]
        runner.aggregate_evaluations = EvaluationLoop.aggregate

        result = runner._start_evaluators(is_train=False)

        self.assertEqual(result["version"], 0)
        self.assertEqual(result["num_episodes"], 3)
        self.assertAlmostEqual(result["return_mean"], 3.0)
        self.assertAlmostEqual(result["return_std"], (8 / 3) ** 0.5)
        self.assertEqual(result["return_max"], 5.0)
        self.assertEqual(result["return_min"], 1.0)
        weight_refs = [evaluator.get_weight.remote() for evaluator in runner.evaluators]
        self.assertEqual(ray.get(weight_refs), [1.0, 1.0])

        # Stop training while the evaluator waits for a newer policy version.
        runner.stop_event = Mock()
        runner.stop_event.is_set.side_effect = [False, True]
        self.assertEqual(runner._start_evaluators(), result)
        runner.stop_event.wait.assert_called_once()

    def test_replay_buffer(self):
        memory_kwargs = {
            "obs_spec": VECTOR_OBS,
            "action_spec": DISCRETE,
            "batch_size": 2,
            "warmup_size": 2,
            "max_size": 8,
            "collection_fragment_length": 3,
        }
        memory = ReplayBuffer.remote(**memory_kwargs)

        hidden_states = np.array([[[0, 0], [1, -1], [2, -2]]], dtype=np.float32)
        rollout = {
            "states": {"state": np.zeros((1, 3, 4), dtype=np.float32)},
            "next_states": {"state": np.ones((1, 3, 4), dtype=np.float32)},
            "rewards": np.arange(3, dtype=np.float32).reshape(1, 3),
            "terminals": np.zeros((1, 3), dtype=np.bool_),
            "action": {"action": np.zeros((1, 3), dtype=np.int64)},
            "extra_data": {
                "hidden_state": hidden_states,
            },
        }
        ray.get(memory.add.remote(rollout))

        self.assertTrue(ray.get(memory.ready.remote()))
        batch = ray.get(memory.get_batch.remote(0, 1))
        self.assertEqual(batch["states"]["state"].shape, (2, 4))
        self.assertEqual(batch["actions"]["action"].shape, (2,))
        self.assertNotIn("extra_data", batch)
        rewards = batch["rewards"]
        expected_hidden_states = np.stack((rewards, -rewards), axis=-1)
        np.testing.assert_array_equal(batch["hidden_state"], expected_hidden_states)

        ray.get(memory.on_learn.remote([{}]))
        self.assertTrue(ray.get(memory.ready.remote()))

    def test_prioritized_replay_buffer(self):
        memory_kwargs = {
            "obs_spec": VECTOR_OBS,
            "action_spec": DISCRETE,
            "batch_size": 2,
            "warmup_size": 2,
            "max_size": 8,
            "collection_fragment_length": 3,
        }
        memory = PrioritizedReplayBuffer.remote(**memory_kwargs)

        hidden_states = np.array([[[0, 0], [1, -1], [2, -2]]], dtype=np.float32)
        rollout = {
            "states": {"state": np.zeros((1, 3, 4), dtype=np.float32)},
            "next_states": {"state": np.ones((1, 3, 4), dtype=np.float32)},
            "rewards": np.arange(3, dtype=np.float32).reshape(1, 3),
            "terminals": np.zeros((1, 3), dtype=np.bool_),
            "action": {"action": np.zeros((1, 3), dtype=np.int64)},
            "extra_data": {
                "hidden_state": hidden_states,
            },
        }
        ray.get(memory.add.remote(rollout))

        batch = ray.get(memory.get_batch.remote(0, 1))
        self.assertEqual(batch["weights"].shape, (2,))
        self.assertNotIn("extra_data", batch)
        rewards = batch["rewards"]
        expected_hidden_states = np.stack((rewards, -rewards), axis=-1)
        np.testing.assert_array_equal(batch["hidden_state"], expected_hidden_states)
        learn_info = {
            "indices": batch["indices"],
            "generations": batch["generations"],
            "priorities": np.ones(2, dtype=np.float32),
        }
        ray.get(memory.on_learn.remote([learn_info]))
        self.assertTrue(ray.get(memory.ready.remote()))

        weighted_memory_kwargs = {
            "obs_spec": SCALAR_OBS,
            "action_spec": DISCRETE,
            "alpha": 1.0,
            "beta": 0.4,
            "beta_anneal_steps": 1,
            "batch_size": 4,
            "warmup_size": 0,
            "max_size": 4,
        }
        weighted_memory = PrioritizedReplayBuffer.remote(**weighted_memory_kwargs)
        rollout = {
            "states": {"state": np.zeros((1, 4, 1), dtype=np.float32)},
            "next_states": {"state": np.ones((1, 4, 1), dtype=np.float32)},
            "rewards": np.zeros((1, 4), dtype=np.float32),
            "terminals": np.zeros((1, 4), dtype=np.bool_),
            "action": {"action": np.zeros((1, 4), dtype=np.int64)},
            "extra_data": {},
        }
        ray.get(weighted_memory.add.remote(rollout))

        priorities = np.asarray([1, 2, 3, 4], dtype=np.float32) + 1e-6
        learn_info = {
            "indices": np.arange(4),
            "generations": np.ones(4, dtype=np.int64),
            "priorities": priorities - 1e-6,
        }
        ray.get(weighted_memory.on_learn.remote([learn_info]))
        weighted_batch = ray.get(weighted_memory.get_batch.remote(0, 1))
        probabilities = priorities / priorities.sum()
        raw_weights = (4 * probabilities[weighted_batch["indices"]]) ** -1
        max_weight = (4 * probabilities.min()) ** -1
        actual_weights = weighted_batch["weights"]
        expected_weights = raw_weights / max_weight
        np.testing.assert_allclose(actual_weights, expected_weights, rtol=1e-6)

    def test_prioritized_replay_buffer_duplicate_updates(self):
        buffer_class = PrioritizedReplayBuffer.__ray_metadata__.modified_class
        memory_kwargs = {
            "obs_spec": SCALAR_OBS,
            "action_spec": DISCRETE,
            "batch_size": 2,
            "max_size": 4,
        }
        memory = buffer_class(**memory_kwargs)
        rollout = {
            "states": {"state": np.zeros((1, 2, 1), dtype=np.float32)},
            "next_states": {"state": np.ones((1, 2, 1), dtype=np.float32)},
            "rewards": np.zeros((1, 2), dtype=np.float32),
            "terminals": np.zeros((1, 2), dtype=np.bool_),
            "action": {"action": np.zeros((1, 2), dtype=np.int64)},
            "extra_data": {},
        }
        memory.add(rollout)

        learn_info = {
            "indices": np.asarray([1, 1]),
            "generations": np.ones(2, dtype=np.int64),
            "priorities": np.asarray([3.0, 1.0], dtype=np.float32),
        }
        memory.on_learn([learn_info])

        self.assertAlmostEqual(memory.priority_memory[1], 3.0 + 1e-6)

    def test_tqc_quantile_huber_loss_reduction(self):
        from omnirl.algorithms.off_policy.tqc import Learner as TQCLearner

        learner_class = TQCLearner.__ray_metadata__.modified_class
        learner = learner_class.__new__(learner_class)
        learner.device = torch.device("cpu")
        learner.num_quantiles = 2

        current = torch.tensor([[0.0, 2.0]])
        target = torch.tensor([[1.0, 3.0, 5.0]])
        td = target.unsqueeze(1) - current.unsqueeze(2)
        abs_td = td.abs()
        huber = torch.where(abs_td <= 1.0, 0.5 * td.pow(2), abs_td - 0.5)
        taus = torch.tensor([0.25, 0.75]).view(1, 2, 1)
        quantile_weights = torch.abs(taus - (td < 0).float())
        expected = (quantile_weights * huber).sum(dim=1).mean()

        actual = learner._quantile_huber_loss(current, target)

        torch.testing.assert_close(actual, expected)

    def test_rollout_buffer(self):
        memory_kwargs = {
            "obs_spec": VECTOR_OBS,
            "action_spec": DISCRETE,
            "batch_size": 5,
            "collection_fragment_length": 2,
        }
        memory = RolloutBuffer.remote(**memory_kwargs)
        self.assertFalse(ray.get(memory.ready.remote()))
        self.assertIsNone(ray.get(memory.get_batch.remote(0, 1)))
        stats = ray.get(memory.stats.remote())
        expected_stats = {"available_data": 0, "collected_data": 0}
        self.assertEqual(stats, expected_stats)

        rollout = {
            "version": 0,
            "states": {"state": np.arange(24, dtype=np.float32).reshape(3, 2, 4)},
            "next_states": {"state": np.ones((3, 2, 4), dtype=np.float32)},
            "rewards": np.zeros((3, 2), dtype=np.float32),
            "terminals": np.zeros((3, 2), dtype=np.bool_),
            "dones": np.zeros((3, 2), dtype=np.bool_),
            "action": {"action": np.zeros((3, 2), dtype=np.int64)},
            "extra_data": {
                "log_probs": np.zeros((3, 2), dtype=np.float32),
            },
        }
        ray.get(memory.add.remote(rollout))

        self.assertTrue(ray.get(memory.ready.remote()))
        batch = ray.get(memory.get_batch.remote(0, 1))
        self.assertEqual(batch["states"]["state"].shape, (2, 2, 4))
        self.assertEqual(batch["log_probs"].shape, (2, 2))
        self.assertNotIn("extra_data", batch)
        expected_states = rollout["states"]["state"][:2]
        np.testing.assert_array_equal(batch["states"]["state"], expected_states)
        stats = ray.get(memory.stats.remote())
        expected_stats = {"available_data": 4, "collected_data": 4}
        self.assertEqual(stats, expected_stats)

        ray.get(memory.on_learn.remote([{"version": 1}]))
        self.assertFalse(ray.get(memory.ready.remote()))
        rollout["version"] = 1
        ray.get(memory.add.remote(rollout))
        self.assertTrue(ray.get(memory.ready.remote()))

    def test_representative_learners(self):
        from omnirl.algorithms.off_policy.ddpg import Learner as DDPGLearner
        from omnirl.algorithms.off_policy.impala import Learner as ImpalaLearner
        from omnirl.algorithms.off_policy.rainbow import Learner as DQNLearner
        from omnirl.algorithms.on_policy.ppo import Learner as PPOLearner
        from omnirl.algorithms.off_policy.sac import Learner as SACLearner
        from omnirl.algorithms.off_policy.td3 import Learner as TD3Learner
        from omnirl.algorithms.off_policy.tqc import Learner as TQCLearner

        replay_batch = {
            "states": {"state": np.random.randn(8, 4).astype(np.float32)},
            "actions": {"action": np.random.randint(0, 2, size=8, dtype=np.int64)},
            "rewards": np.random.randn(8).astype(np.float32),
            "next_states": {"state": np.random.randn(8, 4).astype(np.float32)},
            "terminals": np.zeros(8, dtype=np.bool_),
        }
        rollout_batch = {
            "states": {"state": np.random.randn(2, 4, 4).astype(np.float32)},
            "actions": {"action": np.random.randint(0, 2, size=(2, 4), dtype=np.int64)},
            "rewards": np.random.randn(2, 4).astype(np.float32),
            "next_states": {"state": np.random.randn(2, 4, 4).astype(np.float32)},
            "terminals": np.zeros((2, 4), dtype=np.bool_),
            "dones": np.zeros((2, 4), dtype=np.bool_),
            "log_probs": np.zeros((2, 4), dtype=np.float32),
        }
        actor_critic_network_kwargs = {
            "actor": {
                "layer_type": "MLP",
                "mlp_hidden_dims": [16, 16],
            },
            "critic": {
                "layer_type": "MLP",
                "mlp_hidden_dims": [16, 16],
            },
        }

        with tempfile.TemporaryDirectory() as ckpt_dir:
            base_learner_kwargs = {
                "obs_spec": VECTOR_OBS,
                "action_spec": DISCRETE,
                "ckpt_dir": ckpt_dir,
                "device": "cpu",
            }
            dqn_kwargs = {
                **base_learner_kwargs,
                "network_kwargs": {
                    "layer_type": "MLP",
                    "mlp_hidden_dims": [16, 16],
                },
            }
            ppo_kwargs = {
                **base_learner_kwargs,
                "k_epochs": 1,
                "num_minibatches": 2,
                "network_kwargs": actor_critic_network_kwargs,
            }
            actor_critic_kwargs = {
                **base_learner_kwargs,
                "network_kwargs": actor_critic_network_kwargs,
            }
            dqn = DQNLearner.remote(**dqn_kwargs)
            ppo = PPOLearner.remote(**ppo_kwargs)
            impala = ImpalaLearner.remote(**actor_critic_kwargs)

            continuous_batch = replay_batch.copy()
            continuous_actions = np.random.uniform(-1, 1, size=(8, 2))
            continuous_actions = continuous_actions.astype(np.float32)
            continuous_batch["actions"] = {"action": continuous_actions}
            continuous_kwargs = {
                **actor_critic_kwargs,
                "action_spec": CONTINUOUS_PAIR,
            }
            sac = SACLearner.remote(**continuous_kwargs)
            learn_tasks = [
                dqn.learn.remote(replay_batch),
                ppo.learn.remote(rollout_batch),
                impala.learn.remote(rollout_batch),
                sac.learn.remote(continuous_batch),
            ]
            results = ray.get(learn_tasks)
            for learner in [dqn, ppo, impala, sac]:
                ray.kill(learner)

            tqc_kwargs = {
                **continuous_kwargs,
                "num_critics": 2,
                "num_quantiles": 5,
                "drop_per_net": 1,
            }
            td3 = TD3Learner.remote(**continuous_kwargs)
            tqc = TQCLearner.remote(**tqc_kwargs)
            ddpg = DDPGLearner.remote(**continuous_kwargs)
            discrete_sac = SACLearner.remote(**actor_critic_kwargs)
            learn_tasks = [
                td3.learn.remote(continuous_batch),
                tqc.learn.remote(continuous_batch),
                ddpg.learn.remote(continuous_batch),
                discrete_sac.learn.remote(replay_batch),
            ]
            results.extend(ray.get(learn_tasks))
            ray.kill(td3)
            ray.kill(tqc)
            ray.kill(ddpg)
            ray.kill(discrete_sac)

        for result in results:
            self.assertEqual(result["version"], 1)
            for value in result["log"].values():
                self.assertTrue(np.isfinite(value))


if __name__ == "__main__":
    unittest.main()
