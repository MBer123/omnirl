import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ray

from omnirl.algorithms.off_policy import rainbow
from omnirl.algorithms.on_policy import ppo
from omnirl.envs import gymnasium
from omnirl.run import load_yaml
from omnirl.runtime import Runner


class IntegrationTest(unittest.TestCase):
    def run_updates(
        self,
        agent,
        agent_config,
        num_envs,
        fragment_length=1,
        num_buffers=1,
        max_updates=1,
        num_learners=None,
        num_samplers=None,
    ):
        with tempfile.TemporaryDirectory() as ckpt_dir:
            runner_kwargs = {
                "agent": agent,
                "environment": gymnasium,
                "agent_config": agent_config,
                "env_config": {"backend": {"id": "CartPole-v1"}},
                "ckpt_dir": ckpt_dir,
                "num_learners": num_buffers if num_learners is None else num_learners,
                "num_samplers": num_buffers if num_samplers is None else num_samplers,
                "num_buffers": num_buffers,
                "num_envs_per_sampler": num_envs,
                "collection_fragment_length": fragment_length,
                "num_evaluators": 1,
                "num_envs_per_evaluator": num_envs,
                "num_episodes_per_env": 5,
                "max_updates": max_updates,
                "save_interval": 3600,
                "log_interval": 3600,
                "load_checkpoint": False,
                "learner_device": "cpu",
                "learner_seed": 0,
                "sampler_seed": 0,
                "evaluator_seed": 0,
            }
            runner = Runner(**runner_kwargs)
            try:
                runner.fit()
                self.assertEqual(runner.version, max_updates)
                self.assertEqual(len(runner.memories), num_buffers)
                self.assertGreater(runner.trained_samples, 0)
                self.assertEqual(runner.latest_eval_info["num_episodes"], num_envs * 5)
                return runner.trained_samples
            finally:
                ray.shutdown()

    def test_train_without_evaluators(self):
        agent_config = {
            "memory": {
                "buffer_type": "uniform",
                "batch_size": 4,
                "warmup_size": 4,
                "max_size": 32,
            },
            "network": {"layer_type": "MLP", "mlp_hidden_dims": [16, 16]},
        }
        with tempfile.TemporaryDirectory() as ckpt_dir:
            self.addCleanup(ray.shutdown)
            runner = Runner(
                rainbow,
                gymnasium,
                agent_config,
                {"backend": {"id": "CartPole-v1"}},
                ckpt_dir=ckpt_dir,
                max_updates=1,
                num_samplers=1,
            )
            with (
                patch.object(runner, "eval") as evaluate,
                patch.object(runner, "_start_evaluators") as start_evaluators,
                self.assertLogs(runner.log) as logs,
            ):
                runner.fit()
            evaluate.assert_not_called()
            start_evaluators.assert_not_called()
            self.assertEqual(runner.version, 1)
            self.assertTrue(Path(runner.ckpt_path).is_file())
            self.assertEqual(runner.latest_eval_info, {})
            self.assertNotIn("eval/", "\n".join(logs.output))

    def test_replay_runner_updates(self):
        agent_config = {
            "learner": {"gamma": 0.99, "tau": 0.005, "lr": 0.0003},
            "memory": {
                "buffer_type": "uniform",
                "batch_size": 4,
                "warmup_size": 4,
                "max_size": 32,
            },
            "policy": {
                "epsilon_start": 1.0,
                "epsilon_end": 0.1,
                "decay_steps": 10,
                "random_warmup": True,
            },
            "network": {
                "layer_type": "MLP",
                "mlp_hidden_dims": [16, 16],
            },
        }

        for num_envs, fragment_length in ((1, 1), (4, 3)):
            with self.subTest(num_envs=num_envs, fragment_length=fragment_length):
                self.run_updates(rainbow, agent_config, num_envs, fragment_length)

        agent_config = load_yaml("examples/algorithms/rainbow.yaml")["agent"]
        memory = agent_config["memory"]
        memory.update(batch_size=4, warmup_size=4, max_size=32, replay_ratio=2)
        kwargs = dict(num_envs=2, fragment_length=3, num_buffers=2, max_updates=2)
        for buffer_type in ("uniform", "prioritized"):
            with self.subTest(buffer_type=buffer_type, num_buffers=2):
                memory["buffer_type"] = buffer_type
                trained_samples = self.run_updates(rainbow, agent_config, **kwargs)
                self.assertEqual(trained_samples, 8)

    def test_ppo_runner_updates(self):
        agent_config = {
            "learner": {"k_epochs": 1, "num_minibatches": 1},
            "memory": {"buffer_type": "rollout", "batch_size": 6},
            "network": {
                "actor": {"layer_type": "MLP", "mlp_hidden_dims": [8, 8]},
                "critic": {"layer_type": "MLP", "mlp_hidden_dims": [8, 8]},
            },
        }
        rollout_kwargs = {"num_envs": 4, "fragment_length": 3}
        trained_samples = self.run_updates(ppo, agent_config, **rollout_kwargs)
        self.assertEqual(trained_samples, 6)

        agent_config["memory"]["batch_size"] = 60
        shared_kwargs = dict(rollout_kwargs, num_samplers=3, max_updates=3)
        trained_samples = self.run_updates(ppo, agent_config, **shared_kwargs)
        self.assertEqual(trained_samples, 180)

        cases = ((2, 2, 6), (1, 2, 6), (2, 3, 9), (3, 2, 12))
        for num_learners, num_buffers, batch_size in cases:
            with self.subTest(num_learners=num_learners, num_buffers=num_buffers):
                agent_config["memory"]["batch_size"] = batch_size
                rollout_kwargs.update(
                    num_learners=num_learners, num_buffers=num_buffers, max_updates=2
                )
                trained_samples = self.run_updates(ppo, agent_config, **rollout_kwargs)
                self.assertEqual(trained_samples, 2 * batch_size)


if __name__ == "__main__":
    unittest.main()
