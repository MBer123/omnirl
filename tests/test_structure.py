import importlib
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, Mock, patch

import yaml

from omnirl import run
from omnirl.envs.base import BaseCollectionLoop, BaseEvaluationLoop
from omnirl.runtime import Runner

ALGORITHMS = {
    "a2c": "omnirl.algorithms.on_policy.a2c",
    "ddpg": "omnirl.algorithms.off_policy.ddpg",
    "impala": "omnirl.algorithms.off_policy.impala",
    "ppo": "omnirl.algorithms.on_policy.ppo",
    "sac": "omnirl.algorithms.off_policy.sac",
    "td3": "omnirl.algorithms.off_policy.td3",
    "tqc": "omnirl.algorithms.off_policy.tqc",
    "rainbow": "omnirl.algorithms.off_policy.rainbow",
    "qr_dqn": "omnirl.algorithms.off_policy.qr_dqn",
}

CONFIG_ROOT = Path("examples")
GYMNASIUM_ROOT = CONFIG_ROOT / "gymnasium"
CARTPOLE_DIR = GYMNASIUM_ROOT / "classic_control" / "cartpole"


class StructureTest(unittest.TestCase):
    def test_algorithm_exports(self):
        for name in ALGORITHMS:
            with self.subTest(algorithm=name):
                module = importlib.import_module(ALGORITHMS[name])
                for component in ["Learner", "Memory", "Policy"]:
                    self.assertTrue(hasattr(module, component))
                self.assertIsInstance(module.Memory, dict)
                learner = module.Learner.__ray_metadata__.modified_class
                expected_module = f"{ALGORITHMS[name]}.learner"
                self.assertEqual(learner.learn.__module__, expected_module)
                self.assertTrue(callable(module.Policy.set_weights))
                self.assertTrue(callable(module.Policy.choose_action))
                self.assertTrue(callable(module.Policy.sample_action))

    def test_algorithm_example_coverage(self):
        template_paths = list((CONFIG_ROOT / "algorithms").glob("*.yaml"))
        self.assertEqual({path.stem for path in template_paths}, set(ALGORITHMS))
        for path in template_paths:
            with self.subTest(algorithm=path.stem):
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(config["agent"]["module"], ALGORITHMS[path.stem])

    def test_ppo_environment_examples(self):
        expected_counts = {
            "classic_control": 5,
            "box2d": 5,
            "toy_text": 6,
            "jax": 4,
            "mujoco": 11,
            "atari": 104,
        }
        example_dirs = []
        for category, count in expected_counts.items():
            root = GYMNASIUM_ROOT / category
            directories = [path for path in root.iterdir() if path.is_dir()]
            self.assertGreaterEqual(len(directories), count, category)
            example_dirs.extend(directories)

        checkpoint_dirs = set()
        for example_dir in example_dirs:
            with self.subTest(example=example_dir):
                category = example_dir.parent.name
                agent_path = example_dir / "ppo.yaml"
                train_path = example_dir / "train.yaml"
                evaluation_path = example_dir / "test.yaml"
                agent = yaml.safe_load(agent_path.read_text(encoding="utf-8"))
                train = yaml.safe_load(train_path.read_text(encoding="utf-8"))
                evaluation = yaml.safe_load(evaluation_path.read_text(encoding="utf-8"))
                agent_config = agent["agent"]
                runtime = train["runtime"]
                eval_runtime = evaluation["runtime"]
                self.assertEqual(agent_config["module"], ALGORITHMS["ppo"])
                batch_size = agent_config["memory"]["batch_size"]
                fragment_length = runtime["sampler"]["collection_fragment_length"]
                self.assertGreaterEqual(batch_size, fragment_length)
                image_input = category == "atari" or example_dir.name == "car_racing"
                layer_type = "CNN" if image_input else "MLP"
                for component in ("actor", "critic"):
                    network = agent_config["network"][component]
                    self.assertEqual(network["layer_type"], layer_type)
                env_id = train["env"]["backend"]["id"]
                game, version = env_id.split("/")[-1].rsplit("-v", 1)
                self.assertEqual(game.lower(), example_dir.name.replace("_", ""))
                if category == "jax":
                    self.assertIn(env_id.partition("/")[0], {"phys2d", "tabular"})
                if category == "atari":
                    self.assertTrue(env_id.startswith("ale_py:ALE/"))
                if category in {"mujoco", "atari"}:
                    self.assertEqual(version, "5")
                self.assertEqual(train["env"]["module"], "omnirl.envs.gymnasium")
                self.assertEqual(evaluation["env"], train["env"])
                expected_ckpt_dir = runtime["runner"]["ckpt_dir"]
                self.assertNotIn(expected_ckpt_dir, checkpoint_dirs)
                checkpoint_dirs.add(expected_ckpt_dir)
                evaluation_runner = eval_runtime["runner"]
                self.assertEqual(evaluation_runner["ckpt_dir"], expected_ckpt_dir)
                expected_model = f"agent_{runtime['learner']['max_updates']}.pth"
                self.assertEqual(evaluation_runner["eval_model"], expected_model)
                self.assertEqual(runtime["evaluator"]["num_envs_per_evaluator"], 1)
                self.assertEqual(eval_runtime["evaluator"]["num_envs_per_evaluator"], 1)

    def test_procgen_ppo_image_normalization(self):
        paths = list((CONFIG_ROOT / "procgen").glob("*/ppo.yaml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(config=str(path)):
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                for component in ("actor", "critic"):
                    network = config["agent"]["network"][component]
                    self.assertEqual(network["layer_type"], "IMPALA_CNN")
                    self.assertIs(network["normalize_images"], True)

    def test_config_module_paths(self):
        paths = list(CONFIG_ROOT.rglob("*.yaml"))
        self.assertTrue(paths)
        evaluation_kwargs = dict(env_builder=Mock(), seed=7, num_envs=2)
        collection_kwargs = {**evaluation_kwargs, "vector_mode": "sync"}
        inspect.signature(BaseCollectionLoop).bind(**collection_kwargs)
        inspect.signature(BaseEvaluationLoop).bind(**evaluation_kwargs)

        for path in paths:
            with self.subTest(config=str(path)):
                with path.open("r", encoding="utf-8") as file:
                    config = yaml.safe_load(file)
                self.assertNotIn("pipeline", config)
                if "agent" in config:
                    importlib.import_module(config["agent"]["module"])
                else:
                    env = config["env"]
                    environment = importlib.import_module(env["module"])
                    collection = inspect.signature(environment.CollectionLoop)
                    evaluation = inspect.signature(environment.EvaluationLoop)
                    collection.bind(**collection_kwargs, **env.get("collection", {}))
                    evaluation.bind(**evaluation_kwargs, **env.get("evaluation", {}))

    def test_config_fields(self):
        runner_params = set(inspect.signature(Runner.__init__).parameters)

        for path in CONFIG_ROOT.rglob("*.yaml"):
            with self.subTest(config=str(path)):
                with path.open("r", encoding="utf-8") as file:
                    config = yaml.safe_load(file)

                if "agent" in config:
                    if "modules" in config:
                        self.assertEqual(set(config), {"agent", "modules"})
                        self.assertEqual(set(config["agent"]), {"module"})
                        agent = config["modules"]
                    else:
                        self.assertEqual(set(config), {"agent"})
                        agent = config["agent"]
                    fields = {"learner", "memory", "policy", "network"}
                    self.assertLessEqual(set(agent) - {"module"}, fields)

                    network = agent.get("network")
                    if network:
                        network_parts = [network]
                        if "actor" in network:
                            network_parts = [network["actor"], network["critic"]]
                        for network_part in network_parts:
                            self.assertIn("layer_type", network_part)
                            layer_type = network_part["layer_type"]
                            valid_types = {"MLP", "CNN", "IMPALA_CNN", "RESNET"}
                            self.assertIn(layer_type, valid_types)

                    module = importlib.import_module(config["agent"]["module"])
                    memory = agent["memory"]
                    buffer_type = memory.pop("buffer_type")
                    buffer_cls = module.Memory[buffer_type]
                    options = memory.pop("options", {})
                    memory.update(options.get(buffer_type, {}))
                    components = {
                        "learner": module.Learner.__ray_metadata__.modified_class,
                        "memory": buffer_cls.__ray_metadata__.modified_class,
                        "policy": module.Policy,
                    }
                    for name, component in components.items():
                        kwargs = set(agent.get(name, {}))
                        params = set(inspect.signature(component.__init__).parameters)
                        self.assertLessEqual(kwargs, params)
                else:
                    env = config["env"]
                    self.assertIn("module", env)
                    if "runtime" in config:
                        self.assertEqual(set(config), {"env", "runtime"})
                        fields = {"module", "backend", "collection", "evaluation"}
                        self.assertLessEqual(set(env), fields)
                        self.assertNotIn("role", env["backend"])
                        runtime = config["runtime"]
                    else:
                        self.assertNotIn("role", env)
                        runtime = dict(config)
                        runtime.pop("env")
                    roles = {"runner", "learner", "sampler", "evaluator", "memory"}
                    self.assertLessEqual(set(runtime), roles | {"seed"})
                    self.assertIn("runner", runtime)
                    for role in roles:
                        fields = set(runtime.get(role, {}))
                        self.assertLessEqual(fields, runner_params)
                    seed_fields = set(runtime.get("seed", {}))
                    allowed_seed_fields = {"learner", "sampler", "evaluator"}
                    self.assertLessEqual(seed_fields, allowed_seed_fields)

    def test_runner_config_loading(self):
        example_dir = CARTPOLE_DIR

        with (example_dir / "train.yaml").open("r", encoding="utf-8") as file:
            runner_config = yaml.safe_load(file)
        with (example_dir / "ppo.yaml").open("r", encoding="utf-8") as file:
            agent_config = yaml.safe_load(file)
        runtime = runner_config["runtime"]
        runtime["learner"]["learner_device"] = "gpu"
        runtime["memory"]["num_buffers"] = 2
        runtime["sampler"].update(
            collection_fragment_length=8,
            num_sampler_gpus=2,
            num_samplers_per_gpu=4,
        )
        evaluator_config = runtime["evaluator"]
        evaluator_config.update(
            num_envs_per_evaluator=4,
            num_evaluator_gpus=1,
            num_evaluators_per_gpu=2,
        )

        agent = object()
        environment = object()
        runner_args = (agent, environment, runner_config, agent_config)
        with patch.object(Runner, "__init__", return_value=None) as init:
            Runner.from_config(*runner_args)
        captured_kwargs = init.call_args.kwargs

        self.assertIs(captured_kwargs["agent"], agent)
        self.assertIs(captured_kwargs["environment"], environment)
        expected_backend = {"id": "CartPole-v1", "render_mode": None}
        self.assertEqual(captured_kwargs["env_config"]["backend"], expected_backend)
        self.assertEqual(captured_kwargs["agent_config"], agent_config["agent"])
        self.assertEqual(captured_kwargs["num_learners"], 1)
        self.assertEqual(captured_kwargs["num_samplers"], 1)
        self.assertEqual(captured_kwargs["num_envs_per_sampler"], 8)
        self.assertEqual(captured_kwargs["collection_fragment_length"], 8)
        self.assertEqual(captured_kwargs["num_evaluators"], 1)
        self.assertEqual(captured_kwargs["num_envs_per_evaluator"], 4)
        self.assertEqual(captured_kwargs["num_episodes_per_env"], 5)
        self.assertEqual(captured_kwargs["num_buffers"], 2)
        self.assertEqual(captured_kwargs["learner_device"], "gpu")
        self.assertEqual(captured_kwargs["num_sampler_gpus"], 2)
        self.assertEqual(captured_kwargs["num_samplers_per_gpu"], 4)
        self.assertEqual(captured_kwargs["num_evaluator_gpus"], 1)
        self.assertEqual(captured_kwargs["num_evaluators_per_gpu"], 2)
        self.assertEqual(captured_kwargs["learner_seed"], 0)
        self.assertEqual(captured_kwargs["sampler_seed"], 0)
        self.assertEqual(captured_kwargs["evaluator_seed"], 0)
        expected_learner_config = {
            "num_learners": 1,
            "max_updates": 391,
            "prefetch_depth": 1,
            "weight_publish_interval": 1,
            "learner_device": "gpu",
        }
        self.assertEqual(runtime["learner"], expected_learner_config)

    @patch.dict("os.environ")
    def test_training_entry_saves_run_config(self):
        example_dir = CARTPOLE_DIR
        args = Mock(
            mode="train",
            runner_config=example_dir / "train.yaml",
            agent_config=example_dir / "ppo.yaml",
        )
        runner_config = run.load_yaml(args.runner_config)
        agent_config = run.load_yaml(args.agent_config)
        expected_config = {**agent_config, **runner_config}

        with tempfile.TemporaryDirectory() as ckpt_dir:
            runner = Mock(spec=["ckpt_path", "fit"])
            runner.ckpt_path = str(Path(ckpt_dir) / "checkpoint.ckpt")
            with patch.object(run, "parse_args", return_value=args):
                with patch.object(Runner, "from_config", return_value=runner):
                    run.main()
            config_path = Path(ckpt_dir) / "run_config.yaml"
            saved_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_config, expected_config)
            runner.fit.assert_called_once_with()

    def test_evaluation_config_loading(self):
        config_path = CARTPOLE_DIR / "test.yaml"
        runner_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        runner_args = (object(), object(), runner_config, {"agent": {}})

        with patch.object(Runner, "__init__", return_value=None) as init:
            Runner.from_config(*runner_args)
        captured_kwargs = init.call_args.kwargs

        runner_params = inspect.signature(Runner).parameters
        self.assertEqual(captured_kwargs["eval_model"], "agent_391.pth")
        self.assertNotIn("num_samplers", captured_kwargs)
        self.assertEqual(runner_params["num_samplers"].default, 0)
        self.assertEqual(captured_kwargs["num_evaluators"], 1)
        self.assertEqual(captured_kwargs["num_envs_per_evaluator"], 1)
        self.assertEqual(captured_kwargs["num_episodes_per_env"], 10)
        self.assertEqual(captured_kwargs["num_evaluator_gpus"], 0)
        self.assertEqual(captured_kwargs["num_evaluators_per_gpu"], 1)
        self.assertEqual(captured_kwargs["evaluator_seed"], 0)
        self.assertNotIn("num_learners", captured_kwargs)
        self.assertNotIn("learner_device", captured_kwargs)

    def test_runner_device_allocation(self):
        gpu_bundles = [(1, 1)] * 2 + [(2, 1)] * 2 + [(1, 0), (2, 1)] + [(1, 0)] * 3
        cpu_bundles = [(1, 0)] * 2 + [(2, 1)] * 2 + [(1, 0), (2, 1)] + [(1, 0)] * 3
        cpu_sampler_bundles = [(1, 1)] * 2 + [(1, 0)] * 5 + [(2, 1)] + [(1, 0)] * 3
        shared_gpu_bundles = [(1, 1)] * 2 + [(3, 1)] + [(1, 0)] * 2
        shared_gpu_bundles += [(3, 1)] + [(1, 0)] * 2
        spare_gpu_bundles = [(1, 0)] * 2 + [(4, 1), (1, 1), (0, 1), (2, 1)]
        spare_gpu_bundles += [(1, 0)] * 3

        gpu_expected = (gpu_bundles, [2, 2, 3, 3, 4], [5, 5, 6])
        cpu_expected = (cpu_bundles, [2, 2, 3, 3, 4], [5, 5, 6])
        cpu_sampler_expected = (cpu_sampler_bundles, [2, 3, 4, 5, 6], [7, 7, 8])
        shared_gpu_expected = (shared_gpu_bundles, [2, 2, 2, 3, 4], [5, 5, 5])
        spare_gpu_expected = (spare_gpu_bundles, [2, 2, 2, 2, 3], [5, 5, 6])
        all_cpu_expected = ([(1, 0)] * 12, [2, 3, 4, 5, 6], [7, 8, 9])
        learner_gpu_bundles = [(1, 1)] * 2 + [(1, 0)] * 10
        learner_gpu_expected = (learner_gpu_bundles, [2, 3, 4, 5, 6], [7, 8, 9])
        cases = [
            (5, "gpu", (2, 2), (1, 2), gpu_expected),
            (8, "gpu", (2, 2), (1, 2), gpu_expected),
            (3, "cpu", (2, 2), (1, 2), cpu_expected),
            (3, "gpu", (0, 1), (1, 2), cpu_sampler_expected),
            (4, "gpu", (1, 3), (1, 3), shared_gpu_expected),
            (4, "cpu", (3, 4), (1, 2), spare_gpu_expected),
            (0, "cpu", (0, 1), (0, 1), all_cpu_expected),
            (2, "cpu", (0, 1), (0, 1), all_cpu_expected),
            (0, "cpu", (0, 0), (0, 0), all_cpu_expected),
            (0, None, (0, 1), (0, 1), all_cpu_expected),
            (2, None, (0, 1), (0, 1), all_cpu_expected),
            (3, "gpu", (0, 1), (0, 1), learner_gpu_expected),
        ]
        runner_patches = {
            "ray": DEFAULT,
            "Sampler": DEFAULT,
            "Evaluator": DEFAULT,
            "WeightStore": DEFAULT,
            "FileWriter": DEFAULT,
            "setup_logger": DEFAULT,
        }
        resource_patches = {"ray": DEFAULT, "placement_group": DEFAULT}
        memory_config = {
            "buffer_type": "prioritized",
            "options": {"uniform": {"max_size": 32}, "prioritized": {"alpha": 0.7}},
        }
        capabilities = {
            "needs_backpressure": False,
            "supports_prefetch": True,
            "needs_fresh_weights": False,
        }
        for available_gpus, device, sampler, evaluator, expected in cases:
            with self.subTest(available_gpus=available_gpus, device=device):
                runner_patch = patch.multiple("omnirl.runtime.runner", **runner_patches)
                resource_target = "omnirl.runtime.resources"
                resource_patch = patch.multiple(resource_target, **resource_patches)
                with runner_patch as mocks, resource_patch as resource_mocks:
                    mocks["ray"].is_initialized.return_value = True
                    resources = {"CPU": 12, "GPU": available_gpus}
                    resource_mocks["ray"].available_resources.return_value = resources
                    group = resource_mocks["placement_group"].return_value
                    group.wait.return_value = True
                    mocks["ray"].get.side_effect = [0, capabilities]
                    memory = Mock()
                    agent = Mock(Memory={"uniform": Mock(), "prioritized": memory})
                    environment = Mock()
                    env_adapter = environment.EnvAdapter
                    env_adapter.get_spec.return_value = {
                        "obs_spec": {},
                        "action_spec": {},
                    }
                    environment.EvaluationLoop.default_metrics = {}
                    runner_kwargs = {
                        "agent": agent,
                        "environment": environment,
                        "agent_config": {
                            "memory": memory_config,
                            "network": {"layer_type": "MLP"},
                        },
                        "env_config": {
                            "backend": {"game": "example"},
                            "collection": {"random_start": True},
                            "evaluation": {"num_levels": 10},
                        },
                        "num_learners": 2,
                        "num_samplers": 5,
                        "num_evaluators": 3,
                        "num_envs_per_sampler": 3,
                        "num_envs_per_evaluator": 4,
                        "evaluator_seed": 7,
                        "learner_device": device,
                        "num_sampler_gpus": sampler[0],
                        "num_samplers_per_gpu": sampler[1],
                        "num_evaluator_gpus": evaluator[0],
                        "num_evaluators_per_gpu": evaluator[1],
                    }
                    if device is None:
                        runner_kwargs.pop("learner_device")
                    runner = Runner(**runner_kwargs)
                    agent.Memory["uniform"].options.assert_not_called()
                    create_memory = memory.options.return_value.remote
                    create_memory.assert_called_once_with(
                        obs_spec={},
                        action_spec={},
                        collection_fragment_length=1,
                        alpha=0.7,
                    )
                    env_adapter.get_spec.assert_called_once()
                    env_builder = env_adapter.get_spec.call_args.args[0]
                    backend = runner_kwargs["env_config"]["backend"]
                    env_builder()
                    env_adapter.assert_called_once_with(**backend)
                    create_sampler = mocks["Sampler"].options.return_value.remote
                    collection_loop = environment.CollectionLoop
                    collection_loop.assert_not_called()
                    for call in create_sampler.call_args_list:
                        self.assertEqual(call.kwargs["num_envs"], 3)
                        call.kwargs["collection_builder"]()
                        kwargs = collection_loop.call_args.kwargs
                        self.assertEqual(kwargs["num_envs"], 3)
                        self.assertTrue(kwargs["random_start"])
                        self.assertNotIn("num_levels", kwargs)
                        self.assertIs(kwargs["env_builder"], env_builder)
                    create_evaluator = mocks["Evaluator"].options.return_value.remote
                    evaluation_loop = environment.EvaluationLoop
                    evaluation_loop.assert_not_called()
                    for i, call in enumerate(create_evaluator.call_args_list):
                        seed = 2007 + i * 4
                        self.assertEqual(call.kwargs["seed"], seed)
                        call.kwargs["evaluation_builder"]()
                        kwargs = evaluation_loop.call_args.kwargs
                        self.assertEqual(kwargs["num_envs"], 4)
                        self.assertEqual(kwargs["seed"], seed)
                        self.assertEqual(kwargs["num_levels"], 10)
                        self.assertNotIn("random_start", kwargs)
                        self.assertIs(kwargs["env_builder"], env_builder)
                    bundle_specs, sampler_indices, evaluator_indices = expected
                    bundles = []
                    for cpus, gpus in bundle_specs:
                        bundle = {"CPU": cpus, "GPU": gpus} if gpus else {"CPU": cpus}
                        bundles.append(bundle)
                    resource_mocks["placement_group"].assert_called_once_with(bundles)
                    group.wait.assert_called_once_with(timeout_seconds=30)
                    self.assertIs(runner.resources.group, group)
                    learner_gpu = device == "gpu"
                    indices = (
                        [0, 1],
                        sampler_indices,
                        evaluator_indices,
                        [len(bundles) - 2],
                        [len(bundles) - 1],
                    )
                    actors = (
                        agent.Learner,
                        mocks["Sampler"],
                        mocks["Evaluator"],
                        memory,
                        mocks["WeightStore"],
                    )
                    fractions = {0: 0, 1: 1, 2: 0.5, 3: 1 / 3, 4: 0.25}
                    sampler_share = fractions[sampler[1]]
                    evaluator_share = fractions[evaluator[1]]
                    shares = (int(learner_gpu), sampler_share, evaluator_share, 0, 0)
                    for actor, bundle_indices, share in zip(actors, indices, shares):
                        options = actor.options.call_args_list
                        calls = actor.options.return_value.remote.call_args_list
                        self.assertEqual(len(options), len(bundle_indices))
                        self.assertEqual(len(calls), len(bundle_indices))
                        for option, args, index in zip(options, calls, bundle_indices):
                            gpus = share if bundle_specs[index][1] else 0
                            self.assertEqual(option.kwargs["num_cpus"], 1)
                            self.assertEqual(option.kwargs["num_gpus"], gpus)
                            if actor in actors[:3]:
                                expected_device = "gpu" if gpus else "cpu"
                                self.assertEqual(args.kwargs["device"], expected_device)
                            strategy = option.kwargs["scheduling_strategy"]
                            self.assertIs(strategy.placement_group, group)
                            bundle_index = strategy.placement_group_bundle_index
                            self.assertEqual(bundle_index, index)

    def test_runner_invalid_device_allocation(self):
        gpu_config = {
            "learner_device": "gpu",
            "num_sampler_gpus": 1,
            "num_evaluator_gpus": 1,
        }
        cases = [
            ({"CPU": 6, "GPU": 0}, {"learner_device": "gpu"}),
            ({"CPU": 6, "GPU": 1}, {"learner_device": "gpu"}),
            ({"CPU": 6, "GPU": 1}, {"num_sampler_gpus": 2}),
            ({"CPU": 6, "GPU": 1}, {"num_evaluator_gpus": 2}),
            ({"CPU": 6, "GPU": 2}, gpu_config),
            ({}, {}),
            ({"CPU": 5}, {}),
            ({"CPU": 6}, {}),
        ]
        runner_patches = {
            "ray": DEFAULT,
            "Sampler": DEFAULT,
            "Evaluator": DEFAULT,
            "WeightStore": DEFAULT,
            "FileWriter": DEFAULT,
        }
        resource_patches = {
            "ray": DEFAULT,
            "placement_group": DEFAULT,
            "remove_placement_group": DEFAULT,
        }
        for resources, kwargs in cases:
            with self.subTest(resources=resources, kwargs=kwargs):
                runner_patch = patch.multiple("omnirl.runtime.runner", **runner_patches)
                resource_target = "omnirl.runtime.resources"
                resource_patch = patch.multiple(resource_target, **resource_patches)
                with runner_patch as mocks, resource_patch as resource_mocks:
                    mocks["ray"].is_initialized.return_value = True
                    resource_mocks["ray"].available_resources.return_value = resources
                    group = resource_mocks["placement_group"].return_value
                    group.wait.return_value = False
                    memory = Mock()
                    agent = Mock(Memory={"uniform": memory})
                    runner_kwargs = {
                        "learner_device": "cpu",
                        "num_learners": 2,
                        "num_samplers": 1,
                        "num_evaluators": 1,
                        **kwargs,
                    }
                    resource_name = "GPUs" if kwargs else "CPUs"
                    message = f"Not enough {resource_name} available"
                    message += " for the current configuration."
                    timeout = not kwargs and resources.get("CPU", 0) == 6
                    if timeout:
                        message = "Could not reserve resources within 30 seconds."
                    runner = Runner.__new__(Runner)
                    error_type = RuntimeError if timeout else ValueError
                    with self.assertRaisesRegex(error_type, message):
                        runner.__init__(agent, Mock(), {}, {}, **runner_kwargs)
                    memory.options.assert_not_called()
                    memory.remote.assert_not_called()
                    agent.Learner.options.assert_not_called()
                    mocks["Sampler"].options.assert_not_called()
                    mocks["Evaluator"].options.assert_not_called()
                    mocks["WeightStore"].options.assert_not_called()
                    mocks["WeightStore"].remote.assert_not_called()
                    mocks["FileWriter"].assert_not_called()
                    if timeout:
                        group.wait.assert_called_once_with(timeout_seconds=30)
                        remove_group = resource_mocks["remove_placement_group"]
                        remove_group.assert_called_once_with(group)
                        self.assertIsNone(runner.resources.group)
                    else:
                        resource_mocks["placement_group"].assert_not_called()
                        resource_mocks["remove_placement_group"].assert_not_called()

    def test_environment_arguments_are_forwarded_opaquely(self):
        runner_config = {
            "env": {
                "module": "omnirl.envs.example",
                "backend": {"game": "example", "custom_option": 42},
                "collection": {"random_start": True},
                "evaluation": {"num_levels": 10},
            },
            "runtime": {"runner": {}},
        }
        agent_config = {"agent": {}}
        agent = object()
        environment = object()

        runner_args = (agent, environment, runner_config, agent_config)
        with patch.object(Runner, "__init__", return_value=None) as init:
            Runner.from_config(*runner_args)
        captured_kwargs = init.call_args.kwargs

        self.assertEqual(captured_kwargs["env_config"], runner_config["env"])

    def test_network_location(self):
        network_files = list(Path("omnirl/algorithms").rglob("network.py"))
        self.assertEqual(network_files, [])

    def test_evaluator_location(self):
        evaluator_files = list(Path("omnirl/algorithms").rglob("evaluator.py"))
        self.assertEqual(evaluator_files, [])

    def test_sampler_location(self):
        sampler_files = list(Path("omnirl/algorithms").rglob("sampler.py"))
        self.assertEqual(sampler_files, [])

    def test_layer_boundaries(self):
        algorithm_paths = Path("omnirl/algorithms").rglob("*.py")
        algorithm_files = [path.read_text(encoding="utf-8") for path in algorithm_paths]
        algorithm_sources = "\n".join(algorithm_files)
        for forbidden in [
            "omnirl.envs",
            "omnirl.runtime",
            "env.reset(",
            "env.step(",
            "action_space",
        ]:
            self.assertNotIn(forbidden, algorithm_sources)

        runtime_paths = Path("omnirl/runtime").rglob("*.py")
        runtime_files = [path.read_text(encoding="utf-8") for path in runtime_paths]
        runtime_sources = "\n".join(runtime_files)
        for forbidden in [
            "import gymnasium",
            "from gymnasium",
            "omnirl.envs",
            "omnirl.algorithms",
            ".reset(",
            ".step(",
            ".render(",
            "action_space",
            "render_mode",
            "env_id",
        ]:
            self.assertNotIn(forbidden, runtime_sources)

        environment_paths = Path("omnirl/envs").rglob("*.py")
        environment_files = []
        for path in environment_paths:
            environment_files.append(path.read_text(encoding="utf-8"))
        environment_sources = "\n".join(environment_files)
        for forbidden in ["omnirl.algorithms", "omnirl.networks", "omnirl.runtime"]:
            self.assertNotIn(forbidden, environment_sources)


if __name__ == "__main__":
    unittest.main()
