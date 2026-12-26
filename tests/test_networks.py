import io
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from omnirl.algorithms.off_policy import ddpg, dqn, impala, sac, tqc
from omnirl.algorithms.on_policy import ppo
from omnirl.buffers.rollout_buffer import RolloutBuffer
from omnirl.envs.gymnasium import CollectionLoop
from omnirl.networks import (
    CategoricalQNetwork,
    DeterministicActorNetwork,
    DuelingQNetwork,
    QCriticNetwork,
    QuantileCriticNetwork,
    StochasticActorNetwork,
    ValueCriticNetwork,
)
from omnirl.networks.base import CUDAGraphInference, Encoder, Network
from omnirl.networks.base.core import CNN, MLP, ImpalaCNN, ResNet


class NetworkTest(unittest.TestCase):
    discrete = {"action": {"type": "discrete", "shape": (), "n": 3}}
    continuous = {"action": {"type": "continuous", "shape": (2,)}}

    def test_base_network_outputs(self):
        mlp = MLP(input_dim=6, mlp_hidden_dims=(16, 8))
        self.assertEqual(mlp(torch.randn(4, 6)).shape, (4, 8))
        self.assertEqual(mlp.output_dim, 8)

        cnn_kwargs = {
            "state_dim": (8, 8, 3),
            "conv_layers": ((4, 3, 1, 0),),
        }
        cnn = CNN(**cnn_kwargs)
        self.assertEqual(cnn(torch.randn(2, 8, 8, 3)).shape, (2, 256))
        self.assertEqual(cnn.output_dim, 256)

        projected_cnn = CNN(**cnn_kwargs, conv_hidden_dims=(16, 8))
        self.assertEqual(projected_cnn(torch.randn(2, 8, 8, 3)).shape, (2, 8))
        self.assertEqual(projected_cnn.output_dim, 8)

        resnet_kwargs = {
            "state_dim": (32, 32, 3),
            "stem_channels": 8,
            "stage_channels": (8, 16),
            "blocks_per_stage": (1, 1),
            "resnet_hidden_dims": (32,),
        }
        resnet = ResNet(**resnet_kwargs)
        self.assertEqual(resnet(torch.randn(2, 32, 32, 3)).shape, (2, 32))
        self.assertEqual(resnet.output_dim, 32)

    def test_explicit_layer_type_and_network_kwargs(self):
        obs_spec = {"state": {"shape": (6,)}}
        states = {"state": torch.randn(4, 6)}
        network_kwargs = {"mlp_hidden_dims": (16, 8)}

        feature_kwargs = {
            "input_spec": obs_spec,
            "layer_type": "MLP",
            "network_kwargs": network_kwargs,
        }
        actor = StochasticActorNetwork(action_spec=self.discrete, **feature_kwargs)
        critic = ValueCriticNetwork(**feature_kwargs)

        self.assertFalse(critic.recurrent)
        self.assertEqual(actor(states)["action"]["logits"].shape, (4, 3))
        self.assertEqual(critic(states).shape, (4, 1))

        lstm = Mock(wraps=Encoder.layer_types["LSTM"])
        with patch.dict(Encoder.layer_types, RECURRENT=lstm):
            lstm_kwargs = {"lstm_hidden_dim": 8}
            lstm_critic = ValueCriticNetwork(obs_spec, "RECURRENT", lstm_kwargs)
        lstm.assert_called_once_with(6, lstm_hidden_dim=8)
        self.assertTrue(lstm_critic.recurrent)

    def test_actor_and_critic_accept_encoded_features(self):
        features = torch.randn(4, 6, requires_grad=True)
        model_kwargs = {
            "input_spec": 6,
            "action_spec": self.continuous,
            "layer_type": "MLP",
            "network_kwargs": {"mlp_hidden_dims": (8,)},
        }
        actor = DeterministicActorNetwork(**model_kwargs)
        critic = QCriticNetwork(**model_kwargs)
        self.assertIsNone(actor.encoder)
        self.assertIsNone(critic.encoder)

        actions = actor(features)
        values = critic(features, action=actions)
        self.assertEqual(actions["action"].shape, (4, 2))
        self.assertEqual(values.shape, (4, 1))
        values.sum().backward()
        self.assertIsNotNone(features.grad)

    def test_actor_network_arguments(self):
        obs_spec = {"state": {"shape": (6,)}}
        for actor_cls in (StochasticActorNetwork, DeterministicActorNetwork):
            with self.subTest(actor=actor_cls.__name__):
                with self.assertRaisesRegex(TypeError, "network_kwargs"):
                    actor_cls(obs_spec, self.continuous, "MLP")

        actor = StochasticActorNetwork(obs_spec, self.continuous, "MLP", {})
        self.assertEqual(actor.log_std_min, -20.0)
        self.assertEqual(actor.log_std_max, 2.0)

    def test_mlp_actor_outputs(self):
        states = {"state": torch.randn(4, 6)}
        feature_kwargs = {
            "input_spec": {"state": {"shape": (6,)}},
            "layer_type": "MLP",
            "network_kwargs": {"mlp_hidden_dims": (16, 8)},
        }
        discrete_actor_kwargs = {**feature_kwargs, "action_spec": self.discrete}
        discrete_actor = StochasticActorNetwork(**discrete_actor_kwargs)
        self.assertIsInstance(discrete_actor, Network)
        self.assertEqual(discrete_actor(states)["action"]["logits"].shape, (4, 3))

        continuous_kwargs = {**feature_kwargs, "action_spec": self.continuous}
        continuous_actor_kwargs = {
            **continuous_kwargs,
            "log_std_min": -1.0,
            "log_std_max": 0.5,
        }
        continuous_actor = StochasticActorNetwork(**continuous_actor_kwargs)
        params = continuous_actor(states)["action"]
        means, log_stds = params["mean"], params["log_std"]
        self.assertEqual(means.shape, (4, 2))
        self.assertEqual(log_stds.shape, (4, 2))
        self.assertTrue(torch.all(log_stds >= -1.0))
        self.assertTrue(torch.all(log_stds <= 0.5))

        deterministic_actor = DeterministicActorNetwork(**continuous_kwargs)
        self.assertIsInstance(deterministic_actor, Network)
        actions = deterministic_actor(states)["action"]
        self.assertEqual(actions.shape, (4, 2))
        self.assertTrue(torch.all(actions >= -1.0))
        self.assertTrue(torch.all(actions <= 1.0))

    def test_critic_network_arguments(self):
        obs_spec = {"state": {"shape": (6,)}}
        with self.assertRaisesRegex(TypeError, "network_kwargs"):
            ValueCriticNetwork(obs_spec, "MLP")

        critic_classes = (
            QCriticNetwork,
            QuantileCriticNetwork,
            DuelingQNetwork,
            CategoricalQNetwork,
        )
        for critic_cls in critic_classes:
            with self.subTest(critic=critic_cls.__name__):
                with self.assertRaisesRegex(TypeError, "network_kwargs"):
                    critic_cls(obs_spec, self.discrete, "MLP")

        quantiles = QuantileCriticNetwork(obs_spec, self.discrete, "MLP", {})
        categorical = CategoricalQNetwork(obs_spec, self.discrete, "MLP", {})
        self.assertEqual(quantiles.num_quantiles, 25)
        self.assertEqual(categorical.num_atoms, 51)

    def test_mlp_critic_outputs(self):
        states = {"state": torch.randn(4, 6)}
        actions = {"action": torch.randn(4, 2)}
        feature_kwargs = {
            "input_spec": {"state": {"shape": (6,)}},
            "layer_type": "MLP",
            "network_kwargs": {"mlp_hidden_dims": (16, 8)},
        }
        value_critic = ValueCriticNetwork(**feature_kwargs)
        self.assertIsInstance(value_critic, Network)
        self.assertEqual(value_critic(states).shape, (4, 1))

        continuous_q_kwargs = {**feature_kwargs, "action_spec": self.continuous}
        continuous_q_critic = QCriticNetwork(**continuous_q_kwargs)
        self.assertIsInstance(continuous_q_critic, Network)
        self.assertEqual(continuous_q_critic(states, action=actions).shape, (4, 1))

        discrete_q_kwargs = {**feature_kwargs, "action_spec": self.discrete}
        discrete_q_critic = QCriticNetwork(**discrete_q_kwargs)
        self.assertEqual(discrete_q_critic(states).shape, (4, 3))

        quantile_critic_kwargs = {**continuous_q_kwargs, "num_quantiles": 7}
        quantile_critic = QuantileCriticNetwork(**quantile_critic_kwargs)
        self.assertEqual(quantile_critic(states, action=actions).shape, (4, 1, 7))

    def test_cuda_graph_inference_on_cpu(self):
        obs_spec = {"state": {"shape": (4,)}}
        model = ValueCriticNetwork(obs_spec, "MLP", {}).eval()
        inference = CUDAGraphInference(model)
        state = {"state": torch.randn(2, 4)}

        torch.testing.assert_close(inference(state), model(state))
        self.assertIsNone(inference.graph)

    @unittest.skipUnless(torch.cuda.is_available(), "Graph capture requires CUDA")
    @torch.no_grad()
    def test_cuda_graph_replays_dict_observations(self):
        obs_spec = {"position": {"shape": (3,)}, "speed": {"shape": (2,)}}
        fields = {"position": None, "speed": None}
        settings = {"layer_type": "MLP", "network_kwargs": {"encoders": fields}}
        actor = StochasticActorNetwork(obs_spec, self.discrete, **settings)
        model = actor.cuda().eval()
        inference = CUDAGraphInference(model)
        state = {
            "position": torch.randn(2, 3, device="cuda"),
            "speed": torch.randn(2, 2, device="cuda"),
        }
        first = inference(state)
        graph = inference.graph
        self.assertIsNotNone(graph)

        # Only the second field has a different dtype.
        mismatch = {"position": state["position"] + 1, "speed": state["speed"].half()}
        with patch.object(model, "forward", wraps=model.forward) as forward:
            fallback = inference(mismatch)
            forward.assert_called_once_with(mismatch)
        static = inference.static_input
        torch.testing.assert_close(static["position"], mismatch["position"])
        torch.testing.assert_close(static["speed"], state["speed"])
        torch.testing.assert_close(fallback, model(mismatch))

        updated = {"speed": state["speed"] + 1, "position": state["position"] - 1}
        with patch.object(model, "forward", wraps=model.forward) as forward:
            replayed = inference(updated)
            forward.assert_not_called()
        torch.testing.assert_close(replayed, model(updated))
        torch.testing.assert_close(first, model(state))

        smaller = {"position": state["position"][:1], "speed": state["speed"][:1]}
        torch.testing.assert_close(inference(smaller), model(smaller))
        self.assertIs(inference.graph, graph)

    def test_single_observation_allows_implicit_selection(self):
        obs_spec = {"position": {"shape": (3,)}}
        states = {"position": torch.randn(5, 3)}
        encoder = Encoder(obs_spec, {})
        torch.testing.assert_close(encoder(states), states["position"])

        fusion = {"layer_type": "RECURRENT", "lstm_hidden_dim": 8}
        with patch.dict(Encoder.layer_types, RECURRENT=Encoder.layer_types["LSTM"]):
            recurrent = Encoder(obs_spec, fusion)
        expected = recurrent.fusion(states["position"])
        torch.testing.assert_close(recurrent(states), expected)

    def test_multiple_observations_require_explicit_fields(self):
        obs_spec = {
            "image": {"shape": (8, 8, 3)},
            "speed": {"shape": (2,)},
            "position": {"shape": (3,)},
        }
        with self.assertRaises(ValueError):
            ValueCriticNetwork(obs_spec, "MLP", {})
        with self.assertRaises(ValueError):
            Encoder(obs_spec, {"layer_type": "LSTM", "lstm_hidden_dim": 8})

        states = {
            "image": torch.randn(5, 8, 8, 3),
            "speed": torch.randn(5, 2),
            "position": torch.randn(5, 3),
        }
        encoder = Encoder(obs_spec, {"speed": None})
        torch.testing.assert_close(encoder(states), states["speed"])

        encoder = Encoder(obs_spec, {"position": None, "speed": None})
        expected = torch.cat([states["position"], states["speed"]], dim=-1)
        self.assertEqual(encoder.output_dim, 5)
        torch.testing.assert_close(encoder(states), expected)

    def test_feature_selection_and_fusion(self):
        obs_spec = {
            "position": {"shape": (3,)},
            "speed": {"shape": (2,)},
            "velocity": {"shape": (4,)},
        }
        states = {
            "velocity": torch.randn(5, 4),
            "speed": torch.randn(5, 2),
            "position": torch.randn(5, 3),
        }
        full = torch.cat([states[name] for name in obs_spec], dim=-1)
        all_fields = {"position": None, "speed": None, "velocity": None}
        critic = ValueCriticNetwork(obs_spec, "MLP", {"encoders": all_fields})
        self.assertFalse(critic.recurrent)
        expected = critic.output(critic.layers(full))
        torch.testing.assert_close(critic(states), expected)

        fields = {"velocity": None, "position": None}
        encoder = Encoder(obs_spec, fields)
        selected = torch.cat([states[name] for name in fields], dim=-1)
        torch.testing.assert_close(encoder(states), selected)
        self.assertEqual(encoder.output_dim, 7)
        self.assertEqual(list(encoder.parameters()), [])

        config = {
            "velocity": {"layer_type": "MLP", "mlp_hidden_dims": (8,)},
            "position": None,
            "layer_type": "MLP",
            "mlp_hidden_dims": (12,),
        }
        encoder = Encoder(obs_spec, config)
        self.assertIsInstance(encoder.layers["velocity"], Encoder.layer_types["MLP"])
        self.assertIsInstance(encoder.fusion, Encoder.layer_types["MLP"])
        encoded = encoder.layers["velocity"](states["velocity"])
        combined = torch.cat([encoded, states["position"]], dim=-1)
        torch.testing.assert_close(encoder(states), encoder.fusion(combined))
        self.assertEqual(encoder.output_dim, 12)
        self.assertIn("layer_type", config["velocity"])
        self.assertIn("layer_type", config)

        fusion = {"layer_type": "LSTM", "lstm_hidden_dim": 8}
        recurrent = Encoder(obs_spec, {**all_fields, **fusion})
        self.assertIsInstance(recurrent.fusion, Encoder.layer_types["LSTM"])
        self.assertTrue(recurrent.recurrent)
        torch.testing.assert_close(recurrent(states), recurrent.fusion(full))

    def test_mixed_action_heads_and_joint_q_values(self):
        obs_spec = {"state": {"shape": (4,)}}
        states = {"state": torch.randn(5, 4)}
        action_spec = {
            "turn": {"type": "discrete", "n": 3},
            "move": {"type": "continuous", "shape": (2, 3)},
            "attack": {"type": "discrete", "n": 2},
            "force": {"type": "continuous", "shape": ()},
        }
        model_kwargs = {
            "input_spec": obs_spec,
            "action_spec": action_spec,
            "layer_type": "MLP",
            "network_kwargs": {},
        }
        actor = StochasticActorNetwork(**model_kwargs)
        params = actor(states)
        self.assertEqual(params["turn"]["logits"].shape, (5, 3))
        self.assertEqual(params["attack"]["logits"].shape, (5, 2))
        for key in ("mean", "log_std"):
            self.assertEqual(params["move"][key].shape, (5, 2, 3))
            self.assertEqual(params["force"][key].shape, (5,))

        actions = {"force": torch.randn(5), "move": torch.randn(5, 2, 3)}
        critic = QCriticNetwork(**model_kwargs)
        self.assertEqual(critic.continuous_fields, {"move": 2, "force": 0})
        move = actions["move"].flatten(1)
        inputs = [states["state"], move, actions["force"][:, None]]
        expected = critic.output(critic.layers(torch.cat(inputs, dim=-1)))
        values = critic(states, action=actions)
        self.assertEqual(values.shape, (5, 6))
        torch.testing.assert_close(values, expected)

        quantiles = QuantileCriticNetwork(**model_kwargs, num_quantiles=7)
        self.assertEqual(quantiles(states, action=actions).shape, (5, 6, 7))

    def test_q_critics_append_actions_after_observation_encoding(self):
        obs_spec = {"position": {"shape": (3,)}, "speed": {"shape": (2,)}}
        states = {"position": torch.randn(4, 3), "speed": torch.randn(4, 2)}
        actions = {"action": torch.randn(4, 2)}
        encoders = {
            "position": None,
            "speed": None,
            "layer_type": "MLP",
            "mlp_hidden_dims": (8,),
        }
        network_kwargs = {"encoders": encoders, "mlp_hidden_dims": (16,)}

        for network_cls in (QCriticNetwork, QuantileCriticNetwork):
            with self.subTest(network=network_cls.__name__):
                critic = network_cls(obs_spec, self.continuous, "MLP", network_kwargs)
                encoded = critic.encoder(states)
                joint = torch.cat([encoded, actions["action"]], dim=-1)
                self.assertEqual(critic.layers[0].in_features, 10)
                expected = critic._forward_head(critic.layers(joint))
                torch.testing.assert_close(critic(states, action=actions), expected)

    @torch.no_grad()
    def test_independent_actor_and_critic_encoders(self):
        obs_spec = {"state": {"shape": (3,)}, "speed": {"shape": (2,)}}
        bounds = {"low": -1.0, "high": 1.0}
        action_spec = {"action": {**self.continuous["action"], **bounds}}
        head = {"layer_type": "MLP", "mlp_hidden_dims": (8,)}
        actor = {"state": None, "layer_type": "MLP", "mlp_hidden_dims": (4,)}
        critic = {"speed": None, "layer_type": "MLP", "mlp_hidden_dims": (5,)}
        network = {
            "actor": {**head, "encoders": actor},
            "critic": {**head, "encoders": critic},
        }
        network_args = (obs_spec, action_spec, network)
        states = {"state": torch.randn(2, 3), "speed": torch.randn(2, 2)}
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        for algorithm in (ddpg, ppo):
            with (
                self.subTest(algorithm=algorithm.__name__),
                tempfile.TemporaryDirectory() as ckpt_dir,
                patch.multiple(torch, **settings),
            ):
                learner_class = algorithm.Learner.__ray_metadata__.modified_class
                learner = learner_class(*network_args, ckpt_dir=ckpt_dir)
                policy = algorithm.Policy(*network_args)
                policy.set_weights(learner.get_weights(), learner.get_version())
                self.assertIsNot(learner.actor.encoder, learner.critic.encoder)
                self.assertEqual(learner.critic.encoder.output_dim, 5)
                self.assertEqual(policy.actor.encoder.output_dim, 4)
                torch.testing.assert_close(policy.actor(states), learner.actor(states))

    def test_dqn_uint8_images_match_float_inputs(self):
        shape = (8, 8, 2)
        obs_spec = {"image": {"shape": shape, "dtype": np.uint8}}
        action_spec = {"turn": self.discrete["action"]}
        network = {
            "layer_type": "CNN",
            "conv_layers": ((4, 3, 1, 0),),
            "conv_hidden_dims": (8,),
        }
        learner_class = dqn.Learner.__ray_metadata__.modified_class
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            patch.multiple(torch, **settings),
        ):
            learner = learner_class(obs_spec, action_spec, network, ckpt_dir=ckpt_dir)

        policy = dqn.Policy(obs_spec, action_spec, network)
        policy.set_weights(learner.get_weights())
        images = np.arange(256, dtype=np.uint8).reshape(2, *shape)
        states = {"image": images}
        with torch.no_grad():
            values = learner.q_eval({"image": torch.from_numpy(images).float()})
            greedy_values, indices = values.max(dim=-1)
        actions = policy.choose_action(states)["env_action"]
        np.testing.assert_array_equal(actions["turn"], indices.numpy(), strict=True)

        batch = {
            "states": states,
            "next_states": {"image": images[::-1].copy()},
            "actions": actions,
            "rewards": np.zeros(2, dtype=np.float32),
            "terminals": np.zeros(2, dtype=np.bool_),
        }
        targets = learner.gamma * greedy_values.flip(0)
        expected = torch.nn.functional.smooth_l1_loss(greedy_values, targets)
        result = learner.learn(batch)
        self.assertAlmostEqual(result["log"]["loss"], expected.item(), places=6)

    def test_dqn_joint_action_survives_reordered_replay_fields(self):
        obs_spec = {"state": {"shape": (4,)}}
        action_spec = {
            "turn": {"type": "discrete", "n": 3},
            "attack": {"type": "discrete", "n": 2},
        }
        network = {"layer_type": "MLP", "mlp_hidden_dims": (8,)}
        learner_class = dqn.Learner.__ray_metadata__.modified_class
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            patch.multiple(torch, **settings),
        ):
            learner = learner_class(obs_spec, action_spec, network, ckpt_dir=ckpt_dir)
        with torch.no_grad():
            learner.q_eval.output.weight.zero_()
            learner.q_eval.output.bias.zero_()
            learner.q_eval.output.bias[4] = 1.0

        policy = dqn.Policy(obs_spec, action_spec, network)
        policy.set_weights(learner.get_weights(), learner.get_version())
        states = {"state": np.zeros((2, 4), dtype=np.float32)}
        actions = policy.choose_action(states)["env_action"]
        np.testing.assert_array_equal(actions["turn"], [2, 2])
        np.testing.assert_array_equal(actions["attack"], [0, 0])

        batch = {
            "states": states,
            "next_states": states,
            "actions": {"attack": actions["attack"], "turn": actions["turn"]},
            "rewards": np.zeros(2, dtype=np.float32),
            "terminals": np.ones(2, dtype=np.bool_),
        }
        result = learner.learn(batch)
        self.assertAlmostEqual(result["log"]["loss"], 0.5)

    @staticmethod
    def _action_distribution(spec, params):
        if spec["type"] == "discrete":
            return torch.distributions.Categorical(logits=params["logits"])
        normal = torch.distributions.Normal(params["mean"], params["log_std"].exp())
        return torch.distributions.Independent(normal, len(spec["shape"]))

    def test_ppo_single_action_log_probs_and_entropy(self):
        obs_spec = {"state": {"shape": (2,)}}
        states = {"state": torch.tensor([[1.0, -1.0], [0.5, 1.0]])}
        head = {"layer_type": "MLP", "mlp_hidden_dims": (8,)}
        network = {"actor": head, "critic": head}
        move = {"type": "continuous", "low": -2.0, "high": 3.0}
        specs = [self.discrete["action"]]
        specs.extend({**move, "shape": shape} for shape in ((), (2,), (2, 3)))
        learner_class = ppo.Learner.__ray_metadata__.modified_class
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        for spec in specs:
            action_spec = {"move": spec}
            with (
                self.subTest(spec=spec),
                tempfile.TemporaryDirectory() as ckpt_dir,
                patch.multiple(torch, **settings),
            ):
                args = (obs_spec, action_spec, network)
                learner = learner_class(*args, ckpt_dir=ckpt_dir)
                policy = ppo.Policy(*args)
                policy.set_weights(learner.get_weights())
                decision = policy.sample_action(states)
                action = torch.from_numpy(decision["action"]["move"])
                sampled = torch.from_numpy(decision["extra_data"]["log_probs"])

                output = learner.actor(states)
                dist = self._action_distribution(spec, output["move"])
                result = learner._evaluate_action(output, {"move": action})
                expected = dist.log_prob(action)
                torch.testing.assert_close(sampled, expected)
                torch.testing.assert_close(result["log_probs"], expected)
                torch.testing.assert_close(result["dist_entropy"], dist.entropy())
                self.assertTrue(result["log_probs"].requires_grad)
                self.assertTrue(result["dist_entropy"].requires_grad)

    @torch.no_grad()
    def test_mixed_action_sampling_matches_torch_distributions(self):
        obs_spec = {"position": {"shape": (3,)}, "speed": {"shape": (2,)}}
        fields = {"position": None, "speed": None}
        head = {"layer_type": "MLP", "mlp_hidden_dims": (8,), "encoders": fields}
        move = {"type": "continuous", "shape": (2, 3), "low": -2.0, "high": 3.0}
        force = {"type": "continuous", "shape": (), "low": 0.0, "high": 4.0}
        mixed = {"turn": self.discrete["action"], "move": move}
        cases = (
            (ppo, mixed),
            (impala, {"force": force, **mixed}),
            (sac, mixed),
            (tqc, {"move": move, "force": force}),
        )
        for algorithm, action_spec in cases:
            with (
                self.subTest(algorithm=algorithm.__name__),
                torch.random.fork_rng(devices=[]),
            ):
                torch.manual_seed(53)
                policy = algorithm.Policy(obs_spec, action_spec, {"actor": head})
                states = {"speed": torch.randn(4, 2), "position": torch.randn(4, 3)}
                output = policy.actor(states)
                with torch.random.fork_rng(devices=[]):
                    decision = policy.sample_action(states)
                    sampled_rng = torch.get_rng_state()

                normalized = algorithm in (sac, tqc)
                joint = torch.zeros(4)
                for name, spec in action_spec.items():
                    dist = self._action_distribution(spec, output[name])
                    value = dist.sample()
                    joint += dist.log_prob(value)
                    actual = decision["action"][name]
                    self.assertEqual(actual.shape, (4, *spec["shape"]))
                    stored = value
                    if spec["type"] == "continuous":
                        if normalized:
                            stored = value.tanh()
                        scale = (spec["high"] - spec["low"]) / 2
                        value = spec["low"] + (value.tanh() + 1) * scale
                    np.testing.assert_array_equal(actual, stored.numpy(), strict=True)
                    env_action = torch.from_numpy(decision["env_action"][name])
                    torch.testing.assert_close(env_action, value)

                self.assertTrue(torch.equal(sampled_rng, torch.get_rng_state()))
                if normalized:
                    self.assertEqual(decision["extra_data"], {})
                else:
                    sampled = torch.from_numpy(decision["extra_data"]["log_probs"])
                    torch.testing.assert_close(sampled, joint)

    @torch.no_grad()
    def test_ppo_sampling_at_log_std_limits(self):
        obs_spec = {"state": {"shape": (1,)}}
        move = {**self.continuous["action"], "low": -1.0, "high": 1.0}
        head = {"layer_type": "MLP", "mlp_hidden_dims": (4,)}
        states = {"state": torch.tensor([[0.0], [1.0]])}
        for limit in (-20.0, 2.0):
            with self.subTest(log_std=limit):
                actor = {**head, "log_std_min": limit, "log_std_max": limit}
                policy = ppo.Policy(obs_spec, {"move": move}, {"actor": actor})
                decision = policy.sample_action(states)
                values = torch.from_numpy(decision["action"]["move"])
                log_probs = torch.from_numpy(decision["extra_data"]["log_probs"])
                params = policy.actor(states)["move"]
                self.assertTrue((params["log_std"] == limit).all())
                dist = self._action_distribution(move, params)
                self.assertTrue(torch.isfinite(values).all())
                self.assertTrue(torch.isfinite(log_probs).all())
                torch.testing.assert_close(log_probs, dist.log_prob(values))

    def test_ppo_lstm_replays_joint_action_log_probs(self):
        obs_spec = {"state": {"shape": (2,), "dtype": np.float32}}
        action_spec = {
            "turn": {"type": "discrete", "shape": (), "dtype": np.int64, "n": 3},
            "move": {
                "type": "continuous",
                "shape": (2,),
                "dtype": np.float32,
                "low": -2.0,
                "high": 3.0,
            },
        }
        head = {"layer_type": "MLP", "mlp_hidden_dims": (16,)}
        encoders = {"layer_type": "LSTM", "lstm_hidden_dim": 4}
        network = {"actor": {**head, "encoders": encoders}, "critic": head}
        learner_class = ppo.Learner.__ray_metadata__.modified_class
        settings = {"set_num_threads": Mock(), "set_num_interop_threads": Mock()}
        with (
            tempfile.TemporaryDirectory() as ckpt_dir,
            patch.multiple(torch, **settings),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(7)
            learner_kwargs = {"ckpt_dir": ckpt_dir, "k_epochs": 1}
            learner = learner_class(obs_spec, action_spec, network, **learner_kwargs)
        policy = ppo.Policy(obs_spec, action_spec, network)
        policy.set_weights(learner.get_weights(), learner.get_version())
        obs = {"state": np.array([1, -1], dtype=np.float32)}
        env = Mock()
        env.reset.return_value = (obs, {})
        env.step.side_effect = [
            (obs, 1.0, False, False, {}),
            (obs, 2.0, False, True, {}),
            (obs, 3.0, False, False, {}),
            (obs, 4.0, True, False, {}),
        ]
        collection = CollectionLoop(lambda: env)
        collection.run(policy, 1)
        for state in collection.hidden_states:
            self.assertFalse(state.requires_grad)
            self.assertFalse(state.is_inference())
        rollout = collection.run(policy, 3)
        buffer_kwargs = {"batch_size": 3, "collection_fragment_length": 3}
        memory = RolloutBuffer(obs_spec, action_spec, **buffer_kwargs)
        memory.add({**rollout, "version": 0})
        batch = memory.get_batch(rank=0, world_size=1)

        states = {"state": torch.from_numpy(batch["states"]["state"])}
        dones = torch.from_numpy(batch["dones"])
        initial = batch["initial_hidden_states"]
        with torch.no_grad():
            output = learner._actor_outputs(states, dones, initial)
            actions = {}
            for name, values in batch["actions"].items():
                actions[name] = torch.from_numpy(values[0])
            turn = torch.distributions.Categorical(logits=output["turn"]["logits"])
            move = output["move"]
            dist = torch.distributions.Normal(move["mean"], move["log_std"].exp())
            move_log_prob = dist.log_prob(actions["move"]).sum(-1)
            expected = turn.log_prob(actions["turn"]) + move_log_prob
            result = learner._evaluate_action(output, actions)
            sampled = torch.from_numpy(batch["log_probs"][0])
            torch.testing.assert_close(result["log_probs"], expected)
            torch.testing.assert_close(sampled, expected)

        weight = learner.actor.encoder.fusion.lstm.weight_hh_l0
        previous = weight.detach().clone()
        result = learner.learn(batch)
        self.assertEqual(result["trained_samples"], 3)
        self.assertAlmostEqual(result["log"]["approx_kl"], 0.0)
        self.assertFalse(torch.equal(weight, previous))

    def test_reset_hidden_states(self):
        hidden = torch.ones(2, 3, 4)
        cell = torch.full_like(hidden, 2)
        states = (hidden.clone(), cell.clone())

        reset = Network.reset_hidden_states(states)
        zeros = torch.zeros_like(hidden)
        torch.testing.assert_close(reset, (zeros, zeros))

        partial = Network.reset_hidden_states(states, rows=[1])
        mask = torch.tensor([1, 0, 1]).view(1, 3, 1)
        torch.testing.assert_close(partial, (hidden * mask, cell * mask))
        torch.testing.assert_close(states, (hidden, cell))

    @torch.no_grad()
    def test_lstm_sequence_matches_stepwise_inference(self):
        states = torch.randn(3, 2, 6)
        actions = torch.randn(3, 2, 2)
        obs_spec = {"state": {"shape": (6,)}}
        lstm = {"lstm_hidden_dim": 8, "lstm_num_layers": 2}
        feature_kwargs = {
            "input_spec": obs_spec,
            "layer_type": "LSTM",
            "network_kwargs": lstm,
        }
        encoders = {"state": {"layer_type": "MLP", "mlp_hidden_dims": (4,)}}
        encoded_kwargs = {"network_kwargs": {**lstm, "encoders": encoders}}
        critic_kwargs = {
            "input_spec": obs_spec,
            "action_spec": self.continuous,
            "layer_type": "MLP",
            "network_kwargs": {"encoders": {"layer_type": "LSTM", **lstm}},
        }
        action_kwargs = {"action_spec": {"action": {"type": "discrete", "n": 2}}}
        continuous_kwargs = {"action_spec": self.continuous}
        quantile_kwargs = {**action_kwargs, "num_quantiles": 5}
        continuous_quantiles = {**continuous_kwargs, "num_quantiles": 5}
        categorical_kwargs = {**action_kwargs, "num_atoms": 7}
        network_cases = (
            (StochasticActorNetwork, action_kwargs, (3, 2)),
            (StochasticActorNetwork, continuous_kwargs, (3, 2)),
            (DeterministicActorNetwork, continuous_kwargs, (3, 2)),
            (ValueCriticNetwork, {"input_spec": {"state": {"shape": (2, 6)}}}, (3, 1)),
            (ValueCriticNetwork, encoded_kwargs, (3, 1)),
            (QCriticNetwork, continuous_kwargs, (3, 1)),
            (QuantileCriticNetwork, continuous_quantiles, (3, 1, 5)),
            (QCriticNetwork, critic_kwargs, (3, 1)),
            (QuantileCriticNetwork, {**critic_kwargs, "num_quantiles": 5}, (3, 1, 5)),
            (QCriticNetwork, action_kwargs, (3, 2)),
            (DuelingQNetwork, action_kwargs, (3, 2)),
            (CategoricalQNetwork, categorical_kwargs, (3, 2, 7)),
            (QuantileCriticNetwork, quantile_kwargs, (3, 2, 5)),
        )
        for network_cls, kwargs, shape in network_cases:
            with self.subTest(network=network_cls.__name__, kwargs=kwargs):
                model_kwargs = {**feature_kwargs, **kwargs}
                network = network_cls(**model_kwargs)
                self.assertTrue(network.recurrent)
                sequence = first_args = last_args = {}
                if isinstance(network, QCriticNetwork) and network.continuous_dim:
                    sequence = {"action": {"action": actions}}
                    first_args = {"action": {"action": actions[:, 0]}}
                    last_args = {"action": {"action": actions[:, 1]}}

                output, hidden_states = network({"state": states}, **sequence)
                self.assertIsInstance(hidden_states, tuple)
                hidden, cell = hidden_states
                self.assertEqual(hidden.shape, (2, 3, 8))
                self.assertEqual(cell.shape, (2, 3, 8))
                if network_cls is StochasticActorNetwork:
                    params = output["action"]
                    if "logits" in params:
                        self.assertEqual(params["logits"].shape, shape)
                    else:
                        mean, log_std = params["mean"], params["log_std"]
                        self.assertEqual(mean.shape, shape)
                        self.assertEqual(log_std.shape, shape)
                elif network_cls is DeterministicActorNetwork:
                    self.assertEqual(output["action"].shape, shape)
                else:
                    self.assertEqual(output.shape, shape)

                _, first_states = network({"state": states[:, 0]}, **first_args)
                last_state = {"state": states[:, 1]}
                last_step = network(last_state, hidden_states=first_states, **last_args)
                torch.testing.assert_close(last_step, (output, hidden_states))

    def test_cnn_network_outputs(self):
        state_dim = (8, 8, 3)
        states = {"image": torch.randn(2, *state_dim)}
        actions = {"action": torch.randn(2, 2)}
        network_kwargs = {
            "conv_layers": ((4, 3, 1, 0),),
            "conv_hidden_dims": (8,),
        }

        obs_spec = {"image": {"shape": state_dim}}
        actor_kwargs = {
            "input_spec": obs_spec,
            "action_spec": self.continuous,
            "layer_type": "CNN",
            "network_kwargs": network_kwargs,
        }
        actor = StochasticActorNetwork(**actor_kwargs)
        params = actor(states)["action"]
        means, log_stds = params["mean"], params["log_std"]
        self.assertEqual(means.shape, (2, 2))
        self.assertEqual(log_stds.shape, (2, 2))

        value_critic_kwargs = {
            "input_spec": obs_spec,
            "layer_type": "CNN",
            "network_kwargs": network_kwargs,
        }
        value_critic = ValueCriticNetwork(**value_critic_kwargs)
        self.assertEqual(value_critic(states).shape, (2, 1))

        encoders = {"image": {"layer_type": "CNN", **network_kwargs}}
        q_critic_kwargs = {
            "input_spec": obs_spec,
            "action_spec": self.continuous,
            "layer_type": "MLP",
            "network_kwargs": {"encoders": encoders},
        }
        q_critic = QCriticNetwork(**q_critic_kwargs)
        self.assertEqual(q_critic(states, action=actions).shape, (2, 1))

        quantile_critic_kwargs = {**q_critic_kwargs, "num_quantiles": 5}
        quantile_critic = QuantileCriticNetwork(**quantile_critic_kwargs)
        self.assertEqual(quantile_critic(states, action=actions).shape, (2, 1, 5))

    def test_q_network_outputs(self):
        mlp_states = torch.randn(4, 6)
        cnn_states = torch.randn(2, 8, 8, 3)
        network_kwargs = {
            "conv_layers": ((4, 3, 1, 0),),
            "conv_hidden_dims": (8,),
        }

        network_cases = (
            (QCriticNetwork, {}, (4, 3), (2, 3)),
            (DuelingQNetwork, {}, (4, 3), (2, 3)),
            (CategoricalQNetwork, {"num_atoms": 5}, (4, 3, 5), (2, 3, 5)),
            (QuantileCriticNetwork, {"num_quantiles": 7}, (4, 3, 7), (2, 3, 7)),
        )

        for network_cls, kwargs, mlp_shape, cnn_shape in network_cases:
            with self.subTest(network=network_cls.__name__, layer_type="MLP"):
                mlp_kwargs = {
                    "input_spec": {"state": {"shape": (6,)}},
                    "action_spec": self.discrete,
                    "layer_type": "MLP",
                    "network_kwargs": {"mlp_hidden_dims": (16, 8)},
                    **kwargs,
                }
                with patch("omnirl.networks.critics.nn", wraps=torch.nn) as layers:
                    network = network_cls(**mlp_kwargs)
                modules = network.output.modules()
                count = sum(isinstance(layer, torch.nn.Linear) for layer in modules)
                self.assertEqual(layers.Linear.call_count, count)
                self.assertEqual(network({"state": mlp_states}).shape, mlp_shape)

            with self.subTest(network=network_cls.__name__, layer_type="CNN"):
                cnn_kwargs = {
                    "input_spec": {"image": {"shape": (8, 8, 3)}},
                    "action_spec": self.discrete,
                    "layer_type": "CNN",
                    "network_kwargs": network_kwargs,
                    **kwargs,
                }
                network = network_cls(**cnn_kwargs)
                self.assertEqual(network({"image": cnn_states}).shape, cnn_shape)

        dueling_kwargs = {
            "input_spec": {"state": {"shape": (6,)}},
            "action_spec": self.discrete,
            "layer_type": "MLP",
            "network_kwargs": {"mlp_hidden_dims": (16, 8)},
        }
        dueling_network = DuelingQNetwork(**dueling_kwargs).double()
        mlp_states = mlp_states.double()
        features = dueling_network.layers(mlp_states)
        state_values = dueling_network.output["V"](features)
        advantages = dueling_network.output["A"](features)
        q_values = dueling_network({"state": mlp_states})

        mean_advantages = advantages.mean(dim=-1, keepdim=True)
        expected_q_values = state_values + advantages - mean_advantages
        mean_q_values = q_values.mean(dim=-1, keepdim=True)

        self.assertTrue(torch.allclose(q_values, expected_q_values))
        self.assertTrue(torch.allclose(mean_q_values, state_values))

    def test_impala_cnn_features_and_gradients(self):
        state_dim = (64, 64, 3)
        images = torch.randint(256, (2, *state_dim), dtype=torch.uint8)
        encoder = ImpalaCNN(state_dim)
        features = encoder(images / 255.0)
        self.assertEqual(encoder.output_dim, 256)
        self.assertEqual(features.shape, (2, 256))
        self.assertEqual(encoder.projection[0].in_features, 32 * 8 * 8)

        raw_encoder = ImpalaCNN(state_dim, normalize_images=True)
        raw_encoder.load_state_dict(encoder.state_dict())
        torch.testing.assert_close(raw_encoder(images), features)

        features.sum().backward()
        gradient = encoder.stages[0][0].weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_impala_cnn_network_outputs(self):
        state_dim = (15, 17, 6)
        states = {"image": torch.rand(2, *state_dim)}
        network_kwargs = {
            "stage_channels": (4, 8),
            "blocks_per_stage": (1, 2),
            "impala_hidden_dims": (16, 8),
        }
        obs_spec = {"image": {"shape": state_dim}}
        feature_kwargs = {"input_spec": obs_spec, "network_kwargs": network_kwargs}
        action_kwargs = {"action_spec": self.discrete}
        network_cases = (
            (StochasticActorNetwork, "IMPALA_CNN", action_kwargs, (2, 3)),
            (ValueCriticNetwork, "IMPALA-CNN", {}, (2, 1)),
            (QCriticNetwork, "ImpalaCNN", action_kwargs, (2, 3)),
        )
        for network_cls, layer_type, kwargs, shape in network_cases:
            with self.subTest(network=network_cls.__name__):
                model_kwargs = {**feature_kwargs, "layer_type": layer_type, **kwargs}
                network = network_cls(**model_kwargs)
                self.assertIsInstance(network.layers, ImpalaCNN)
                self.assertEqual(network.layers.output_dim, 8)
                output = network(states)
                if network_cls is StochasticActorNetwork:
                    output = output["action"]["logits"]
                self.assertEqual(output.shape, shape)

    def test_resnet_network_outputs(self):
        state_dim = (32, 32, 3)
        states = {"image": torch.randn(2, *state_dim)}
        actions = {"action": torch.randn(2, 2)}
        network_kwargs = {
            "stem_channels": 8,
            "stage_channels": (8, 16),
            "blocks_per_stage": (1, 1),
            "resnet_hidden_dims": (32,),
        }

        obs_spec = {"image": {"shape": state_dim}}
        feature_kwargs = {
            "input_spec": obs_spec,
            "layer_type": "RESNET",
            "network_kwargs": network_kwargs,
        }
        actor = StochasticActorNetwork(action_spec=self.discrete, **feature_kwargs)
        self.assertEqual(actor(states)["action"]["logits"].shape, (2, 3))

        continuous_kwargs = {**feature_kwargs, "action_spec": self.continuous}
        deterministic_actor = DeterministicActorNetwork(**continuous_kwargs)
        self.assertEqual(deterministic_actor(states)["action"].shape, (2, 2))

        value_critic = ValueCriticNetwork(**feature_kwargs)
        self.assertEqual(value_critic(states).shape, (2, 1))

        encoders = {"image": {"layer_type": "RESNET", **network_kwargs}}
        critic_kwargs = {
            "input_spec": obs_spec,
            "action_spec": self.continuous,
            "layer_type": "MLP",
            "network_kwargs": {"encoders": encoders},
        }
        q_critic = QCriticNetwork(**critic_kwargs)
        self.assertEqual(q_critic(states, action=actions).shape, (2, 1))

        discrete_q_critic = QCriticNetwork(action_spec=self.discrete, **feature_kwargs)
        self.assertEqual(discrete_q_critic(states).shape, (2, 3))

        quantile_critic_kwargs = {**critic_kwargs, "num_quantiles": 5}
        quantile_critic = QuantileCriticNetwork(**quantile_critic_kwargs)
        self.assertEqual(quantile_critic(states, action=actions).shape, (2, 1, 5))

        network_cases = (
            (QCriticNetwork, {}, (2, 3)),
            (DuelingQNetwork, {}, (2, 3)),
            (CategoricalQNetwork, {"num_atoms": 5}, (2, 3, 5)),
            (QuantileCriticNetwork, {"num_quantiles": 7}, (2, 3, 7)),
        )
        for network_cls, kwargs, expected_shape in network_cases:
            with self.subTest(network=network_cls.__name__):
                model_kwargs = {**feature_kwargs, **kwargs}
                network = network_cls(action_spec=self.discrete, **model_kwargs)
                self.assertEqual(network(states).shape, expected_shape)

    def test_network_checkpoint_roundtrip(self):
        feature_kwargs = {
            "input_spec": {"state": {"shape": (4,)}},
            "layer_type": "MLP",
            "network_kwargs": {"mlp_hidden_dims": (8, 8)},
        }
        discrete = {"action": {"type": "discrete", "n": 2}}
        continuous_kwargs = {**feature_kwargs, "action_spec": self.continuous}
        discrete_kwargs = {**feature_kwargs, "action_spec": discrete}
        cnn = {"conv_layers": ((4, 3, 1, 0),), "conv_hidden_dims": (8,)}
        image_spec = {"image": {"shape": (8, 8, 3)}}
        cnn_kwargs = {
            "input_spec": image_spec,
            "layer_type": "CNN",
            "network_kwargs": cnn,
        }
        cnn_actor_kwargs = {**cnn_kwargs, "action_spec": discrete}
        cnn_deterministic_kwargs = {**cnn_kwargs, "action_spec": self.continuous}
        cnn_critic_kwargs = {
            "input_spec": image_spec,
            "action_spec": self.continuous,
            "layer_type": "MLP",
            "network_kwargs": {"encoders": {"image": {"layer_type": "CNN", **cnn}}},
        }
        states = {"state": torch.randn(4, 4)}
        actions = {"action": {"action": torch.randn(4, 2)}}
        images = {"image": torch.randn(2, 8, 8, 3)}
        image_actions = {"action": {"action": torch.randn(2, 2)}}
        network_cases = (
            (StochasticActorNetwork, continuous_kwargs, states, {}),
            (QCriticNetwork, continuous_kwargs, states, actions),
            (QCriticNetwork, discrete_kwargs, states, {}),
            (StochasticActorNetwork, cnn_actor_kwargs, images, {}),
            (DeterministicActorNetwork, cnn_deterministic_kwargs, images, {}),
            (QCriticNetwork, cnn_critic_kwargs, images, image_actions),
        )
        for network_cls, kwargs, inputs, extra in network_cases:
            network_name = network_cls.__name__
            layer_type = kwargs["layer_type"]
            with self.subTest(network=network_name, layer_type=layer_type):
                network = network_cls(**kwargs)
                with io.BytesIO() as checkpoint:
                    torch.save(network.state_dict(), checkpoint)
                    checkpoint.seek(0)
                    weights = torch.load(checkpoint, weights_only=True)

                restored = network_cls(**kwargs)
                restored.load_state_dict(weights)
                expected = network(inputs, **extra)
                torch.testing.assert_close(restored(inputs, **extra), expected)


if __name__ == "__main__":
    unittest.main()
