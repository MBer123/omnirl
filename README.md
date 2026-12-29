# OmniRL

English | [简体中文](https://github.com/MBer123/omnirl/blob/main/README.zh-CN.md)

OmniRL is a distributed reinforcement learning framework built on Python, Ray, and PyTorch. It provides a common runtime for asynchronous sampling, replay and rollout storage, distributed learning, versioned weight synchronization, evaluation, logging, and checkpoint recovery. The framework includes 13 value-based and actor-critic algorithms for discrete and continuous control.

## Architecture

```text
Environment Collection ──► Samplers ──► Memory ──► Learners ──► WeightStore
                               ▲                                     │
                               └───────── Algorithm Policy ◄─────────┘

Environment Evaluation ◄── Evaluators ◄── Algorithm Policy ◄── WeightStore
```

- `omnirl.runtime` orchestrates Ray actors for sampling, learning, evaluation, and versioned weight synchronization.
- `omnirl.buffers` provides rollout, replay, and prioritized replay storage.
- `omnirl.algorithms` contains algorithm-specific learners and inference policies.
- `omnirl.networks` contains reusable network architectures for value-based and actor-critic algorithms.
- `omnirl.envs` owns environment construction, specifications, collection and evaluation loops, and metric aggregation.

Every algorithm package exposes the same `Learner`, `Policy`, and `Memory` interface. The runtime connects these components to the selected environment backend, keeping algorithm and environment implementations independent.

## Implemented Algorithms

| Algorithm | Family | Action space |
| --- | --- | --- |
| ✅ [Deep Q-Network (DQN)](https://arxiv.org/abs/1312.5602) | Value-based, off-policy | Discrete |
| ✅ [Double Deep Q-Network (DDQN)](https://arxiv.org/abs/1509.06461) | Value-based, off-policy | Discrete |
| ✅ [Dueling Double Deep Q-Network (Dueling DQN)](https://arxiv.org/abs/1511.06581) | Value-based, off-policy | Discrete |
| ✅ [Prioritized Experience Replay Deep Q-Network (PER-DQN)](https://arxiv.org/abs/1511.05952) | Value-based, off-policy | Discrete |
| ✅ [Categorical 51-Atom Deep Q-Network (C51)](https://arxiv.org/abs/1707.06887) | Distributional value-based, off-policy | Discrete |
| ✅ [Quantile Regression Deep Q-Network (QR-DQN)](https://arxiv.org/abs/1710.10044) | Distributional value-based, off-policy | Discrete |
| ✅ [Advantage Actor-Critic (A2C)](https://arxiv.org/abs/1602.01783) | Actor-critic, on-policy | Discrete / Continuous |
| ✅ [Proximal Policy Optimization (PPO)](https://arxiv.org/abs/1707.06347) | Actor-critic, on-policy | Discrete / Continuous |
| ✅ [Importance Weighted Actor-Learner Architectures (IMPALA)](https://arxiv.org/abs/1802.01561) | Actor-critic, off-policy | Discrete / Continuous |
| ✅ [Deep Deterministic Policy Gradient (DDPG)](https://arxiv.org/abs/1509.02971) | Actor-critic, off-policy | Continuous |
| ✅ [Twin Delayed Deep Deterministic Policy Gradient (TD3)](https://arxiv.org/abs/1802.09477) | Actor-critic, off-policy | Continuous |
| ✅ [Soft Actor-Critic (SAC)](https://arxiv.org/abs/1801.01290) | Actor-critic, off-policy | Discrete / Continuous |
| ✅ [Truncated Quantile Critics (TQC)](https://arxiv.org/abs/2005.04269) | Distributional actor-critic, off-policy | Continuous |

## Installation

OmniRL supports Python 3.10–3.12. Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux and macOS:

```bash
source .venv/bin/activate
```

Install OmniRL and its shared dependencies:

```bash
python -m pip install --upgrade pip
pip install omnirl-framework
```

The PyPI distribution is named `omnirl-framework`; the Python import package remains `omnirl`. Install the Gymnasium dependency:

```bash
pip install "gymnasium>=1.3,<2"
```

The following command installs the extras for all Gymnasium examples.

```bash
pip install "gymnasium[classic-control,box2d,toy-text,jax,mujoco,atari]>=1.3,<2"
```

On Windows, `torch>=2.11.0` is recommended to avoid Gloo initialization errors when training with multiple learners.

For GPU training, install the PyTorch build that matches the operating system and CUDA runtime, then verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Getting Started

An OmniRL run uses two YAML files:

- The runner configuration defines the environment, Ray worker counts, device, seed, checkpoints, and logging.
- The agent configuration defines the algorithm module and its learner, memory, policy, and network parameters.

Parameter templates for all 13 algorithms are in [examples/algorithms](https://github.com/MBer123/omnirl/tree/main/examples/algorithms).

The [Gymnasium examples](examples/gymnasium) use PPO. Each directory contains `ppo.yaml`, `train.yaml`, and `test.yaml`.

| Example directory | Input | Action space | Network |
| --- | --- | --- | --- |
| `examples/gymnasium/classic_control/cartpole/` | State vector | Discrete | MLP |
| `examples/gymnasium/box2d/bipedal_walker/` | State vector | Continuous | MLP |
| `examples/gymnasium/box2d/car_racing/` | RGB image | Continuous | CNN |

Installing `omnirl-framework` provides the `omnirl` command. You can pass your own YAML files from any directory. To use the CartPole example below, get its configuration files from the repository.

```bash
git clone https://github.com/MBer123/omnirl.git
cd omnirl
```

Start a single-machine PPO run on `CartPole-v1`:

```bash
omnirl --mode train --runner-config examples/gymnasium/classic_control/cartpole/train.yaml --agent-config examples/gymnasium/classic_control/cartpole/ppo.yaml
```

The example uses one CPU learner, one sampler, and one evaluator, with a target of 391 learner updates.

OmniRL connects to an existing Ray cluster when available and starts a local Ray runtime otherwise. For multi-node execution, start the head node:

```bash
ray start --head --port=6379
```

Join each worker, then run the `omnirl` command from the head node:

```bash
ray start --address=<head-ip>:6379
```

When `runtime.runner.load_checkpoint` is `true`, restarting the same training command resumes from `checkpoint.ckpt` in `runtime.runner.ckpt_dir`.

### Outputs

Each training run writes the following artifacts to `runtime.runner.ckpt_dir`:

- `checkpoint.ckpt`: complete learner and optimizer state for resuming training.
- `agent_<version>.pth`: exported policy weights.
- `log.csv`: runtime, evaluation, and learner metrics.
- `run_config.yaml`: merged runner and agent configuration used by the run.

## Evaluation

Set `runtime.runner.ckpt_dir` and `runtime.runner.eval_model` in the matching `test.yaml`, then run:

```bash
omnirl --mode test --runner-config examples/gymnasium/classic_control/cartpole/test.yaml --agent-config examples/gymnasium/classic_control/cartpole/ppo.yaml
```

The example loads `agent_391.pth`. If you change the training update target, update `runtime.runner.eval_model` accordingly.

The selected environment backend defines the evaluation metrics. The total number of evaluated episodes is `runtime.evaluator.num_evaluators * runtime.evaluator.num_envs_per_evaluator * runtime.evaluator.num_episodes_per_env`.

When a backend supports interactive rendering, set `env.backend.render_mode` to `human` and both `runtime.evaluator.num_evaluators` and `runtime.evaluator.num_envs_per_evaluator` to `1` in the test configuration.

## Adding an Algorithm

Create a package under `omnirl/algorithms/on_policy/<name>/` or `omnirl/algorithms/off_policy/<name>/` that exports the shared runtime interface:

```python
from omnirl.buffers import ReplayBuffer

from .learner import Learner
from .policy import Policy

Memory = {"uniform": ReplayBuffer}

__all__ = ["Learner", "Memory", "Policy"]
```

The implementation should provide:

- `Learner`: a class inheriting `BaseLearner` from `omnirl.algorithms.base`, wrapped as a Ray actor, that implements learning, checkpointing, and versioned weight access. Existing learners can be used as interface examples.
- `Policy`: a class inheriting `BasePolicy` from `omnirl.algorithms.base`, with deterministic `choose_action(observations)` and exploratory `sample_action(observations)`. Both methods accept a dictionary of batched observations keyed by field name. Each observation and action field must retain the leading batch dimension, even when the batch size is 1.
- `Memory` maps the supported buffer types to Ray actors from `omnirl.buffers` or compatible custom actors. Set `agent.memory.buffer_type` to a key in this dictionary. Parameters in `agent.memory.options.<buffer_type>` override shared buffer parameters for the selected type.
- Network definitions under `omnirl.networks` when the algorithm needs a new architecture.
- An agent YAML whose `agent.module` points to `omnirl.algorithms.on_policy.<name>` or `omnirl.algorithms.off_policy.<name>` and whose `agent.learner`, `agent.memory`, `agent.policy`, and `agent.network` sections supply the constructor parameters.

The environment backend and distributed runtime do not need to be changed. Add module-interface and learner-update tests before adding the algorithm to the table above.

## Adding an Environment Backend

Create a package under `omnirl/envs/<name>/` that exports the shared runtime interface:

```python
from .adapter import EnvAdapter
from .collection import CollectionLoop
from .evaluation import EvaluationLoop

__all__ = ["EnvAdapter", "CollectionLoop", "EvaluationLoop"]
```

The environment backend should provide:

- `EnvAdapter`: inherits `BaseEnvAdapter` from `omnirl.envs.base` to wrap an environment. `get_spec(env_builder)` returns the observation and action specifications as `obs_spec` and `action_spec`. `reset()` resets the environment, `step()` executes an action, and `close()` releases resources.
- `CollectionLoop`: inherits `BaseCollectionLoop`. Its constructor accepts the four keyword arguments `env_builder`, `seed`, `num_envs`, and `vector_mode`. `run(policy, num_steps)` collects the requested steps per environment and returns training data.
- `EvaluationLoop`: inherits `BaseEvaluationLoop`. Its constructor accepts the three keyword arguments `env_builder`, `seed`, and `num_envs`. `run(policy, num_episodes_per_env)` evaluates the requested number of episodes in each environment. `aggregate(eval_infos)` combines evaluator results. The `default_metrics` class attribute stores initial metric values.

Set the backend module in a runner configuration:

```yaml
env:
  module: omnirl.envs.gymnasium

  backend:
    id: CartPole-v1
    render_mode: null
```

`module` selects the environment module, and `backend` supplies the environment constructor parameters. The optional `collection` and `evaluation` sections supply parameters for the respective loops.

Algorithms and runtime actors communicate only through this interface, so neither needs backend-specific imports or configuration fields.

## Notes

- `runtime.learner.learner_device` supports `cpu` and `gpu`. Multiple CPU learners use Gloo DDP. Each GPU learner requires one GPU.
- Under `runtime.sampler`, set `num_sampler_gpus` and `num_samplers_per_gpu` to configure the GPU count and processes per GPU.
- Under `runtime.evaluator`, set `num_evaluator_gpus` and `num_evaluators_per_gpu` to configure the GPU count and processes per GPU.
- Sampler/evaluator GPU counts default to zero. Processes beyond the configured capacity use CPU; with zero GPUs, all processes use CPU.
- Size `runtime.sampler.num_samplers`, `runtime.evaluator.num_evaluators`, and `runtime.learner.num_learners` for the available hardware.
- Run the test suite with `python -m unittest discover -s tests -v`.
- OmniRL is a research framework. Multi-seed algorithm validation and scaling results reflect the current experimental conditions and do not constitute production guarantees.

## License

Copyright 2026 Huang Chenbiao (MBer123).

OmniRL is licensed under the [Apache License 2.0](https://github.com/MBer123/omnirl/blob/main/LICENSE).
