# OmniRL

[English](https://github.com/MBer123/omnirl/blob/main/README.md) | 简体中文

OmniRL 是一个基于 Python、Ray 和 PyTorch 的分布式强化学习框架。框架支持异步采样、经验存储与回放、分布式学习、权重同步、评估、日志记录和检查点恢复，内置 13 种 Value-based 和 Actor-Critic 算法，覆盖离散与连续控制任务。

## 架构

```text
Environment Collection ──► Samplers ──► Memory ──► Learners ──► WeightStore
                               ▲                                     │
                               └───────── Algorithm Policy ◄─────────┘

Environment Evaluation ◄── Evaluators ◄── Algorithm Policy ◄── WeightStore
```

- `omnirl.runtime` 负责调度采样、学习、评估和权重同步所需的 Ray Actor。
- `omnirl.buffers` 提供 Rollout Buffer、Replay Buffer 和 Prioritized Replay Buffer。
- `omnirl.algorithms` 包含各算法的 `Learner` 和 `Policy` 实现。
- `omnirl.networks` 提供可复用的 Value-based 与 Actor-Critic 网络结构。
- `omnirl.envs` 负责环境构建、环境规格定义、数据采集、评估和指标聚合。

所有算法包都导出统一的 `Learner`、`Policy` 和 `Memory` 接口。运行时通过这些接口组合算法与环境模块，使两者可以独立实现和扩展。

## 已实现算法

| 算法 | 类型 | 动作空间 |
| --- | --- | --- |
| ✅ [Deep Q-Network (DQN)](https://arxiv.org/abs/1312.5602) | Value-based，Off-policy | 离散 |
| ✅ [Double Deep Q-Network (DDQN)](https://arxiv.org/abs/1509.06461) | Value-based，Off-policy | 离散 |
| ✅ [Dueling Double Deep Q-Network (Dueling DQN)](https://arxiv.org/abs/1511.06581) | Value-based，Off-policy | 离散 |
| ✅ [Prioritized Experience Replay Deep Q-Network (PER-DQN)](https://arxiv.org/abs/1511.05952) | Value-based，Off-policy | 离散 |
| ✅ [Categorical 51-Atom Deep Q-Network (C51)](https://arxiv.org/abs/1707.06887) | Distributional Value-based，Off-policy | 离散 |
| ✅ [Quantile Regression Deep Q-Network (QR-DQN)](https://arxiv.org/abs/1710.10044) | Distributional Value-based，Off-policy | 离散 |
| ✅ [Advantage Actor-Critic (A2C)](https://arxiv.org/abs/1602.01783) | Actor-Critic，On-policy | 离散 / 连续 |
| ✅ [Proximal Policy Optimization (PPO)](https://arxiv.org/abs/1707.06347) | Actor-Critic，On-policy | 离散 / 连续 |
| ✅ [Importance Weighted Actor-Learner Architectures (IMPALA)](https://arxiv.org/abs/1802.01561) | Actor-Critic，Off-policy | 离散 / 连续 |
| ✅ [Deep Deterministic Policy Gradient (DDPG)](https://arxiv.org/abs/1509.02971) | Actor-Critic，Off-policy | 连续 |
| ✅ [Twin Delayed Deep Deterministic Policy Gradient (TD3)](https://arxiv.org/abs/1802.09477) | Actor-Critic，Off-policy | 连续 |
| ✅ [Soft Actor-Critic (SAC)](https://arxiv.org/abs/1801.01290) | Actor-Critic，Off-policy | 离散 / 连续 |
| ✅ [Truncated Quantile Critics (TQC)](https://arxiv.org/abs/2005.04269) | Distributional Actor-Critic，Off-policy | 连续 |

## 安装

OmniRL 支持 Python 3.10–3.12。首先创建虚拟环境：

```bash
python -m venv .venv
```

在 Windows 上激活虚拟环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

在 Linux 和 macOS 上：

```bash
source .venv/bin/activate
```

安装 OmniRL 及其基础依赖：

```bash
python -m pip install --upgrade pip
pip install omnirl-framework
```

PyPI 包名为 `omnirl-framework`，Python 导入包名仍为 `omnirl`。安装 Gymnasium 环境依赖：

```bash
pip install "gymnasium>=1.3,<2"
```

如需安装全部 Gymnasium 示例的附加依赖，运行以下命令。

```bash
pip install "gymnasium[classic-control,box2d,toy-text,jax,mujoco,atari]>=1.3,<2"
```

Windows 用户建议使用 `torch>=2.11.0`，以避免多 learner 训练时的 Gloo 初始化错误。

如需使用 GPU 训练，请安装与操作系统和 CUDA 运行时相匹配的 PyTorch 版本，然后确认 CUDA 是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 快速开始

运行 OmniRL 需要两份 YAML 配置：

- Runner 配置用于定义环境、Ray Worker 数量、设备、随机种子、检查点和日志。
- Agent 配置用于定义算法模块，以及 `Learner`、`Memory`、`Policy` 和网络参数。

全部 13 种算法的参数模板见 [examples/algorithms](https://github.com/MBer123/omnirl/tree/main/examples/algorithms)。

[Gymnasium 环境示例](examples/gymnasium) 都使用 PPO，每个目录包含 `ppo.yaml`、`train.yaml` 和 `test.yaml`。

| 示例目录 | 输入 | 动作空间 | 网络 |
| --- | --- | --- | --- |
| `examples/gymnasium/classic_control/cartpole/` | 状态向量 | 离散 | MLP |
| `examples/gymnasium/box2d/bipedal_walker/` | 状态向量 | 连续 | MLP |
| `examples/gymnasium/box2d/car_racing/` | RGB 图像 | 连续 | CNN |

安装 `omnirl-framework` 后，可以在任意目录使用 `omnirl` 命令运行自己的 YAML 配置。要运行下面的 CartPole 示例，先从仓库获取示例配置。

```bash
git clone https://github.com/MBer123/omnirl.git
cd omnirl
```

在单机上启动 `CartPole-v1` 的 PPO 训练：

```bash
omnirl --mode train --runner-config examples/gymnasium/classic_control/cartpole/train.yaml --agent-config examples/gymnasium/classic_control/cartpole/ppo.yaml
```

该示例默认使用一个 CPU Learner、一个 Sampler 和一个 Evaluator，执行 391 次参数更新。

OmniRL 会连接已有的 Ray 集群，如果没有可用集群则启动本地 Ray 运行时。多节点运行时，先启动 Head 节点：

```bash
ray start --head --port=6379
```

让各 Worker 节点加入集群，然后在 Head 节点上运行 `omnirl` 命令：

```bash
ray start --address=<head-ip>:6379
```

当 `runtime.runner.load_checkpoint` 为 `true` 时，重新执行相同的训练命令会从 `runtime.runner.ckpt_dir` 中的 `checkpoint.ckpt` 恢复训练。

### 输出

每次训练都会将以下文件写入 `runtime.runner.ckpt_dir`：

- `checkpoint.ckpt`：用于恢复训练的完整 `Learner` 状态和优化器状态。
- `agent_<version>.pth`：导出的策略权重。
- `log.csv`：运行时、评估和 `Learner` 指标。
- `run_config.yaml`：本次运行实际使用的 Runner 与 Agent 合并配置文件。

## 评估

在对应的 `test.yaml` 中设置 `runtime.runner.ckpt_dir` 和 `runtime.runner.eval_model`，然后运行：

```bash
omnirl --mode test --runner-config examples/gymnasium/classic_control/cartpole/test.yaml --agent-config examples/gymnasium/classic_control/cartpole/ppo.yaml
```

示例默认加载 `agent_391.pth`。调整训练更新次数后，请同步修改 `runtime.runner.eval_model`。

评估指标由所选环境模块定义。总评估回合数为 `runtime.evaluator.num_evaluators * runtime.evaluator.num_envs_per_evaluator * runtime.evaluator.num_episodes_per_env`。

当环境模块支持交互式渲染时，请在测试配置中将 `env.backend.render_mode` 设置为 `human`，并将 `runtime.evaluator.num_evaluators` 和 `runtime.evaluator.num_envs_per_evaluator` 都设置为 `1`。

## 添加算法

在 `omnirl/algorithms/on_policy/<name>/` 或 `omnirl/algorithms/off_policy/<name>/` 下创建算法包，并导出统一的运行时接口：

```python
from omnirl.buffers import ReplayBuffer

from .learner import Learner
from .policy import Policy

Memory = {"uniform": ReplayBuffer}

__all__ = ["Learner", "Memory", "Policy"]
```

算法模块需要提供：

- `Learner`：继承 `omnirl.algorithms.base` 中的 `BaseLearner`，并包装为 Ray Actor，负责参数更新、检查点保存和带版本权重访问，可参考现有实现的接口。
- `Policy`：继承 `omnirl.algorithms.base` 中的 `BasePolicy`，提供确定性 `choose_action(observations)` 和探索性 `sample_action(observations)` 方法。两者均接收按字段组织的批量观测字典，各观测和动作字段必须保留首维 batch 维度，即使 batch 大小为 1。
- `Memory` 是一个字典，将算法支持的经验池类型映射到 `omnirl.buffers` 中的 Ray Actor 或接口兼容的自定义 Actor。配置中必须将 `agent.memory.buffer_type` 设为字典中的一个键。所选类型的 `agent.memory.options.<buffer_type>` 参数会覆盖同名的公共参数。
- 如果算法需要新的网络架构，请在 `omnirl.networks` 下定义网络。
- 一份 Agent YAML 配置，其中 `agent.module` 指向 `omnirl.algorithms.on_policy.<name>` 或 `omnirl.algorithms.off_policy.<name>`，`agent.learner`、`agent.memory`、`agent.policy` 和 `agent.network` 提供各组件的构造参数。

无需修改环境模块和分布式运行时。将新算法加入上表前，请添加模块接口测试和学习器更新测试。

## 添加环境模块

在 `omnirl/envs/<name>/` 下创建环境包，并导出统一接口：

```python
from .adapter import EnvAdapter
from .collection import CollectionLoop
from .evaluation import EvaluationLoop

__all__ = ["EnvAdapter", "CollectionLoop", "EvaluationLoop"]
```

环境模块需要提供：

- `EnvAdapter`：继承 `omnirl.envs.base` 中的 `BaseEnvAdapter`，封装具体环境。`get_spec(env_builder)` 返回观测规格 `obs_spec` 和动作规格 `action_spec`，`reset()` 重置环境，`step()` 执行动作，`close()` 关闭环境。
- `CollectionLoop`：继承 `BaseCollectionLoop`，构造函数接收 `env_builder`、`seed`、`num_envs` 和 `vector_mode` 四个关键字参数。通过 `run(policy, num_steps)` 在每个环境中采样指定步数，并返回训练数据。
- `EvaluationLoop`：继承 `BaseEvaluationLoop`，构造函数接收 `env_builder`、`seed` 和 `num_envs` 三个关键字参数。通过 `run(policy, num_episodes_per_env)` 在每个环境中完成指定回合数的评估，通过 `aggregate(eval_infos)` 汇总各评估进程的结果。`default_metrics` 保存各项评估指标的初始值。

在 Runner 配置中指定环境模块：

```yaml
env:
  module: omnirl.envs.gymnasium

  backend:
    id: CartPole-v1
    render_mode: null
```

`module` 用于选择环境模块，`backend` 提供环境构造参数，可选的 `collection` 和 `evaluation` 分别提供采集和评估参数。

算法和运行时 Actor 只依赖这组统一接口，无需导入具体的环境模块，也无需包含环境模块专用配置。

## 注意事项

- `runtime.learner.learner_device` 支持 `cpu` 和 `gpu`。多个 CPU learner 使用 Gloo DDP。每个 GPU learner 需要一张 GPU。
- 在 `runtime.sampler` 中，通过 `num_sampler_gpus` 和 `num_samplers_per_gpu` 设置 GPU 数量及每卡进程数。
- 在 `runtime.evaluator` 中，通过 `num_evaluator_gpus` 和 `num_evaluators_per_gpu` 设置 GPU 数量及每卡进程数。
- sampler/evaluator 的 GPU 数量默认为零；超出配置容量的进程使用 CPU，GPU 数量为零时全部使用 CPU。
- 根据可用硬件调整 `runtime.sampler.num_samplers`、`runtime.evaluator.num_evaluators` 和 `runtime.learner.num_learners`。
- 使用 `python -m unittest discover -s tests -v` 运行测试套件。
- OmniRL 面向强化学习研究。基于多个随机种子的算法验证和扩展性结果仅代表当前实验条件，不构成生产级保证。

## 许可证

Copyright 2026 Huang Chenbiao (MBer123).

本项目采用 [Apache License 2.0](https://github.com/MBer123/omnirl/blob/main/LICENSE) 开源许可证。
