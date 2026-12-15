# 在 UR5e π0.5 上复现 VAP 少步动作生成

本项目用**纯 CM 蒸馏**复现 VAP 少步动作生成的抖动。CM 从已完成 30,000 步 SFT 的 `pi05_ur5e_single_camera_lora_teacher` 权重 `29999` 初始化，沿用原 43 条训练示范和 checkpoint 中的归一化统计。episode `0, 10, 20, 30, 40` 留给后续评测。训练时只取完整 10 帧动作块，避开 LeRobot 的补齐帧。

完成三组基线的配对评估后，可按 [LieSpline-DP 的四种迁移方案](ur5e_liespline_cm.md) 设计后续消融实验。

## 从哪个文件开始读

**读训练**时，先从 `main()` 看配置和参数分组，再看 CM 怎样构造目标和损失。最后看 `run_training()` 如何累计梯度、更新参数和保存结果。

| 文件 | 先看什么 |
|---|---|
| [train_ur5e_cm.py](../scripts/train_ur5e_cm.py) | `main()` 加载原 teacher，只将动作专家 LoRA 交给优化器，并设置批量和学习率计划。 |
| [training/ur5e_cm.py](../src/openpi/training/ur5e_cm.py) | `teacher_step()` 算相邻噪声时间的积分，`make_loss_and_grad()` 接好冻结 teacher、在线 student 和 EMA，`sample_consistency()` 实现两步推理。 |
| [training/ur5e_distillation.py](../src/openpi/training/ur5e_distillation.py) | `load_teacher()` 读取原模型和统计量，`_training_batches()` 取完整训练窗口，`run_training()` 负责更新、日志和落盘。`save_artifact()` 与 `load_artifact()` 管理在线与 EMA LoRA 权重。 |

**读推理**时，从服务端的策略加载开始。客户端发来观测，策略选择采样器，随后将模型动作还原成 UR5e 目标。

| 文件 | 先看什么 |
|---|---|
| [serve_policy.py](../scripts/serve_policy.py) | `create_policy()` 按命令行选择模型，`main()` 启动 WebSocket 服务。 |
| [ur5e_vap_policy.py](../src/openpi/policies/ur5e_vap_policy.py) | `create_policy()` 加载原 Euler teacher，或叠加 CM LoRA 并使用两步 CM 采样。 |
| [policy_config.py](../src/openpi/policies/policy_config.py) | `create_policy_from_model()` 把输入预处理和动作逆变换接在模型两端。 |
| [pi0.py](../src/openpi/models/pi0.py) | `prepare_action_context()` 缓存观测前缀，`predict_action_velocity()` 返回一次动作前向的速度，`sample_actions()` 执行原 Euler 积分。 |
| [ur5e_vap_client.py](../examples/real_robot/ur5e_vap_client.py) | `connect()` 连接服务，`predict_chunk()` 发出相机和实时状态，检查返回的 UR5e 目标。 |

如果想先看一条样本怎样走完整条链路，可以从 [策略加载测试](../src/openpi/policies/ur5e_vap_policy_test.py) 读起。训练和算法测试分别在 [训练流程](../src/openpi/training/ur5e_distillation_test.py) 和 [CM](../src/openpi/training/ur5e_cm_test.py)。[客户端测试](../examples/real_robot/ur5e_vap_client_test.py) 用模拟服务验证观测格式和无效动作拦截。

## CM 训练目标与采样

π0.5 的 $t=1$ 为纯噪声，$t=0$ 为干净动作。训练和逆向积分都在归一化后的 `[B, 10, 32]` 模型动作空间进行。前七维对应相对 TCP 位移、旋转向量和绝对夹爪开度，其他维度沿用 π0.5 的填充。推理时复用 checkpoint 的统计量与原有 UR5e 输出变换，返回 UR 基座系中的绝对动作 `[10, 7]`。噪声时间 $t$ 与真实动作采样的 15 Hz 时间轴无关。

**训练。** 先构造 $x_t=(1-t)a+t\epsilon$，让冻结 teacher 从 $t$ 积分到相邻的 $s<t$。普通区间用 Heun，最后到 $s=0$ 的区间用 Euler。在线 student 用 $F_\theta(x,t)=x-t v_\theta(x,t)$ 预测完整干净动作块，并学习匹配停止梯度的 EMA 端点 $F_{\mathrm{EMA}}(x_s,s)$。pseudo-Huber 按 $1/(t-s)$ 加权，π0.5 适配中取逐元素均值。只更新动作专家 LoRA，冻结部分在 teacher、student 和 EMA 间共用。 [VAP CM 说明](vap_document/vap_ori/scripts/vap/README_CONSISTENCY.md) · [末段训练记录](vap_document/vap_ori/workspace/experiment_plans/cm_distillation_execution.json)

**推理。** CM student 先从纯噪声预测一次干净动作，用独立噪声重新构造 $t=0.5$ 的带噪状态，再做一次端点预测。两次调用都处理完整的 10 帧动作块。末段 Euler 对应训练时冻结 teacher 构造局部目标的积分规则。 [VAP CM 两步采样](vap_document/vap_ori/scripts/vap/README_CONSISTENCY.md)

| 设置 | CM 参数 |
|---|---|
| 随机种子 / 有效批量 | 42 / 128 |
| 学习率 | warmup 100 次更新，到 `1e-5` 后余弦衰减至 `1e-6`，长度 7023 |
| 首轮保存点 | 500 / 1000 / 1500 次更新 |
| 其他设置 | 32 格、pseudo-Huber `0.03`、EMA `0.99`、FM 权重 `0`、DMD 关闭 |

单卡每次只前向一条样本，按有效批量累计平均梯度后更新一次。CM 的 warmup 起始值和资料中未注明的 AdamW 参数沿用 openpi 实现。停止步数独立于学习率计划。VAP 的 CM 任务虽然设置了 7023 次更新的计划，但归档里保存到了 1500 次。首轮命令按 1500 次停止，学习率计划仍用 7023。 [CM 运行记录](vap_document/vap_ori/workspace/experiment_plans/cm_distillation_execution.json)

## 训练命令

从训练服务器的仓库根目录运行，并使用新的输出目录。目前验证使用合成数据和小模型。

```bash
export HF_LEROBOT_HOME="$PWD/data/lerobot"
export HF_HOME=/tmp/openpi-hf-cache
export OPENPI_DATA_HOME="$PWD/data/openpi_cache"
export UR5E_TEACHER="$PWD/checkpoints/pi05_ur5e_single_camera_lora_teacher/teacher_lora_30k_43ep/29999"
export UR5E_RUNS="$HOME/openpi_runs/ur5e-vap"

uv run --no-sync python scripts/train_ur5e_cm.py \
  --teacher-checkpoint "$UR5E_TEACHER" --output-dir "$UR5E_RUNS/cm"
```

运行配置写入 `run.json`，每次更新的损失和梯度范数写入 `train.jsonl`。每个步数目录带有 `manifest.json`、`online/` 和 `ema/`。加载时核对 teacher 参数和归一化文件的 SHA-256，同一 checkpoint 移到另一台机器仍可核对。推理默认加载 `online/`。训练入口当前每次从原 teacher 重新初始化。

## 方案一部署与多次实验

每次在仓库根目录选择一条服务命令。将 `SFT` 和 `CM` 指向实际步数目录，1500 是计划保存点。本地验证没有生成真实 CM 权重。

```bash
export SFT="$PWD/checkpoints/pi05_ur5e_single_camera_lora_teacher/teacher_lora_30k_43ep/29999"
export CM="$HOME/openpi_runs/ur5e-vap/cm/1500"

# ① π0.5 SFT teacher，默认 8 步 Euler
uv run --no-sync python scripts/serve_policy.py policy:ur5e-sft-teacher \
  --policy.checkpoint "$SFT"

# ② 两步 CM student，原始动作
uv run --no-sync python scripts/serve_policy.py policy:ur5e-cm-student \
  --policy.checkpoint "$CM"

# ③ 同一 CM student，采样后用 LieSpline-DP 在 SE(3) 上平滑
uv run --no-sync python scripts/serve_policy.py policy:ur5e-cm-student \
  --policy.checkpoint "$CM" --policy.postprocess liespline-dp-se3-smoothing
```

**权重路径**　CM 步数目录只保存动作专家 LoRA 和清单。服务从 `manifest.json` 的 `teacher_checkpoint` 读取 SFT 主干和归一化统计，校验哈希后装配 student。推理只执行两步 CM。若换机后记录的路径失效，在两条 student 命令末尾加 `--policy.sft-backbone "$SFT"`。两组均默认加载 online，使用 EMA 时都加 `--policy.weights ema`。

**多次部署**　三组都调用 `predict_chunk` 即可。可以随机安排各组试次，记录模型、后处理、起始场景、成功次数和总次数。当前 JAX 策略从固定种子 0 启动，每次请求推进随机状态。若要让采样噪声随试次变化，保持服务运行并连续请求。每轮重启服务会重复相同的随机序列。

原 UR5e 控制程序导入 `UR5eVapClient` 后，用 `UR5eVapClient.connect(host, port)` 连接服务。每次调用 `client.predict_chunk(rgb, tcp, gripper_q, prompt=task)`。图像为现有相机的 HWC uint8 RGB，TCP 为 UR 基座系 `[xyz 米, rotvec 弧度]`，夹爪开度沿用采集单位。返回的 10 帧绝对动作交还原控制程序，由原程序决定取哪些帧、何时执行以及怎样处理硬件限制。具体相机字段和控制周期在实机阶段核对。

原 VAP 减步实验仍可在第一条命令末尾加 `--policy.num-steps 2`，用同一 SFT teacher 直接做两步 Euler。也可以加相同的后处理参数做消融。旧版 `policy:ur5e-vap` 命令继续可用。

### 可选的单块配对分析

若要单独量化样条改变了多少动作，在第三组服务上用下面的 `predict_pair` 替代一次 `predict_chunk`。同一请求返回处理前后的动作，不会重复采样。正常多次部署无需调用这个接口。

```python
import numpy as np
from examples.real_robot.ur5e_vap_client import UR5eVapClient

client = UR5eVapClient.connect(host, 8000)
pair = client.predict_pair(rgb, tcp, gripper_q, prompt=task)
np.savez(
    f"episode_{episode}_frame_{frame}_trial_{trial}.npz",
    episode=episode, frame=frame, tcp=tcp, gripper_q=gripper_q,
    cm=pair.raw_actions, cm_liespline=pair.actions, liespline_ms=pair.liespline_ms,
)
```

[策略包装器](../src/openpi/policies/ur5e_vap_policy.py) 在模型前保留实测 TCP，等原策略完成反归一化和绝对位姿还原后调用 [smooth_chunk](../src/openpi/policies/ur5e_liespline.py)。两份动作均为 UR 基座系 `[10,7]`，单位为米、弧度和采集夹爪单位。每块独立拟合，15 Hz 的十个目标保持原顺序，不插入锚点。夹爪逐帧复制，末帧完整保留。旋转向量跨越 π 时可能换符号，按相对旋转计算角度。无效输入或求解失败直接报错，不自动改发原始动作。客户端在未开启样条时调用 `predict_pair` 会报错。

服务元数据 `model_role` 标明 `sft-teacher` 或 `cm-student`，`postprocess` 标明 `none` 或 `liespline-dp-se3-smoothing`。`method` 与 `action_network_calls` 保留采样方式及调用次数，启用样条时另有 `action_hz=15`。响应的 `policy_timing.liespline_ms` 只计后处理，`server_timing.infer_ms` 含整个策略调用。部署时还需在客户端计入通信耗时。合成基准可用 `uv run --no-sync --offline python scripts/benchmark_ur5e_liespline.py` 重跑，结果和局限见 [进度](../progress.md)。

## 方案三训练、重载与独立部署

方案三使用原 SFT 主干和独立训练的控制点头、动作专家 LoRA。只需 SFT checkpoint 和方案三步数目录，无需纯 CM 权重。原命令不加 `--method` 仍训练纯 CM。请先按上文“训练命令”设置五个环境变量，确认数据和缓存指向服务器上的实际目录。

### 先验证训练链路

从仓库根目录运行。输出目录须为新路径。短跑检查训练与落盘，不用于部署实验。

```bash
uv run --no-sync python scripts/train_ur5e_cm.py --method spline-cm \
  --teacher-checkpoint "$UR5E_TEACHER" --output-dir "$UR5E_RUNS/spline-smoke" \
  --max-updates 3 --effective-batch-size 2 --seed 42

uv run --no-sync python scripts/verify_ur5e_spline_cm.py \
  --teacher-checkpoint "$UR5E_TEACHER" --checkpoint "$UR5E_RUNS/spline-smoke/3"
```

检查 `train.jsonl` 的 loss、grad_norm 和步数。验证脚本读取训练划分中的一个完整窗口，检查 online、EMA 参数与同种子两次端点均有限，每个端点形状应为 `(1,10,32)`。短跑随机抽格，可能未抽中末段，末段及混合批见[定向测试](../src/openpi/training/ur5e_spline_test.py)。此验证不评估动作精度。

### 正式训练与部署

正式训练从原 SFT 重新初始化。首轮沿用纯 CM 的 1500 次更新、有效批量 128，每 500 次保存。下方 1500 是计划步数，按实际产物替换。

```bash
uv run --no-sync python scripts/train_ur5e_cm.py --method spline-cm \
  --teacher-checkpoint "$UR5E_TEACHER" --output-dir "$UR5E_RUNS/spline-cm" \
  --max-updates 1500 --effective-batch-size 128 --seed 42

export SPLINE_CM="$UR5E_RUNS/spline-cm/1500"
uv run --no-sync python scripts/verify_ur5e_spline_cm.py \
  --teacher-checkpoint "$UR5E_TEACHER" --checkpoint "$SPLINE_CM"

uv run --no-sync python scripts/serve_policy.py policy:ur5e-spline-cm-student \
  --policy.checkpoint "$SPLINE_CM" --policy.weights online
```

搬迁后加 `--policy.sft-backbone "$UR5E_TEACHER"`。换 EMA 时将 `online` 改为 `ema`。服务自动核对 v2 清单、几何表示、SFT 参数和统计文件 SHA-256，以及所选权重的参数树、形状与精度。纯 CM v1 和方案三 v2 不能互换。方案三入口不接受方案一后处理选项。

按模型分组单独启动服务。方案三元数据应为 `model_role=spline-cm-student`、`method=spline-cm`、`action_network_calls=2`、`action_hz=15`、`postprocess=none`。原客户端继续调用 `predict_chunk`，得到基座系绝对目标 `[10,7]`。仅方案一提供 `predict_pair`。两次解码的离线对照见[方案三实现](ur5e_liespline_cm.md#方案三实现记录)。
