# 在 UR5e π0.5 上复现 VAP 少步动作生成

本项目用**纯 CM 蒸馏**复现 VAP 少步动作生成的抖动。CM 从已完成 30,000 步 SFT 的 `pi05_ur5e_single_camera_lora_teacher` 权重 `29999` 初始化，沿用原 43 条训练示范和 checkpoint 中的归一化统计。episode `0, 10, 20, 30, 40` 留给后续评测。训练时只取完整 10 帧动作块，避开 LeRobot 的补齐帧。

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

## 加载和客户端接入

复现实验在相同的观测和初始噪声下比较三组动作输出。原 teacher 的 8 步 Euler 为基准，直接 2 步 Euler 用来衡量减步的影响，2 步 CM 用来比较相同推理预算下蒸馏的效果。下列命令演示部署加载方式，单次启动其中一个服务。

```bash
uv run --no-sync python scripts/serve_policy.py policy:ur5e-vap \
  --policy.teacher-checkpoint "$UR5E_TEACHER" --policy.method euler

uv run --no-sync python scripts/serve_policy.py policy:ur5e-vap \
  --policy.teacher-checkpoint "$UR5E_TEACHER" --policy.method euler --policy.num-steps 2

uv run --no-sync python scripts/serve_policy.py policy:ur5e-vap \
  --policy.teacher-checkpoint "$UR5E_TEACHER" --policy.method cm \
  --policy.artifact "$UR5E_RUNS/cm/1500"
```

原 UR5e 控制程序导入 `UR5eVapClient` 后，用 `UR5eVapClient.connect(host, port)` 连接服务。每次调用 `client.predict_chunk(rgb, tcp, gripper_q, prompt=task)`。图像为现有相机的 HWC uint8 RGB，TCP 为 UR 基座系 `[xyz 米, rotvec 弧度]`，夹爪开度沿用采集单位。返回的 10 帧绝对动作交还原控制程序，由原程序决定取哪些帧、何时执行以及怎样处理硬件限制。具体相机字段和控制周期在实机阶段核对。
