# AGENTS.md

## 仓库入口

这是 Physical Intelligence 官方 `openpi` 的个人 fork。`origin` 指向 `Ironkid-lzy/openpi`，`upstream` 指向 `Physical-Intelligence/openpi`。项目依赖及数据准备先看 `README.md`，LIBERO 仿真评估看 `examples/libero/README.md`。

- `src/openpi/models/` 包含 JAX 的 π0/π0.5 模型、训练 loss 和动作采样。PyTorch 对应实现位于 `src/openpi/models_pytorch/`。
- `src/openpi/training/config.py` 定义模型、数据、权重加载与优化配置。`scripts/compute_norm_stats.py` 计算归一化统计，`scripts/train.py` 和 `scripts/train_pytorch.py` 分别是 JAX 和 PyTorch 训练入口。
- `src/openpi/policies/` 包含观测和动作转换。`scripts/serve_policy.py` 启动 policy server。
- 使用 Python 3.11 和 `uv`。依据官方 README 安装依赖。改动后运行相应的 `uv run pytest` 目标测试；现有 Ruff 和 pytest 配置见 `pyproject.toml`。

## 研究任务

在官方 π0.5 flow-matching VLA 上复现 VAP 少步动作生成中的轨迹抖动，建立可复跑、可量化的基线。后续结合单独复现的 LieSpline-DP 结果，在本仓库移植与已观测问题相关的机制，并和固定基线比较。

## 当前优先级

1. 先把 π0.5 的监督微调（SFT）训练跑通。第一轮暂以官方 LIBERO 配置和数据为起点，先验证依赖、CUDA、数据和归一化统计、初始权重加载。数步真实训练应完成参数更新、记录有限的 loss，并产出可重新加载的 checkpoint。将短跑与正式 teacher 训练分别记录。
2. 从 `pi05_base` 微调出任务对应的多步 teacher。官方 `pi05_libero` 已微调权重可用于提前验证推理和评估入口。保留原始 Flow Matching loss 和采样作为基线。
3. 基于同一个冻结的 teacher 在 π0.5 上实现 CM student。编码前对齐 teacher 的监督目标、噪声时间方向、各时间点的含义、student loss 与推理方式。用小批量样本检查目标、采样步数、张量形状和动作变换。
4. 使用配对观测和初始噪声，比较多步 teacher、直接减步的同一 teacher、同等推理步数的 CM student。报告轨迹和位置/姿态误差，按实际采样周期计算平移 jerk、角加速度等动态指标。闭环评估另记录任务成功率。
5. 固定能复现问题的代码与配置后，在独立实验分支接入 LieSpline-DP 的相关机制。使用同一任务、推理预算和指标评估改进。

## 会话决策记录

- 学长建议用可获取源码的 flow-based VLA 复现先前遇到的问题，指定 π0.5，建议先做 SFT，再做蒸馏。原实验用的是公司模型，π0.5 的蒸馏适配由本项目自行实现。
- 本项目的复现目标是先得到可复现的 VAP 抖动基线，再据此做 LieSpline-DP 改进。现阶段的交付优先级来自学长的要求“先把 pi05 搞下来，然后看看怎么把代码改了，把训练搞通”。
- 历史 VAP 文档记录了其原模型的 CM 实验及动态问题。迁移时参考其目标构造和证据口径，单独记录 π0.5 上选择的算法和实际观测。
- 2026-12-10 与学长确认，本阶段只复现纯 CM。训练时用末段 Euler 构造冻结 teacher 的局部目标，推理时用两次端点预测和中间重加噪。对照组为同一 teacher 的 8 步和直接 2 步 Euler。

## VAP 算法与实验证据

开始设计 CM 或评估抖动前，按路径阅读 [VAP 复现参考](docs/vap_document/README.md)。先看 [失败复盘](docs/vap_document/vap_ori/docs/DISTILLATION_FAILURE_REVIEW_ZH.md)，再看 [CM 实现说明](docs/vap_document/vap_ori/scripts/vap/README_CONSISTENCY.md) 和 [CM 实验记录](docs/vap_document/vap_ori/scripts/vap/README_CM_EXPERIMENTS.md)。用这些材料核对 teacher 目标、student 采样和动态评测的口径，并在本仓库记录 π0.5 的具体实现与验证结果。

`docs/vap_document/` 是服务器上的研究资料副本，已由 `.gitignore` 忽略。按上面的路径读取，默认仓库搜索可能跳过此目录。历史命令和原项目路径用于追溯，当前运行配置以 openpi 的训练入口和 `progress.md` 为准。

## 进度记录

每次推进后更新 `progress.md`，记录日期、提交、环境、训练配置、数据与权重来源、实际运行命令、日志或 checkpoint 路径、验证结果和下一步。编写代码前先定位上游实现。训练配置从上游派生并记录差异。数据、模型权重、运行环境和凭据放在仓库之外，实验大文件使用外部存储。
