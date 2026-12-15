# 实验进度

## 2026-12-15

### 方案三样条端点 CM 实现和本地验收

- 2026-12-15，`codex/liespline-transfer-optimization`，基准 `95b3464`，未提交工作区，保留方案一。macOS arm64、Python 3.11、JAX CPU、uv 离线环境。按 [实现记录](docs/ur5e_liespline_cm.md#方案三实现记录) 增加可微解码、末段拟合目标、独立 student 参数树、v2 清单及服务。方案二和四未实施。
- [复跑命令与产物路径](docs/ur5e_vap_reproduction.md#方案三训练重载与独立部署)。计划使用 `pi05_ur5e_single_camera_lora_teacher/teacher_lora_30k_43ep/29999` 及其分位数统计、原 43 条训练示范的完整窗口。沿用纯 CM 的 32 格 Heun 末段 Euler、EMA 0.99、pseudo-Huber 0.03、有效批量 128 和 7023 步学习率计划，首轮 1500 更新。增加 SFT 位姿读出和固定末帧最小二乘时间矩阵初始化的可训练头，与动作 LoRA 同步更新。相邻配对与中间重加噪均在原动作空间。
- 实际执行 `JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --offline python -m pytest -q src/openpi/training/ur5e*test.py src/openpi/policies/ur5e*test.py examples/real_robot/ur5e_vap_client_test.py src/openpi/transforms_test.py src/openpi/models/pi0_test.py`。49 项通过，日志 `/tmp/ur5final.log`，592 条 JAX/Flax 弃用警告。覆盖 SciPy 数值对照、非平凡锚点、零角、小角、近 π、梯度、混合批、参数与清单校验、旧入口和新服务。正式模型仅做 `jax.eval_shape`，头梯度 kernel、pool、bias 分别为 FP32 的 (1024,6)、(3,10)、(6,)，两次归一化端点均为 (1,10,32)。
- 小模型测试替换 teacher 和数据源，调用训练 CLI 主函数。合成微批含两个样本，每更新累计一次，种子 16，首批格号 32 和 1。两次真实 AdamW 更新的 loss 为 0.257491、0.094669，梯度范数为 6.925852、1.607040。online 与 EMA 的头和 LoRA 均变化，Orbax 写入 pytest 临时目录 `run/2`，重载逐叶与保存前相等。两次前向时间和中间加噪核对通过。此临时产物仅供测试。
- 用 `PYTHONPATH="$PWD" sh /tmp/ur5run /tmp/ur5socket.py` 在本机临时端口测试上述小模型 online。测试替身补上提示词转换后，原客户端 `predict_chunk` 收到有限 (10,7)，元数据为 spline-cm-student、2 次、15 Hz、无后处理，服务已关闭，日志 `/tmp/ur5socket2.log`。未接真实权重、相机或机械臂。
- 下一步用真实 SFT 和数据完成 GPU 短跑与两套权重重载，检查 SciPy 主机回调开销和拟合失败，再做长训。用保留 episode 分别测第一次与第二次解码、拟合偏差、轨迹误差、动态指标和跨块接续，闭环另报成功率。当前结果仅验证实现链路。

### LieSpline 迁移优化分支与方案三交接

- 在本机 macOS arm64 执行 `git branch -m codex/ur5e-cm-liespline-postprocess codex/liespline-transfer-optimization`。基准为 `95b3464`，工作区包含方案一和已有部署入口。历史记录沿用操作时的分支名。
- 用户决定在同一分支实现[迁移设计](docs/ur5e_liespline_cm.md)中方案三的训练与部署。沿用原 SFT teacher 在离散动作空间构造相邻状态，新增样条控制点头、可微解码、末段重建目标和两步采样。实现会话负责验证梯度、权重重载与服务端部署入口并补记实测结果。

### UR5e 部署命令按模型身份命名

- 基于同一分支 `95b3464` 工作区，新增 `policy:ur5e-sft-teacher` 和 `policy:ur5e-cm-student`，均用 `--policy.checkpoint` 指向各自产物。`--policy.postprocess liespline-dp-se3-smoothing` 选择方案一。保留旧命令。CM 默认读取清单中的 SFT 路径，搬迁后可用 `--policy.sft-backbone` 覆盖，原哈希校验仍生效。按用户计划采用多次独立部署，单块配对只作可选分析。
- 环境及回归命令同下，41 项通过，日志 `/tmp/openpi-ur5e-cli-tests.log`。测试涵盖模型入口、清单自动定位、路径失效提示、手动覆盖及旧命令解析。未改训练、采样和权重格式，未使用真实权重或硬件。下一步用实际 CM 步数目录按[部署指南](docs/ur5e_vap_reproduction.md#方案一部署与多次实验)分组测试。

### 方案一实现和本地验收

- 分支 `codex/ur5e-cm-liespline-postprocess`，基准 `95b3464`，本次为工作区修改。macOS arm64、Python 3.11.15、SciPy 1.15.3、JAX CPU。仅在推理端新增可选后处理，保留原 teacher、CM online/EMA、训练配置和权重格式。三组命令与单次请求配对保存见[部署指南](docs/ur5e_vap_reproduction.md#方案一部署与多次实验)。
- [独立拟合器](src/openpi/policies/ur5e_liespline.py) 对照 LieSpline-DP `e27997c`。实测锚点与预测末位姿各重复三次，中间两个控制位姿用锚点切空间最小二乘初始化，按相对位姿对数残差等权拟合（1 m、1 rad），TRF 最多 100 次函数评估。12 个自由变量使用稠密有限差分，上游使用稀疏求解。三次、步距 2、相位 3.5 至 8.0，15 Hz。无跨块缓存。用 `PYTHONPATH=../LieSpline-DP PYTHONDONTWRITEBYTECODE=1 uv run --offline --no-sync python -` 对种子 42 的前 10 个合成块逐一调用上游拟合与解码，绝对变换矩阵逐元素最大差约 7.53e-9。单测固化首个样本第 1、5 帧上游参考值。
- 验证命令 `JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --offline python -m pytest -q src/openpi/training/ur5e_{cm,distillation}_test.py src/openpi/policies/ur5e_{liespline,vap_policy}_test.py examples/real_robot/ur5e_vap_client_test.py src/openpi/transforms_test.py`。40 项通过，日志 `/tmp/openpi-ur5e-spline-tests.log`。覆盖原训练及采样、小模型 LoRA 保存加载、三组 CLI 参数、非平凡归一化、单次推理、消息序列化、静止、小角与跨 π、相位、夹爪、异常输入及未收敛。另用 `uv run --no-sync --offline python -` 在 127.0.0.1 临时端口以固定合成策略验证 WebSocket 服务与客户端，配对调用仅推理一次，普通调用返回相同拟合结果，服务已关闭。8 个 Python 文件的 Ruff 检查、格式和 `git diff --check` 通过。
- 使用 `uv run --offline --no-sync python scripts/benchmark_ur5e_liespline.py`，种子 42，合成转弯和夹爪切换，叠加交替扰动及高斯噪声。预热 5 次后测 100 块，失败 0 块。单块 CPU 后处理 p50 / p95 为 5.71 / 7.04 ms，含位姿转换、拟合和解码。逐帧夹爪和末帧均与输入完全相同。拟合相对原始预测的位置及测地角 RMS 为 7.114 mm 和 0.01960 rad。以下动态只计算同一块内的差分，误差参考无噪合成曲线。

| 指标 | 原始合成预测 | 方案一 |
|---|---:|---:|
| 平移 jerk RMS / p95（m/s³） | 55.72 / 66.84 | 26.57 / 32.00 |
| 基座系角加速度 RMS / p95（rad/s²） | 9.23 / 10.91 | 3.79 / 5.18 |
| 位置 RMSE（mm） | 2.188 | 6.728 |
| 测地角 RMS（rad） | 0.01053 | 0.01705 |
| 块内路径长度均值（mm） | 73.97 | 78.17 |
| 相对锚点的 y 向峰值均值（mm） | 21.99 | 24.06 |

本例动态下降，同时出现转弯过冲和位姿精度损失。未使用真实数据或真实模型权重，未训练、生成 checkpoint 或连接硬件。下一步用已有 SFT teacher 和实际 CM 产物在保留 episode 上配对比较，复核真实示范失真、跨块接缝、端到端耗时和闭环任务成功率。

### 方案一的独立窗口边界检查

- 在上述 macOS 工作区（基准 `95b3464`）执行 `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -`，仅调用 `smooth_chunk`。TCP 锚点全零，10 帧目标只在 x 轴移动，单位 mm。第一组取 1 到 10 的等差数列，第二组给前 9 帧依次叠加 +1、−1 mm 交替扰动，末帧均为 10 mm。用 `np.diff(x_m, n=3) * 15**3` 计算块内 jerk 并取 RMS。
- 无扰动时 jerk RMS 从近零升至 3.69 m/s³，拟合后相对匀速参考的最大偏差为 1.044 mm。交替扰动时从 26.54 降至 3.69 m/s³。该合成对照只检查固定边界与拟合自由度的影响，姿态恒定。后续用真实示范分开检查匀速段、起停段和接缝。

### 方案一实验分支

- 在本机 macOS arm64 执行 `git switch -c codex/ur5e-cm-liespline-postprocess codex/vap-jitter-repro`，从纯 CM 复现提交 `95b3464` 创建方案一分支。工作区沿用 12 月 13 日的[迁移设计](docs/ur5e_liespline_cm.md)及复现指南。
- 用户计划后续部署三组动作进行比较，分别为 π0.5 SFT teacher、两步 CM student 和同一 CM 输出经过 SE(3) 样条拟合后的动作。下一个实现会话负责接入可选后处理、验证三种推理入口并记录命令。当前为分支准备，训练与实机评估另行记录。

## 2026-12-13

### LieSpline-DP 四种迁移方案交接

- 在 openpi `95b3464` 基础上新增 [四种迁移方案与优势对比](docs/ur5e_liespline_cm.md)，从 [复现指南](docs/ur5e_vap_reproduction.md) 链入。记录推理后处理、样条正则、样条端点与控制点 FM teacher 的数据、训练、采样和验收步骤。方案三采用样条重建边界，保留原动作空间配对。四种方法的实际效果待评估。
- 本机 macOS arm64 用 `PYTHONPATH=/Users/luzhenyue/Projects/LieSpline-DP PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -` 在合成的 10 帧带旋转序列上调用 `e27997c` 的 `fit_cumulative_lie_lsq_se3_spline` 和 `eval_se3_cumulative_bspline`。三次、步距 2、显式实测锚点的独立拟合返回 8 个控制位姿、相位 3.5 至 8.0，首尾各 3 个控制位姿的约束及末帧还原误差均小于 `1e-12`。此次未使用真实数据或训练权重。
- 用 Mermaid 在无头 Chrome 中渲染 7 张图，KaTeX 解析 114 处数学表达式，Pandoc GFM 核对 4 张表和加粗，按本地检出核对链接。运行新文档“代码和产物”节的 `uv run --no-sync --offline python -m pytest` 命令，现有 CM、产物、策略与客户端测试共 16 项通过。下一步在训练服务器完成原始配对基线，再对示范和预测运行方案一的拟合误差检查。

### CM 与 LieSpline-DP 的动作表示核对

- 在 macOS arm64 上用 `rg` 和 `sed` 核对 openpi `95b3464` 的 [FM 训练](src/openpi/models/pi0.py)、[UR5e 坐标变换](src/openpi/policies/ur5e_single_camera_policy.py)、[CM 配对与采样](src/openpi/training/ur5e_cm.py)，以及 LieSpline-DP `e27997c` 的单相机配置、`common/bspline_se3_util.py` 和 `policy/bspline_se3/bspline_se3_policy.py`。前者预测归一化 10 帧动作块的流速度，后者默认预测局部控制位姿和夹爪变量上的扩散噪声。动作采样、控制点索引和生成噪声时间各有独立含义。
- 候选方案是复用 `teacher_lora_30k_43ep/29999` 在原动作空间构造相邻噪声状态，在 student 的干净动作估计上试验 SE(3) 样条约束。若改为在控制点空间加噪、积分和重加噪，可单独微调控制点 FM teacher。以上为设计推导，尚未训练或评测。
- 下一步先按 [复现指南](docs/ur5e_vap_reproduction.md) 做配对基线，区分块内抖动和跨块接缝，再用相同的样条拟合分别处理直接 2 步 Euler 与 2 步 CM，检查平滑收益和位姿、转向、时延代价。

### LieSpline-DP 复现仓库接入

- 在本机 macOS（arm64）从 `~/Projects` 执行 `git clone https://github.com/Ironkid-lzy/LieSpline-DP.git LieSpline-DP`，检出 `main` 的 `e27997c4a9dc6bfbfa57917ea750a262715da83c`。按仓库 `AGENTS.md` 添加作者仓库 `upstream`，并用 `git remote -v`、`git rev-parse HEAD` 和 `git status --porcelain=v1` 核对地址、提交与干净工作区。openpi 基准提交为 `95b3464`。
- 根据 LieSpline-DP 的 `progress.md` 和 `AGENTS.md`，已完成 RLinf 采集数据转换和 UR5e 单相机适配。12 月 8 日使用 `final-ema.ckpt` 对真实单相机记录运行策略，以 15 Hz 驱动 MuJoCo 回放，完成 10 条 episode、共 3,335 帧。回放录像和逐帧日志记录在 LieSpline-DP 的 `data/ur5e_recorded_replay/final_ten_checked_20261208/`。这次本地操作核对了源码和记录，未重跑实验。原回放使用记录观测，未做闭环任务成功率和真机部署验收。
- 后续按 openpi 计划先完成 π0.5 的配对评估，固定 VAP 抖动基线，再在独立分支比较 LieSpline-DP 的 SE(3) 样条与跨动作块前缀继承机制。

## 2026-12-10

### UR5e π0.5 CM 蒸馏

- 在 `codex/vap-jitter-repro`（基准 `0e95580`）实现纯 CM 训练、权重重载和 UR5e 推理接口，并补齐中文注释。使用 `teacher_lora_30k_43ep/29999`、原 43 条训练示范及 checkpoint 的归一化统计。训练目标采用末段 Euler，推理采用两次端点预测和中间重加噪。参数、命令和代码入口见 [复现指南](docs/ur5e_vap_reproduction.md)。
- 本机 Python 3.11.15 / JAX 0.5.3 CPU 通过 32 项测试。正式模型形状追踪确认梯度只覆盖动作专家的 10 个 LoRA 参数叶子。测试日志位于 `~/.local/share/openpi/logs/ur5e-cm-only-2026-12-10.log`。
- 下一步在服务器上用真实样本短跑并验证重载，再用相同观测和初始噪声比较 8 步 Euler、直接 2 步 Euler 和 2 步 CM。

<details>
<summary>本地验证命令</summary>

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --offline python -m pytest -q \
  src/openpi/models/pi0_test.py src/openpi/policies/ur5e_vap_policy_test.py \
  examples/real_robot/ur5e_vap_client_test.py src/openpi/training/ur5e_distillation_test.py \
  src/openpi/training/ur5e_cm_test.py src/openpi/transforms_test.py src/openpi/training/data_loader_test.py \
  -k 'not with_real_dataset and not tokenize_prompt and not tokenize_no_prompt'
```

</details>

## 2026-12-08

### openpi 环境配置完成（2026-12-08）

- 按官方 README 选用 `uv`，项目根目录 `/home/zichen/github/openpi/.venv` 已创建，Python 为 uv 管理的 3.11.14；未使用当前激活的 Conda `base` 安装项目依赖。`uv` 版本 0.9.21，依赖版本以现有 `uv.lock` 为准，Git 提交为 `215abfb217dbac7d5f1273282331b9b1866c0479`。
- 实际执行 `GIT_LFS_SKIP_SMUDGE=1 UV_CACHE_DIR=/tmp/openpi-uv-cache uv sync --locked`。沙箱内首次尝试在获取锁定的 LeRobot 修订 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` 时失败，错误为无法解析 `github.com`。允许联网的执行环境中重试仍持续发生 DNS/索引请求重试；`getent hosts github.com pypi.tuna.tsinghua.edu.cn` 均无结果，因此中止重试。
- 后续核查确认 DNS 失败只发生在沙箱内；在允许联网的执行环境中，GitHub 可访问，但默认清华 PyPI 镜像的 HTTPS 连接失败。命令级 `UV_DEFAULT_INDEX=https://pypi.org/simple` 成功获取并构建锁定的 LeRobot 修订。由于直接下载官方 PyPI 大包较慢，执行 `uv export --frozen --no-emit-project --no-emit-workspace --output-file /tmp/openpi-locked-requirements.txt` 导出锁定版本及 SHA256，排除单独安装的 Git 依赖后，使用 `UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ uv pip sync --python .venv/bin/python --require-hashes /tmp/openpi-locked-index-requirements.txt --no-progress` 安装 237 个包；随后执行 `GIT_LFS_SKIP_SMUDGE=1 UV_DEFAULT_INDEX=https://pypi.org/simple uv sync --locked --no-progress`，补齐 LeRobot、openpi 和 openpi-client。README 要求的 `GIT_LFS_SKIP_SMUDGE=1 UV_DEFAULT_INDEX=https://pypi.org/simple uv pip install -e . --python .venv/bin/python --no-progress` 也已成功。`uv sync --locked --offline --no-progress` 最终审计 240 个包通过；`uv.lock` 未修改。以上联网步骤均在允许联网的执行环境中运行。
- 最终 `.venv` 位于项目根目录，约 7.7 GB，Python 3.11.14，JAX 0.5.3，Flax 0.10.2，PyTorch 2.7.1+cu126。主机驱动 580.95.05，可见 RTX 5090（32607 MiB）。JAX 识别 `CudaDevice(id=0)`，32×32 GPU 矩阵乘法结果为 32。PyTorch `torch.cuda.is_available()` 为 True，但实际 GPU 运算失败：锁定的 PyTorch wheel 仅支持到 `sm_90`，RTX 5090 为 `sm_120`，报错 `no kernel image is available for execution on the device`。因此目前可沿 JAX 训练入口继续验证；PyTorch GPU 入口需要另行处理兼容版本，不在本轮环境配置中更改锁文件。数据、权重、norm stats 和训练短跑仍待执行。

### 已完成

- 确认 `zichen-linux` 新地址 `192.168.232.248` 可通过 SSH 登录。
- 已创建 `Ironkid-lzy/openpi`，GitHub API 校验其上游为 `Physical-Intelligence/openpi`。
- 从个人 fork 克隆到 `/home/zichen/github/openpi`，已配置并核对 `origin` 和 `upstream`，ALOHA 和 LIBERO 子模块均检出上游锁定的提交。LIBERO 初始化复用了服务器已有的 Git 对象，当前子模块有独立的对象库。初始提交为 `215abfb217dbac7d5f1273282331b9b1866c0479`。
- Codex `/init` 遇到服务器沙箱错误（`bwrap: setting up uid map: Permission denied`），改为核对上游代码后直接创建 `AGENTS.md`，记录 VAP 复现任务、SFT 优先级、CM 蒸馏对照和 LieSpline-DP 后续计划。
- 服务器预检确认 Ubuntu 24.04.3 LTS、NVIDIA GeForce RTX 5090（32607 MiB）和 `uv` 0.9.21。`uv` 已安装 Python 3.11.14。训练依赖、项目 Python 版本及 CUDA/JAX 或 PyTorch 兼容性待实测。
- 已同步 VAP 复现资料到 [docs/vap_document](docs/vap_document/README.md)，保留算法说明、评估证据和轨迹诊断。核验 121 个源文件及索引链接。目录已加入 `.gitignore`。

### 当前任务

π0.5 在自有 UR5e 数据上的 30,000 步 LoRA teacher 训练已完成，最终 checkpoint 已重载并对真实样本推理；下一阶段是在保留的 episode 上做离线评估，再决定是否开展闭环测试。

### UR5e 自有数据迁移预检（2026-12-08）

- 数据来源：`/home/zichen/github/LieSpline-DP/data/real_robot/episodes_single_camera`，48 条成功示范、15,539 帧、约 743 MB；源数据未修改。全部 15,539 张图像逐帧解码通过，均为 RGB 224×224。`steps.npz` 的字段形状、有限值、15 Hz 时间轴、目标单位四元数、夹爪 `[0,5]` 和图像路径检查通过。
- 数据语义：单相机；实测 TCP 为 UR 基座坐标系下的米和旋转向量，动作标签是预动作观测之后的绝对 TCP 目标（位置加 `xyzw` 四元数）和夹爪目标。时间轴由因果零阶保持得到，不能当作 15 Hz 独立相机采样。所有 episode 的任务指令由用户补充为“把桌上的黄色立方体放入白色盘子里”。
- 已加入 `examples/real_robot/convert_ur5e_to_lerobot.py`、`src/openpi/policies/ur5e_single_camera_policy.py`、`LeRobotUR5eSingleCameraDataConfig` 与 `pi05_ur5e_single_camera_lora` 短跑配置。转换保留原始 episode 边界和绝对目标；训练时将未来目标转换为相对当前实测 TCP 的位移、SO(3) 旋转向量和绝对夹爪开度。详细约定见 `examples/real_robot/README.md`。
- 实际检查命令：`python examples/real_robot/convert_ur5e_to_lerobot.py /home/zichen/github/LieSpline-DP/data/real_robot/episodes_single_camera --audit-only`，通过；逐帧 Pillow 解码 15,539 张图像通过。单相机 mask 与 SO(3) 相对动作往返在系统 Python 中用非平凡旋转样本验证通过。`python -m compileall -q ...` 与 `git diff --check` 通过。相对目标平移第 99 百分位约 0.01997 m；逐分量平移范围约 ±0.02 m，旋转向量范围约 ±0.10 rad。
- 环境状态：项目 `.venv` 的依赖安装由另一会话负责，目前仍未完成。本次转换只使用 `/tmp` 中的独立依赖与 openpi 锁定的 LeRobot 源码；没有修改 `.venv`。归一化统计、checkpoint 和训练仍待执行。

### UR5e LeRobot 转换完成（2026-12-08）

- 使用 openpi 在 `uv.lock` 固定的 LeRobot 提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`。源码归档在 `/tmp`，缺失的转换依赖安装在 `/tmp/openpi-pydeps`；这只是转换运行环境，不是项目的训练环境。
- 实际转换命令：`HF_HOME=/tmp/openpi-hf-cache HF_DATASETS_CACHE=/tmp/openpi-hf-cache/datasets PYTHONPATH=/tmp/openpi-pydeps:/tmp/lerobot-0cf864870cf29f4738d3ade893e6fd13fbd7cdb5 python examples/real_robot/convert_ur5e_to_lerobot.py /home/zichen/github/LieSpline-DP/data/real_robot/episodes_single_camera --output-root data/lerobot`。结果位于 `/home/zichen/github/openpi/data/lerobot/local/ur5e_yellow_cube_white_plate`，约 711 MB，被 `.gitignore` 的 `data/` 规则忽略。原始 episode 目录未写入或覆盖。
- LeRobot v2.1 元数据确认 `48` 条 episode、`15,539` 帧、`15 Hz`、`1` 个任务、`0` 个视频；图像嵌入每条 episode 的 Parquet 文件。使用同一固定版本 `LeRobotDataset` 和 10 步 `delta_timestamps` 重新加载全部帧。每条抽首、中、末帧，共 144 帧，验证图像逐像素一致、实测状态与绝对目标位置/旋转/夹爪一致；样本形状为 `image (3,224,224)`、`state (7,)`、`actions (10,7)`，任务指令正确。另取真实样本通过 openpi 单相机 policy 的输入和输出变换，10 步相对动作与原始绝对动作往返一致。
- 下一步：项目 `.venv` 安装完成后，用 openpi 自身的 `create_torch_dataset` 和数据变换做 batch 检查、计算归一化统计，再运行 π0.5 LoRA 数步 SFT 与 checkpoint 重载。

### UR5e SFT 数据准备（2026-12-08）

- 项目 `.venv` 已可用：Python 3.11.14、JAX 0.5.3、LeRobot 0.1.0。宿主机 RTX 5090（32607 MiB，驱动 580.95.05）在允许 GPU 访问的执行环境中可由 JAX 识别为 `CudaDevice(id=0)`。
- 继续使用已转换且未覆盖源数据的 LeRobot v2.1 数据集：`data/lerobot/local/ur5e_yellow_cube_white_plate`，48 个 episode、15,539 帧。设置 `HF_LEROBOT_HOME=$PWD/data/lerobot`、`OPENPI_DATA_HOME=$PWD/data/openpi_cache` 后，openpi 自身的 `create_torch_dataset` 可读取全部样本；首个 10 步 batch 的状态为 `(1,32)`，动作 `(1,10,32)` 且值有限，只有 `base_0_rgb` 的 mask 为真，任务文本 token 形状 `(1,200)`。
- 执行 `HF_LEROBOT_HOME=$PWD/data/lerobot HF_HOME=/tmp/openpi-hf-cache OPENPI_DATA_HOME=$PWD/data/openpi_cache .venv/bin/python scripts/compute_norm_stats.py --config-name pi05_ur5e_single_camera_lora`，遍历全部 15,539 帧，统计写入 `assets/pi05_ur5e_single_camera_lora/local/ur5e_yellow_cube_white_plate/norm_stats.json`。该文件处于仓库忽略目录。
- 修正新数据配置中重复及缺失的 `@dataclasses.dataclass` 装饰器；`ruff check`、`ruff format` 和 `git diff --check` 通过。执行 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q src/openpi/transforms_test.py src/openpi/training/data_loader_test.py -k 'not with_real_dataset'`，14 项通过、1 项因依赖在线 ALOHA 数据而排除；直接的 UR5e 数据和 batch 检查已通过。
- 官方 `gs://openpi-assets/checkpoints/pi05_base/params` 共 20 个对象、12,441,721,931 字节，下载并按对象大小校验完成，缓存为 `data/openpi_cache/openpi-assets/checkpoints/pi05_base/params`。

### UR5e π0.5 LoRA SFT 短跑（2026-12-08）

- 训练配置 `pi05_ur5e_single_camera_lora` 从官方 `pi05_libero` 派生：`pi05_base` 初始化、10 步动作、单相机 mask、LoRA、batch size 1、五步、默认 AdamW 与 warmup cosine 学习率、无 EMA、无 W&B。训练使用 JAX CUDA，未使用当前不支持 RTX 5090 的 PyTorch GPU 入口。
- 实际命令：`HF_LEROBOT_HOME=$PWD/data/lerobot HF_HOME=/tmp/openpi-hf-cache OPENPI_DATA_HOME=$PWD/data/openpi_cache .venv/bin/python scripts/train.py pi05_ur5e_single_camera_lora --exp-name=ur5e_short_run > /tmp/openpi-ur5e-train.log 2>&1`。进程退出码 0，RTX 5090 峰值观察占用约 28.8 GB。日志中 5 步 loss 分别为 `0.2071, 0.0151, 0.0068, 0.0092, 0.0824`，梯度范数分别为 `2.7229, 0.2930, 0.5352, 0.8405, 0.8694`，均有限且正；训练代码执行了 AdamW 参数更新。该短跑只证明训练链路，不代表策略已学会任务。
- checkpoint 位于 `checkpoints/pi05_ur5e_single_camera_lora/ur5e_short_run/4`，约 8.8 GB，包含 `params`、`train_state` 和任务归一化统计。使用 `policy_config.create_trained_policy` 重载成功，20 个 LoRA 参数叶子均为非零；对真实 LeRobot 第一个观测推理，输出绝对 TCP 目标形状 `(10,7)`、全部有限，首次推理约 9.4 秒（含 JIT 编译）。重载验证日志为 `/tmp/openpi-ur5e-reload.log`。
- 额外尝试在 CPU 上从相同随机种子初始化完整模型以逐项比较 LoRA 参数，以及读取完整优化器状态；二者耗时过长而停止，没有得到直接参数差值。参数更新的证据目前是训练步骤的正梯度范数、非零学习率、训练代码中 `optax.apply_updates` 路径和可重载的训练产物。
- 下一步：正式 teacher 训练需另行确定训练步数、验证集划分和闭环评估，不能把五步短跑的 loss 当作任务成功率。

### UR5e 数据代码注释（2026-12-08）

- 在转换脚本、单相机 policy 和训练配置中补充简短注释，说明源数据约定与因果配对、绝对目标到相对动作的 SO(3) 变换、单相机 mask、episode 边界及五步配置的用途；没有改变数据或训练逻辑。
- `.venv/bin/ruff check`、`ruff format --check`、`git diff --check` 通过。`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q src/openpi/transforms_test.py src/openpi/training/data_loader_test.py -k 'not with_real_dataset'`：14 通过、1 排除（需要在线 ALOHA 数据）。

### UR5e 状态输入修正与重跑（2026-12-08）

- 核对模型和 tokenizer 后发现：首轮 UR5e 配置沿用官方 `pi05_libero` 的 `discrete_state_input=False`。π0.5 不在动作 suffix 中编码连续 state；该设置也不把 state 写入 prompt，因此首轮策略实际上未以实测 TCP 为条件。首轮 `ur5e_short_run/4` 保留为训练链路烟雾测试，不能作为正确的 UR5e 状态条件基线。
- 将 UR5e 配置的模型与 freeze filter 中的 `discrete_state_input` 都设为 `True`。这使用 π0.5 默认的 `Task: ..., State: ...; Action:` 提示格式；归一化后的七维实测 TCP 状态被离散化并作为文本 token 输入。相同任务文本而状态不同的两个样本产生不同 token（50 个有效 token，低于 200 上限）。原始 episode、转换后的 LeRobot 数据和归一化统计未改动；旧 checkpoint 未覆盖。
- 新短跑命令：`HF_LEROBOT_HOME=$PWD/data/lerobot HF_HOME=/tmp/openpi-hf-cache OPENPI_DATA_HOME=$PWD/data/openpi_cache .venv/bin/python scripts/train.py pi05_ur5e_single_camera_lora --exp-name=ur5e_state_conditioned_short_run --overwrite > /tmp/openpi-ur5e-state-conditioned-train.log 2>&1`。`--overwrite` 只清理首次在无 GPU 沙箱中断后留下的同名空目录；随后在可访问 RTX 5090 的环境中运行成功，退出码 0。五步 loss 为 `0.1645, 0.0300, 0.0033, 0.0057, 0.0800`；梯度范数为 `3.1304, 0.4582, 0.3094, 0.3887, 0.8374`，均有限。
- 新 checkpoint：`checkpoints/pi05_ur5e_single_camera_lora/ur5e_state_conditioned_short_run/4`（约 8.8 GB）。使用 `policy_config.create_trained_policy` 重载，对真实 LeRobot 首帧推理输出绝对 TCP 目标 `(10,7)` 且全有限；日志 `/tmp/openpi-ur5e-state-conditioned-reload.log`。这验证训练与重载链路，不代表任务已学会或预训练迁移效果已被量化。后续正式 teacher 训练前需固定验证划分，并比较动作表征及闭环表现。
- 修正后 `.venv/bin/ruff check`、`ruff format --check` 和 `git diff --check` 通过。用 `OPENPI_DATA_HOME=$PWD/data/openpi_cache HF_HOME=/tmp/openpi-hf-cache PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q src/openpi/transforms_test.py src/openpi/training/data_loader_test.py -k 'not with_real_dataset'` 跑测试，14 通过、1 排除。首次未设置 `OPENPI_DATA_HOME` 的测试曾因沙箱无法写入默认 `~/.cache/openpi` 而有 2 项失败，设置已存在的本地缓存路径后通过。

### UR5e 正式 LoRA teacher 训练启动（2026-12-08）

- 当前仓库基准提交 `215abfb217dbac7d5f1273282331b9b1866c0479`；相关配置与加载器修改仍在工作区。环境为 Python 3.11.14、JAX 0.5.3、RTX 5090。正式配置 `pi05_ur5e_single_camera_lora_teacher` 从现有 UR5e 五步 LoRA 配置派生：`pi05_base` 初始化、state token 输入、10 步相对 TCP 动作、batch size 1、30,000 步、每 100 步日志、每 1,000 步 checkpoint、无 EMA/W&B。
- 固定 episode 划分：验证保留 `0, 10, 20, 30, 40`，其余 43 条共 13,792 帧用于训练。转换后的 LeRobot 数据与原始 episode 未修改。锁定版 LeRobot 对非连续 `episodes` 参数和动作时间窗口有索引越界问题；数据加载器改为先按完整原始 episode 索引加载，再选训练行。已检查训练集首、中、末样本的 10 步动作形状和 episode ID，均有效。
- 重新仅用训练集运行归一化统计：`HF_LEROBOT_HOME=$PWD/data/lerobot HF_HOME=/tmp/openpi-hf-cache OPENPI_DATA_HOME=$PWD/data/openpi_cache .venv/bin/python scripts/compute_norm_stats.py --config-name pi05_ur5e_single_camera_lora_teacher`；13,792 帧完成，输出 `assets/pi05_ur5e_single_camera_lora_teacher/local/ur5e_yellow_cube_white_plate/norm_stats.json`，日志 `/tmp/openpi-ur5e-teacher-norm-stats.log`。首次直接使用 LeRobot 的非连续 episode 参数失败于上述索引问题；修正后重跑通过。
- 20:23 在独立进程启动训练：`HF_LEROBOT_HOME=$PWD/data/lerobot HF_HOME=/tmp/openpi-hf-cache OPENPI_DATA_HOME=$PWD/data/openpi_cache .venv/bin/python scripts/train.py pi05_ur5e_single_camera_lora_teacher --exp-name=teacher_lora_30k_43ep`，经 `nohup setsid` 后台运行。日志 `data/training_logs/teacher_lora_30k_43ep.log`，PID 文件 `data/training_logs/teacher_lora_30k_43ep.pid`，checkpoint 目录 `checkpoints/pi05_ur5e_single_camera_lora_teacher/teacher_lora_30k_43ep`。GPU 约用 24,610 MiB 显存，速度约 6.2 step/s。首个 `1000` 步 checkpoint 已完整落盘，约 8.9 GB。
- 首次后台进程 PID `466277` 的标准输出缓冲导致 loss 不能及时进入日志；在 `1000` 步 checkpoint 完成后停止该进程，并以 `PYTHONUNBUFFERED=1`、`--resume` 从 `1000` 步恢复，现行 PID `472039`。恢复日志确认从 `1000` 步的 checkpoint 读取成功，随后 `Step 1100` 平均 loss `0.0379`、梯度范数 `0.4650`，`Step 1200` 平均 loss `0.0317`、梯度范数 `0.4426`，均有限。训练仍在后台运行；该入口不计算验证 loss 或闭环成功率。
- 相关 Ruff、格式和 `git diff --check` 通过；`OPENPI_DATA_HOME=$PWD/data/openpi_cache HF_HOME=/tmp/openpi-hf-cache PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q src/openpi/transforms_test.py src/openpi/training/data_loader_test.py -k 'not with_real_dataset'` 为 14 通过、1 排除。下一步监控 loss 与 checkpoint，训练后在保留的 episode 上做离线评估，再考虑闭环测试。

### UR5e 单相机 policy 注释补充（2026-12-08）

- 在 `src/openpi/policies/ur5e_single_camera_policy.py` 补充中文说明：图像格式、缺失视角的 mask、每个未来目标相对同一当前实测 TCP 的平移与 SO(3) 旋转、夹爪绝对量，以及推理输出的逆变换。只修改注释和文档字符串，未改变策略逻辑。当前基准提交仍为 `215abfb217dbac7d5f1273282331b9b1866c0479`；训练配置、数据来源和外部 checkpoint 路径同上。
- 验证：`.venv/bin/ruff check src/openpi/policies/ur5e_single_camera_policy.py`、`.venv/bin/ruff format --check src/openpi/policies/ur5e_single_camera_policy.py`、`git diff --check` 通过；使用 `.venv/bin/python` 对非平凡姿态的两步目标执行 `Inputs`/`Outputs` 往返及单相机 mask 检查通过。未启动新的训练；下一步仍是监控正式 teacher 并做保留 episode 的离线评估。

### UR5e LoRA teacher 训练完成（2026-12-08）

- 基于提交 `53ae823` 中的 `pi05_ur5e_single_camera_lora_teacher` 配置，从官方 `pi05_base` 初始化，在 RTX 5090 上完成 30,000 步 JAX LoRA SFT。训练数据为 43 条 episode、13,792 帧；`0, 10, 20, 30, 40` 五条 episode 保留给评估。训练集归一化统计与启动、恢复命令见上文；恢复后的日志为 `data/training_logs/teacher_lora_30k_43ep.log`。
- 最后记录的 `Step 29900` 百步平均 loss 为 `0.0078`、梯度范数为 `0.2278`，均有限。日志显示 30,000/30,000 步完成，最终 checkpoint 在 `checkpoints/pi05_ur5e_single_camera_lora_teacher/teacher_lora_30k_43ep/29999`（约 8.7 GB）；Orbax 报告异步保存完成且无错误。训练进程已退出。
- 使用 `policy_config.create_trained_policy` 从该 checkpoint 重载，并对训练集真实单相机观测推理，输出绝对 TCP 目标形状 `(10,7)` 且全部有限；重载日志为 `data/training_logs/teacher_lora_30k_43ep_reload.log`。这证明最终产物可加载和推理，不代表泛化性能或闭环成功率。定时监控已在完成后停用。下一步是在保留 episode 上报告离线位置/姿态误差，再进行任务闭环评估。

## 2026-12-17 UR5e 真实观测与 MuJoCo 回放

- 在 `main` 的 `0e95580` 执行 `git worktree add -b feature/ur5e-sim-replay ../openpi-sim main`。实现提交 `84deafb`。迁移 LieSpline-DP `e27997c` 的 UR5e、Robotiq 85、桌面和回放检查，详见 [复跑说明](examples/real_robot/ur5e_replay/README.md)。独立进程保存动作再渲染，未修改模型、训练、锁文件或两个研究工作树。原仿真 IK 后 OSC 缓存未刷新，使用第 0 帧静止目标核对，刷新前五帧最大位置偏差 94.12 mm，刷新后约 0.013 mm。
- 本轮只加载 `pi05_ur5e_single_camera_lora_teacher` 的 17239 和配套统计量。Python 3.11.14、JAX 0.5.3，使用 CPU 推理，避开方案三训练。渲染使用 Python 3.10.21、MuJoCo 3.2.3、robosuite 1.5.1 和 EGL。执行命令如下，使用默认 8 步 Euler、种子 0、每 10 个目标重新推理，15 Hz。日志位于 `$run.log`、`$run.render.log`、`$run.review.log`。

```bash
cd ~/github/openpi-sim
export UV_PROJECT_ENVIRONMENT="$HOME/github/openpi/.venv" PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD"
export OPENPI_DATA_HOME="$HOME/github/openpi/data/openpi_cache" HF_LEROBOT_HOME="$HOME/github/openpi/data/lerobot"
export JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export MUJOCO_GL=egl NUMBA_DISABLE_JIT=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
DATA="$HOME/github/LieSpline-DP/data/real_robot/episodes_single_camera"
TEACHER="$HOME/openpi_runs/ur5e-vap/pi05_ur5e_single_camera_lora_teacher/ur5e_teacher_b16_17240/17239"
run="$HOME/openpi_runs/ur5e-sim/teacher17239_ep000"
sim="$HOME/miniconda3/envs/liespline-dp-cu128/bin/python"
taskset -c 0-15 nice -n 10 uv run --no-sync --offline python -u -m examples.real_robot.ur5e_replay.predict --episode "$DATA/episode_000" --checkpoint "$TEACHER" --output "$run"
"$sim" -m examples.real_robot.ur5e_replay.render "$run"
"$sim" -m examples.real_robot.ur5e_replay.render "$run" --output "$run/review"
cmp "$run/sim/steps.jsonl" "$run/review/steps.jsonl"
uv run --no-sync --offline python -m pytest -q examples/real_robot/ur5e_replay src/openpi/transforms_test.py
"$sim" -m pytest -q examples/real_robot/ur5e_replay
```

- 留出集 `episode_000` 共 38 块、380 帧。两次回放逐帧日志完全一致，已对照全部未限幅目标与动作块，ffprobe 解码 380 帧，视频 25.33 s。用最终模板重新生成 `$run/review/review.html` 并用 Chrome 验证播放、慢放、告警筛选、跳到第 280 帧和逐帧切换。OpenPI 环境 20 项通过，跳过 MuJoCo 场景测试。仿真环境 10 项通过，跳过 WebSocket 测试。两个环境互补。Ruff、格式及差异检查通过。WebSocket 使用本地模拟策略，未运行三个 student 的权重。
- 位置跳变 13 帧，最大 44.62 mm（第 20 帧）。旋转跳变 2 帧，最大 13.68°（第 280 帧）。均为 10 帧块交接，策略重新锚定在实录状态，不能据此归因为 CM 或真机抖动。夹爪开度预测范围约 [-0.0586, 5.0315]，175 帧超出 [0,5]，第 180、181、195 帧触发反复开合提示。无工作空间越界、仿真桌面接触、饱和或跟踪误差告警。未连接真机。下一步人工检查视频，统一执行步数后用相同留出集复核其余策略。待验收后再合并。

## 2026-12-18 最终 LoRA Teacher 在 GPU 上重跑 episode_000

- `feature/ur5e-sim-replay` 的 `37a5ae3`，沿用上节 Python 3.11、JAX 0.5.3、MuJoCo 3.2.3、robosuite 1.5.1 和 EGL 环境。使用 RTX 5090 重新推理，无训练或真机连接。当前 `~/openpi_runs/ur5e-vap` 是指向 `~/github/openpi/checkpoints/ur5e-vap` 的符号链接。最高步数为 17239，使用该目录中的参数和归一化统计。与上节同一留出示范，steps.npz 的 SHA-256 一致。
- 在 `~/github/openpi-sim` 按上节设置 UV_PROJECT_ENVIRONMENT、PYTHONPATH、缓存及线程数，执行以下命令。输出和日志均保留在仓库外。

```bash
DATA="$HOME/github/LieSpline-DP/data/real_robot/episodes_single_camera/episode_000"
BASE="$HOME/openpi_runs/ur5e-vap/pi05_ur5e_single_camera_lora_teacher/ur5e_teacher_b16_17240"
SIM="$HOME/miniconda3/envs/liespline-dp-cu128/bin/python"
run="$HOME/openpi_runs/ur5e-sim/teacher17239_ep000_gpu_20261218_133213"
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda,cpu uv run --no-sync --offline python -u -m examples.real_robot.ur5e_replay.predict --episode "$DATA" --checkpoint "$BASE/17239" --output "$run" --euler-steps 8 --seed 0 --execute-steps 10 > "$run.predict.log" 2>&1
MUJOCO_GL=egl NUMBA_DISABLE_JIT=1 "$SIM" -m examples.real_robot.ur5e_replay.render "$run" > "$run.render.log" 2>&1
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames,duration,avg_frame_rate,width,height -of csv=p=0 "$run/sim/replay.mp4"
```

- 38 个动作块、380 帧均完成，逐帧对照目标与原始块一致，实测和仿真 TCP、预测及仿真命令均有限。视频 1152×640，15 Hz，25.33 秒。位置跳变 13 帧，最大 45.34 mm（第 20 帧）。旋转跳变 2 帧，最大 13.73°（第 280 帧）。与上次 CPU 回放的位置、旋转告警帧一致，均在重新推理的边界。夹爪目标范围约 [-0.0537, 5.0307]，172 帧超出 [0,5]，第 180、181、195 帧有反复开合告警。未触发工作空间、接触、控制器饱和及跟踪误差告警。下一步在 `$run/sim/review.html` 人工检查上述片段。回放只检查实录观测下的运动，不能作为实机验收。

## 2026-12-18 桌面动作检查台与四种策略的双示范验证

- 仿真分支 `feature/ur5e-sim-replay`，基于 `37a5ae3`，界面提交 `de37992`。沿用上节 GPU、OpenPI、实录目录、权重目录和仿真环境，增加 Tk 8.6 与 X11。使用系统 Tk 解决本机 Conda 中文字体缺失。Student 仅在独立推理进程导入已有 `~/github/openpi-spline` 策略实现，工作树基于 `15d4422`，含未提交改动。验证时 `src/openpi/training/ur5e_distillation.py` 的 SHA-256 为 `1084db356c80ae7fdf762e1d68a5782ad525348d2b9b764ddeeb7211d38ade71`。未改动训练分支，未训练或连接真机。
- 由 Tk 的「开始仿真」启动独立 Python 3.11 进程。默认选择留出示范 `episode_000` 和 `episode_010`，依次加载四种策略，每批只加载一次权重，使用相同示范顺序，种子 0，每个观测执行 10 帧，15 Hz。Teacher 为 `pi05_ur5e_single_camera_lora_teacher/ur5e_teacher_b16_17240/17239`，Euler 8 步。纯 CM、方案一为 `cm_b16_17240_8h/4000`，方案三为 `spline_cm_b16_17240_7h_aot/3400`，使用各自记录的 Teacher、online 权重和两次网络调用。只有方案一启用额外平滑。
- 输出根目录 `~/openpi_runs/ur5e-sim`。前三个 Student 短测和脚本调试结果放在 `gui_validation_f0XZg4`，每条 20 帧。完整批次如下，每批有 `inference.log`、各示范的 `manifest.json`、`chunks.jsonl` 及 `inspection/steps.jsonl` 和 `inspection/summary.json`。表内两个数字按示范 000、010 排列。

| 策略 | 完整批次目录 | 位置跳变帧数 | 旋转跳变帧数 |
|---|---|---|---|
| Teacher | `teacher_20261218_135025_380288` | 13 / 9 | 2 / 7 |
| 纯 CM | `cm_20261218_135249_375024` | 14 / 7 | 5 / 8 |
| 方案一 | `smooth_20261218_135319_998394` | 16 / 12 | 4 / 8 |
| 方案三 | `spline-cm_20261218_135352_697173` | 17 / 12 | 4 / 8 |

在 `~/github/openpi-sim` 沿用上文环境变量，实际执行以下检查。界面自动化脚本为本机临时文件，可用桌面入口和相同选择复跑。

```bash
xvfb-run -a -s "-screen 0 1600x1100x24" "$SIM" -u /tmp/ur5e_ui_test.py
for test in /tmp/ur5e_students_full.py /tmp/ur5e_history.py; do
  xvfb-run -a -s "-screen 0 1600x1100x24" /lib64/ld-linux-x86-64.so.2 --preload /usr/lib/x86_64-linux-gnu/libtcl8.6.so:/usr/lib/x86_64-linux-gnu/libtk8.6.so "$SIM" -u "$test"
done
python /tmp/ur5e_verify_full.py
D=examples/real_robot/ur5e_replay
uv run --no-sync --offline ruff check "$D"
uv run --no-sync --offline ruff format --check "$D"
xvfb-run -a -s "-screen 0 1600x1100x24" "$SIM" -m pytest -q "$D"
JAX_PLATFORMS=cpu uv run --no-sync --offline python -m pytest -q "$D" src/openpi/transforms_test.py
ROOT="$HOME/openpi_runs/ur5e-sim"
nohup setsid ./scripts/ur5e_viewer.sh --run "$ROOT/teacher_20261218_135025_380288" </dev/null >"$ROOT/viewer_20261218_135511.log" 2>&1 &
cmp "$ROOT/inspect_20261218_135512_193230/episode_000/inspection/steps.jsonl" "$ROOT/teacher_20261218_135025_380288/episode_000/inspection/steps.jsonl"
```

- 仿真环境通过 12 项、跳过 WebSocket。OpenPI 环境通过 21 项、跳过两项仿真测试。Ruff、格式和差异检查通过。Xvfb 验证播放、暂停、视角、定位告警、两条切换和最近四批恢复。实际桌面 `:1` 用 xwininfo 和 xprop 确认窗口可见、已获焦点，首条日志复算一致。
- 四批各完成 380 + 408 帧，共 3152 帧。逐帧检查目标与预测块一致，实测及仿真 TCP 有限，方案一额外核对平滑前目标。各批都有夹爪数值越界，仿真已限幅。四种策略的第 010 条第 80 帧都有旋转跟踪误差告警。下一步人工慢放第 000 条第 20、280 帧与第 010 条第 80 帧。注意实录重新锚定与动作块边界影响，不能据此判断实机安全或策略优劣。待人工验收后再合并。

## 2026-12-18 仿真功能验收与主线合并

- 用户验收了桌面检查台。合并前 `main` 为 `0e95580`，`feature/ur5e-sim-replay` 已推送到 `1ae21ec`，包含离线回放 `84deafb` 和交互界面 `de37992`。在独立工作树运行 `git merge --no-ff --no-commit feature/ur5e-sim-replay`，合并内容与已验收的仿真分支一致。本次只做版本集成，没有训练、加载新权重或连接真机。
- 沿用上节的两个环境，JAX 使用 CPU。运行 `uv run --no-sync --offline python -m pytest -q examples/real_robot/ur5e_replay src/openpi/transforms_test.py`，21 项通过、2 项跳过。运行 `xvfb-run -a -s "-screen 0 1600x1100x24" "$SIM" -m pytest -q examples/real_robot/ur5e_replay`，12 项通过、1 项跳过。跳过项由另一环境覆盖。Ruff 和差异检查通过。
- 下一步将 `codex/vap-jitter-repro` 的 `95b3464` 变基到新主线，在变基后的同一 CM 提交上重放 `codex/liespline-transfer-optimization` 的 `15d4422`。两个研究工作树的本地实验改动独立保留。
