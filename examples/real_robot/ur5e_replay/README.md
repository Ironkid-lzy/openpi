# UR5e 真实观测离线回放

从仓库根目录运行。在 OpenPI 环境中用记录的相机、TCP、夹爪和任务指令推理，再用单独的 MuJoCo 环境播放已保存的目标。回放没有真机控制接口。策略始终使用实录观测，仿真状态只用于控制和记录。

## 桌面动作检查台

在本机图形桌面打开交互式 MuJoCo 视窗。只需启动一个程序。推理和仿真使用各自的 Python 环境，无需手动启动服务。

```bash
cd ~/github/openpi-sim
./scripts/ur5e_viewer.sh
```

1. 在左侧选择策略与 checkpoint，默认选择训练步数最大的目录。Teacher 使用 8 步 Euler。纯 CM 与方案一使用同一份 CM 权重，方案一另外对动作做 LieSpline 平滑。方案三选择独立的 Spline-CM 权重。Student 默认选 `online`，可改用 `ema`。
2. 单击示范名称即可选中或取消，可多选。默认选 `episode_000` 和 `episode_010`。也可点击「留出集 5 条」。默认每块执行 10 帧，设为 1 就每帧重新读一次观测并推理。
3. 点击「开始仿真」。每批只加载一次模型，整批推理完成后自动播放第一条，播完自动切到下一条。推理中可取消。中央标题标明当前回放的模型和示范，切换左侧选项只影响下一批。
4. 左键拖动旋转，右键拖动平移，滚轮缩放。空格播放或暂停，左右键逐帧，支持慢放、拖动时间轴、切换上一条或下一条。当前示范的物理仿真会提前计算，浅色进度区域可回看。转动视角和跳帧不改变仿真状态。
5. 右侧同步显示当前实录 RGB、实测 TCP、未限幅的预测目标和仿真步进后的 TCP。下方标明本块使用的观测帧。橙色标记对应告警列表，点击列表可暂停并定位。默认「动作告警」排除夹爪数值越界，仍包含夹爪反复开合。切换「全部告警」可查看所有标记。
6. 用「最近推理」重看整批结果，也可点「打开预测目录」选择含 `manifest.json` 的单条预测或整批目录，或使用 `./scripts/ur5e_viewer.sh --run /path/to/predictions` 在首帧暂停。回看只需要实录数据和预测文件，无需再次加载权重。

「查看输出」打开本批目录。默认根目录为 `~/openpi_runs/ur5e-sim`。新推理保留 `inference.log` 和各示范的预测文件。每条示范完成物理计算后写入 `episode_*/inspection/{steps.jsonl,summary.json}`。提前切换可能导致该条尚未写入。重开历史结果写入新的 `inspect_*` 目录。需要视频时对单条预测运行下文的 `render`。

本机默认使用 `~/miniconda3/envs/liespline-dp-cu128/bin/python` 渲染，依赖 Tk、EGL 和图形桌面。可通过 `UR5E_SIM_PYTHON` 覆盖。启动脚本为本机 Conda 环境加载支持中文字体的系统 Tk 8.6。其他路径用 `--help` 查看。路径以仓库根目录为基准。

| 参数 | 本机默认值 | 用途 |
|---|---|---|
| `--openpi` | `~/github/openpi` | Python 3.11 的 `.venv` 与数据缓存 |
| `--research` | `~/github/openpi-spline` | 仅 Student 推理子进程导入其中的 `ur5e_vap_policy` 及相关模块 |
| `--models` | `~/openpi_runs/ur5e-vap` | Teacher checkpoint 和带方法标识的 Student 权重目录 |
| `--dataset` | `~/github/LieSpline-DP/data/real_robot/episodes_single_camera` | 实录示范 |
| `--output` | `~/openpi_runs/ur5e-sim` | 预测、检查记录及历史菜单来源 |

本地推理按观测帧号与种子 0 生成初始噪声。CM 的中间重加噪由策略本身管理。对照时保持示范顺序、执行步数和权重类型一致。此工具用于人工检查动作，场景和告警的适用范围见文末。

## 命令行使用本机 Teacher

下面这组命令使用本机已有的两个 Python 环境，并把新结果写到仓库外。每次使用新目录。首次检查可在推理命令后加 `--max-frames 20`。

```bash
cd ~/github/openpi-sim
export UV_PROJECT_ENVIRONMENT="$HOME/github/openpi/.venv"
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src:$PWD"
export OPENPI_DATA_HOME="$HOME/github/openpi/data/openpi_cache"
export HF_LEROBOT_HOME="$HOME/github/openpi/data/lerobot"
DATA="$HOME/github/LieSpline-DP/data/real_robot/episodes_single_camera"
TEACHER="$HOME/openpi_runs/ur5e-vap/pi05_ur5e_single_camera_lora_teacher/ur5e_teacher_b16_17240/17239"
RUN="$HOME/openpi_runs/ur5e-sim/teacher_000_$(date +%Y%m%d_%H%M%S)"
SIM="$HOME/miniconda3/envs/liespline-dp-cu128/bin/python"

JAX_PLATFORMS=cpu uv run --no-sync python -m examples.real_robot.ur5e_replay.predict \
  --episode "$DATA/episode_000" --checkpoint "$TEACHER" --output "$RUN" \
  --euler-steps 8 --seed 0 --execute-steps 10

MUJOCO_GL=egl NUMBA_DISABLE_JIT=1 "$SIM" -m examples.real_robot.ur5e_replay.render "$RUN"
xdg-open "$RUN/sim/review.html"
```

- 推理端依赖仓库的 Python 3.11 环境。上面的 CPU 命令可与 GPU 训练共存。GPU 空闲时可去掉 `JAX_PLATFORMS=cpu`。本地 Teacher 用配置 `pi05_ur5e_single_camera_lora_teacher` 和 checkpoint 自带的统计量。每块初始噪声由种子和观测帧号生成。
- 回放端只需要本仓库的代码和原始实录数据。原 LieSpline-DP 环境已满足依赖。重建时使用独立环境，例如 `uv venv --python 3.10 /tmp/ur5e-render`，然后 `uv pip install --python /tmp/ur5e-render/bin/python -r examples/real_robot/ur5e_replay/requirements.txt`，将 `SIM` 改为该解释器。Linux 无显示器渲染需可用的 EGL。若设置过空字符串 `CUDA_VISIBLE_DEVICES`，运行回放前用 `unset CUDA_VISIBLE_DEVICES` 清除。OpenPI 锁定的 MuJoCo 版本不同，请保留两个独立环境。
- 输入为原始单条示范目录，包含 `meta.json`、`steps.npz` 与 RGB 文件，沿用 [转换脚本](../convert_ur5e_to_lerobot.py) 的校验。当前留出集 LeRobot 索引 0、10、20、30、40 分别对应原始目录 `episode_000`、`episode_010`、`episode_021`、`episode_031`、`episode_042`。按目录逐条运行并使用不同的 RUN。
- 默认观测帧为 0、10、20……。每次从当前实录帧推理 10 个绝对目标，按 15 Hz 执行。设置 `--execute-steps K` 后，每块只执行前 K 个目标，下一次使用第 K 帧的新实录观测，K 为 1 到 10。最后一块按剩余帧数截断。这里没有模拟推理等待或提前请求。

## 换用 WebSocket 策略

在包含相应模型的工作树启动 UR5e OpenPI policy server，可使用 Teacher、CM、CM 加后处理或样条端点 CM。仿真分支无需导入相应训练代码。在上面的环境变量仍有效时，替换推理命令并使用新目录。

```bash
RUN="$HOME/openpi_runs/ur5e-sim/ws_000_$(date +%Y%m%d_%H%M%S)"
uv run --no-sync python -m examples.real_robot.ur5e_replay.predict \
  --host 127.0.0.1 --port 8000 --episode "$DATA/episode_000" --output "$RUN"
"$SIM" -m examples.real_robot.ur5e_replay.render "$RUN"
```

客户端把实录发给指定服务，需选择可信的 UR5e 服务。服务端管理 checkpoint、采样步数和随机数，回放记录其返回的 metadata，未包含的权重标识需随服务启动命令另记。支持用 `--prompt` 替换默认的黄块放入白盘任务。每个响应必须提供有限的 `actions[10,7]`，按 UR 基座系的 XYZ（米）、旋转向量（弧度）、夹爪开度 q（0 到 5）排列。服务同时返回 `raw_actions` 时会保存拟合前结果，默认执行 `actions`。

## 检查结果

在浏览器打开 `sim/review.html`，与 `replay.mp4` 保持在同一目录。左侧为数据集画面，右侧为仿真动作。可点击告警或曲线跳转，使用左右键逐帧检查。时间从 0 开始，帧号从 0 开始。重新渲染同一份预测时加 `--output "$RUN/review2"`。

| 路径 | 内容 |
|---|---|
| `manifest.json` | 数据源路径、步骤文件 SHA-256、策略、指令、执行步数和完成状态 |
| `chunks.jsonl` | 每次请求的观测帧、耗时、完整动作块及可选的拟合前结果 |
| `sim/steps.jsonl` | 实录时间戳、动作前实测 `recorded_tcp`、原始下发目标 `target`、仿真限幅后 `applied_target`、OSC 命令及步进后 `sim_tcp`。前两个 TCP 来源和仿真状态分别保留，`before_postprocess` 仅用于有后处理的响应 |
| `sim/summary.json` | 首帧 IK 对齐结果、执行帧数、检测阈值及各类告警的帧号 |
| `sim/replay.mp4` | 实录与仿真并排 H.264 视频，15 fps |

先检查跨块目标是否跳变，以及夹爪是否反复切换。第 0 帧与实测姿态比较，后续与前一条未限幅目标比较，旋转按 SO(3) 相对角度计算。位置超过 26.67 mm、旋转超过 0.1333 rad 标记跳变。实录观测每次重新提供锚点，跨块差异可能含有预测和实录轨迹的偏离。夹爪以 2.5 为开合阈值，间隔少于 8 帧再次反向时告警。工作空间和夹爪越界先记录再对仿真副本限幅。控制器饱和、步进前跟踪偏差超过 5 cm 或 15°、步进后检测到机械臂或夹爪接触桌面或地面均单独记录。

场景迁自 [LieSpline-DP e27997c](https://github.com/Ironkid-lzy/LieSpline-DP/tree/e27997c4a9dc6bfbfa57917ea750a262715da83c/liespline_dp/sim/ur5e_motion_replay)，保留 [MIT 许可](LICENSE.LieSpline-DP)。首帧 IK 后强制刷新 OSC 状态，防止控制器沿用对齐前的参考位姿。仿真只有 UR5e、Robotiq 85 和桌面，工具偏移、夹爪开度和桌面位置尚未实机标定。不能用本回放判断抓放成功或真机安全。
