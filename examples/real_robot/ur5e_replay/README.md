# UR5e 真实观测离线回放

从仓库根目录运行。在 OpenPI 环境中用记录的相机、TCP、夹爪和任务指令推理，再用单独的 MuJoCo 环境播放已保存的目标。回放没有真机控制接口。策略始终使用实录观测，仿真状态只用于控制和记录。

## 使用本机 Teacher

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
