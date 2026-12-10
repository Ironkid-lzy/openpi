# UR5e single-camera data for π0.5

See [offline UR5e motion replay](ur5e_replay/README.md) to inspect a policy in MuJoCo before deployment.

The source is `/home/zichen/github/LieSpline-DP/data/real_robot/episodes_single_camera`.
It contains 48 successful episodes and 15,539 frames at 15 Hz. Each frame has
one 224×224 RGB image, a measured TCP pose and gripper opening, and the
subsequent absolute target pose and gripper command. All poses use the UR base
frame. Target quaternions use `xyzw`; measured orientation uses a rotation
vector. The recording metadata says timestamps are host read-completion times,
and the 15 Hz series was formed by causal zero-order hold. Thus the sampling
grid does not represent new camera observations at every point.

The data is **not** directly compatible with openpi's LeRobot loader. Use the
converter to make a local LeRobot dataset. It preserves each episode boundary,
stores target poses as absolute `[xyz, rotvec, gripper]`, and writes one actual
camera stream. The policy transform makes each 10-step target relative to the
current measured TCP using SO(3) rotation composition; gripper opening stays
absolute in `[0,5]`. The model sees the single camera as `base_0_rgb`; the
missing wrist cameras are zero-filled and masked out. No fake views are used.

The task prompt for all episodes is: “Put the yellow cube on the table into the
white plate.” This description was supplied by the dataset owner; it was not
recorded in the raw episodes.

The converted dataset defaults to this repository's ignored `data/lerobot`
directory. It does not change the source episodes. The full conversion was run
on 2026-12-08 with openpi's pinned LeRobot commit. The resulting LeRobot v2.1
dataset has 48 episodes and 15,539 frames at
`data/lerobot/local/ur5e_yellow_cube_white_plate`. The pinned LeRobot loader
read it successfully; 144 sampled frames matched source images, states, and
action targets. With the project's `uv` environment installed, reproduce it
using:

```bash
export HF_LEROBOT_HOME="$PWD/data/lerobot"
uv run examples/real_robot/convert_ur5e_to_lerobot.py \
  /home/zichen/github/LieSpline-DP/data/real_robot/episodes_single_camera --audit-only
uv run examples/real_robot/convert_ur5e_to_lerobot.py \
  /home/zichen/github/LieSpline-DP/data/real_robot/episodes_single_camera
uv run scripts/compute_norm_stats.py --config-name pi05_ur5e_single_camera_lora
uv run scripts/train.py pi05_ur5e_single_camera_lora --exp-name=ur5e_state_conditioned_short_run
```

The short-run config derives from `pi05_libero`: π0.5, 10-step actions and
`pi05_base` weights. It uses LoRA, batch size 1, five steps, no EMA, and no
Weights & Biases. The local dataset, statistics, weight cache and checkpoint
are under the repository's ignored `data/`, `assets/` and `checkpoints/`
directories. Set `HF_LEROBOT_HOME="$PWD/data/lerobot"` and
`OPENPI_DATA_HOME="$PWD/data/openpi_cache"` before loading the data or weights.
Unlike the official LIBERO config, this UR5e config enables π0.5's discrete
state input. Its tokenizer includes the normalized measured TCP state in the
prompt, which is needed to condition predictions on the reference pose used
for relative action labels. The first five-step checkpoint at
`checkpoints/pi05_ur5e_single_camera_lora/ur5e_short_run/4` used the earlier
state-free config and is retained only as a pipeline smoke test. See
`progress.md` for the corrected short-run result. Neither run establishes
task success.

For the longer LoRA teacher run, `pi05_ur5e_single_camera_lora_teacher` holds
out episodes `0, 10, 20, 30, 40` and trains on the other 43 episodes. Its
normalization statistics come from those 43 episodes only, under a separate
assets directory. It starts again from `pi05_base` and runs 30,000 steps with
batch size 1, logging every 100 steps and saving every 1,000 steps:

```bash
export HF_LEROBOT_HOME="$PWD/data/lerobot"
export OPENPI_DATA_HOME="$PWD/data/openpi_cache"
uv run scripts/compute_norm_stats.py --config-name pi05_ur5e_single_camera_lora_teacher
uv run scripts/train.py pi05_ur5e_single_camera_lora_teacher --exp-name=teacher_lora_30k_43ep
```

The held-out episodes are reserved for offline evaluation; this training run
does not itself report a validation loss or task success rate.

At deployment, the returned 7D actions are absolute UR-base-frame TCP targets
and gripper opening. The inference observation must contain
`observation/image` and `observation/state` with the same conventions as the
training data, plus the task prompt. Servo timing and hardware safety require
independent validation before robot execution.

For the CM implementation and policy server commands,
see the [UR5e VAP reproduction guide](../../docs/ur5e_vap_reproduction.md).
