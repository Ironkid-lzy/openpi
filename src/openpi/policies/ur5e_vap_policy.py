"""装配 UR5e 的原 Euler teacher 或两步 CM student。

两个采样器共用 teacher checkpoint 的归一化统计和 UR5e 观测、动作转换。
"""

import json
from pathlib import Path
import time
from typing import Literal

import numpy as np
from openpi_client import base_policy

from openpi.policies import policy_config
from openpi.policies import ur5e_liespline
from openpi.training import ur5e_distillation

Method = Literal["euler", "cm", "spline-cm"]
Weights = Literal["online", "ema"]


class LieSplinePolicy(base_policy.BasePolicy):
    """保存输入锚点, 一次采样同时返回原始和拟合后的物理动作。"""

    def __init__(self, policy):
        self._policy = policy
        self.metadata = {**policy.metadata, "postprocess": "liespline-dp-se3-smoothing", "action_hz": 15}

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected finite UR5e state [7]")
        tcp = state[:6].copy()
        output = self._policy.infer(obs, noise=noise)
        start = time.perf_counter()
        raw = output["actions"]
        smoothed = ur5e_liespline.smooth_chunk(tcp, raw)
        elapsed = (time.perf_counter() - start) * 1000
        return {
            **output,
            "actions": smoothed,
            "raw_actions": raw,
            "policy_timing": {**output["policy_timing"], "liespline_ms": elapsed},
        }

    def reset(self):
        self._policy.reset()


def _recorded_backbone(artifact: str | Path) -> Path:
    manifest_path = Path(artifact).expanduser() / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    recorded = manifest.get("teacher_checkpoint")
    if not isinstance(recorded, str) or not recorded.strip() or not Path(recorded).expanduser().is_dir():
        raise ValueError(
            f"SFT backbone from {manifest_path} is unavailable ({recorded!r}). "
            "Set --policy.sft-backbone to the matching SFT checkpoint directory."
        )
    return Path(recorded).expanduser()


def create_policy(
    teacher_checkpoint: str | Path | None,
    *,
    method: Method,
    artifact: str | Path | None = None,
    num_steps: int | None = None,
    weights: Weights = "online",
    liespline: bool = False,
    default_prompt: str | None = None,
):
    """检查方法与参数组合, 加载 teacher 和可选的 CM LoRA。

    Euler 可指定调用次数。CM 固定做两次端点预测。两个采样器都接到统一的 Policy 接口。
    """
    if method == "spline-cm" and liespline:
        raise ValueError("Spline CM cannot use LieSpline postprocessing")
    if method not in ("euler", "cm", "spline-cm"):
        raise ValueError(f"Unknown UR5e VAP method: {method!r}")
    if method == "euler":
        if artifact is not None or (num_steps is not None and num_steps < 1):
            raise ValueError("Euler accepts a positive num_steps and no distillation artifact")
    elif artifact is None or num_steps is not None:
        raise ValueError(f"{method} requires an artifact and uses its fixed sampler")
    if weights != "online" and not (method != "euler" and weights == "ema"):
        raise ValueError("EMA weights can only be selected for CM")

    if teacher_checkpoint is None:
        if artifact is None:
            raise ValueError("SFT teacher requires a checkpoint")
        teacher_checkpoint = _recorded_backbone(artifact)
    teacher = ur5e_distillation.load_teacher(teacher_checkpoint)
    model = teacher.model
    sample_kwargs = {}
    if method == "euler":
        action_calls = num_steps if num_steps is not None else ur5e_distillation.TEACHER_STEPS
        sample_kwargs["num_steps"] = action_calls
    else:
        from openpi.training import ur5e_cm
        from openpi.training import ur5e_spline

        params = ur5e_distillation.load_artifact(teacher, artifact, weights=weights, method=method)
        geometry = ur5e_spline.Geometry.from_teacher(teacher) if method == "spline-cm" else None
        model = ur5e_cm.make_inference_model(model, params, geometry=geometry)
        action_calls = len(ur5e_cm.SAMPLING_SIGMAS)

    data_config = teacher.config.data.create(teacher.config.assets_dirs, teacher.config.model)
    policy = policy_config.create_policy_from_model(
        model,
        data_config,
        teacher.norm_stats,
        sample_kwargs=sample_kwargs,
        default_prompt=default_prompt,
        metadata={
            **(teacher.config.policy_metadata or {}),
            "model_role": "sft-teacher" if method == "euler" else f"{method}-student",
            **({"action_hz": 15, "weights": weights} if method == "spline-cm" else {}),
            "postprocess": "none",
            "method": method,
            "action_network_calls": action_calls,
            "action_frame": "UR base",
            "action_format": "xyz_m_rotvec_rad_gripper_q",
            "action_horizon": teacher.model.action_horizon,
        },
    )
    return LieSplinePolicy(policy) if liespline else policy
