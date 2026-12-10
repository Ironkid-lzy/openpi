"""装配 UR5e 的原 Euler teacher 或两步 CM student。

两个采样器共用 teacher checkpoint 的归一化统计和 UR5e 观测、动作转换。
"""

from pathlib import Path
from typing import Literal

from openpi.policies import policy_config
from openpi.training import ur5e_distillation

Method = Literal["euler", "cm"]
Weights = Literal["online", "ema"]


def create_policy(
    teacher_checkpoint: str | Path,
    *,
    method: Method,
    artifact: str | Path | None = None,
    num_steps: int | None = None,
    weights: Weights = "online",
    default_prompt: str | None = None,
):
    """检查方法与参数组合, 加载 teacher 和可选的 CM LoRA。

    Euler 可指定调用次数。CM 固定做两次端点预测。两个采样器都接到统一的 Policy 接口。
    """
    if method not in ("euler", "cm"):
        raise ValueError(f"Unknown UR5e VAP method: {method!r}")
    if method == "euler":
        if artifact is not None or (num_steps is not None and num_steps < 1):
            raise ValueError("Euler accepts a positive num_steps and no distillation artifact")
    elif artifact is None or num_steps is not None:
        raise ValueError(f"{method} requires an artifact and uses its fixed sampler")
    if weights != "online" and not (method == "cm" and weights == "ema"):
        raise ValueError("EMA weights can only be selected for CM")

    teacher = ur5e_distillation.load_teacher(teacher_checkpoint)
    model = teacher.model
    sample_kwargs = {}
    if method == "euler":
        action_calls = num_steps if num_steps is not None else ur5e_distillation.TEACHER_STEPS
        sample_kwargs["num_steps"] = action_calls
    else:
        from openpi.training import ur5e_cm

        params = ur5e_distillation.load_artifact(teacher, artifact, weights=weights)
        model = ur5e_cm.make_inference_model(model, params)
        action_calls = len(ur5e_cm.SAMPLING_SIGMAS)

    data_config = teacher.config.data.create(teacher.config.assets_dirs, teacher.config.model)
    return policy_config.create_policy_from_model(
        model,
        data_config,
        teacher.norm_stats,
        sample_kwargs=sample_kwargs,
        default_prompt=default_prompt,
        metadata={
            **(teacher.config.policy_metadata or {}),
            "method": method,
            "action_network_calls": action_calls,
            "action_frame": "UR base",
            "action_format": "xyz_m_rotvec_rad_gripper_q",
            "action_horizon": teacher.model.action_horizon,
        },
    )
