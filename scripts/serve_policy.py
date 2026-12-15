"""将所选 openpi 策略暴露为 WebSocket 推理服务。

入口根据命令行选项加载标准策略或 UR5e 蒸馏策略。客户端经同一协议请求动作块。
"""

import dataclasses
import enum
import logging
import socket
from typing import Literal

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Ur5eSftTeacher:
    """UR5e π0.5 SFT teacher, 默认使用 8 步 Euler 采样。"""

    checkpoint: str
    num_steps: int = 8
    postprocess: Literal["none", "liespline-dp-se3-smoothing"] = "none"


@dataclasses.dataclass
class Ur5eCmStudent:
    """UR5e 两步 CM student, 从蒸馏产物的清单定位 SFT 主干。"""

    # CM step directory containing manifest.json, online/ and ema/.
    checkpoint: str
    # Override the recorded SFT backbone path after moving checkpoints.
    sft_backbone: str | None = None
    weights: Literal["online", "ema"] = "online"
    # Smooth physical TCP poses in SE(3) after sampling and unnormalization.
    postprocess: Literal["none", "liespline-dp-se3-smoothing"] = "none"


@dataclasses.dataclass
class Ur5eSplineCmStudent:
    """UR5e 两步样条端点 CM student。"""

    checkpoint: str
    sft_backbone: str | None = None
    weights: Literal["online", "ema"] = "online"


@dataclasses.dataclass
class Ur5eVap:
    """兼容旧版 UR5e VAP 命令。"""

    teacher_checkpoint: str
    method: Literal["euler", "cm"] = "euler"
    artifact: str | None = None
    num_steps: int | None = None
    # Fit the physical TCP chunk and return raw_actions alongside actions.
    liespline: bool = False
    weights: Literal["online", "ema"] = "online"


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default | Ur5eSftTeacher | Ur5eCmStudent | Ur5eSplineCmStudent | Ur5eVap = dataclasses.field(
        default_factory=Default
    )


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment.

    为已有的标准环境选择预设训练配置和 checkpoint。
    """
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments.

    根据子命令选择加载方式。UR5e 可加载原 teacher 或叠加 CM LoRA。
    """
    match args.policy:
        case Ur5eSftTeacher() as teacher:
            from openpi.policies import ur5e_vap_policy

            return ur5e_vap_policy.create_policy(
                teacher.checkpoint,
                method="euler",
                num_steps=teacher.num_steps,
                liespline=teacher.postprocess == "liespline-dp-se3-smoothing",
                default_prompt=args.default_prompt,
            )
        case (Ur5eCmStudent() | Ur5eSplineCmStudent()) as student:
            from openpi.policies import ur5e_vap_policy

            return ur5e_vap_policy.create_policy(
                student.sft_backbone,
                method="spline-cm" if isinstance(student, Ur5eSplineCmStudent) else "cm",
                artifact=student.checkpoint,
                weights=student.weights,
                liespline=isinstance(student, Ur5eCmStudent) and student.postprocess == "liespline-dp-se3-smoothing",
                default_prompt=args.default_prompt,
            )
        case Ur5eVap():
            from openpi.policies import ur5e_vap_policy

            return ur5e_vap_policy.create_policy(
                args.policy.teacher_checkpoint,
                method=args.policy.method,
                artifact=args.policy.artifact,
                num_steps=args.policy.num_steps,
                weights=args.policy.weights,
                liespline=args.policy.liespline,
                default_prompt=args.default_prompt,
            )
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config), args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    """构建策略并启动 WebSocket 服务。首个连接消息会发送策略的元数据。"""
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
