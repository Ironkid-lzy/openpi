"""给原 UR5e 控制程序提供 WebSocket 推理接口。

本文件负责组装观测和验证模型返回的绝对目标。命令何时下发由原控制程序负责。
"""

from typing import NamedTuple

import numpy as np
from openpi_client import base_policy
from openpi_client import websocket_client_policy

DEFAULT_PROMPT = "Put the yellow cube on the table into the white plate."


class ChunkPair(NamedTuple):
    """同一次推理的原始动作、拟合动作和服务端拟合耗时。"""

    raw_actions: np.ndarray
    actions: np.ndarray
    liespline_ms: float


def _validated_chunk(value) -> np.ndarray:
    actions = np.asarray(value, dtype=np.float32)
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError("Policy returned an invalid UR5e action chunk; expected finite [10, 7]")
    return actions


class UR5eVapClient:
    """封装输入和输出检查。动作何时提交由现有控制程序管理。"""

    def __init__(self, policy: base_policy.BasePolicy):
        """保存具有 infer 接口的策略对象, 便于连接真实服务或注入模拟策略做测试。"""
        self._policy = policy

    @classmethod
    def connect(cls, host: str, port: int = 8000) -> "UR5eVapClient":
        """连接现有 WebSocket 推理服务并返回客户端。硬件端只需 openpi-client 和 NumPy。"""
        return cls(websocket_client_policy.WebsocketClientPolicy(host=host, port=port))

    def predict_chunk(
        self, rgb: np.ndarray, tcp: np.ndarray, gripper_q: float, *, prompt: str = DEFAULT_PROMPT
    ) -> np.ndarray:
        """提交 HWC uint8 RGB、实测 TCP、夹爪开度和任务指令。

        输入 TCP 是 UR 基座系的米和旋转向量弧度。返回 [10, 7] 的绝对 TCP 与夹爪目标。
        """
        return _validated_chunk(self._request(rgb, tcp, gripper_q, prompt)["actions"])

    def predict_pair(
        self, rgb: np.ndarray, tcp: np.ndarray, gripper_q: float, *, prompt: str = DEFAULT_PROMPT
    ) -> ChunkPair:
        """一次请求取回同一块的两个版本, 仅用于启用 LieSpline 的服务。"""
        response = self._request(rgb, tcp, gripper_q, prompt)
        if "raw_actions" not in response:
            raise ValueError("Paired output requires --policy.postprocess liespline-dp-se3-smoothing on the server")
        raw = _validated_chunk(response["raw_actions"])
        actions = _validated_chunk(response["actions"])
        if not np.array_equal(raw[:, 6], actions[:, 6]) or not np.array_equal(raw[-1], actions[-1]):
            raise ValueError("LieSpline changed gripper commands or the terminal target")
        return ChunkPair(raw, actions, float(response["policy_timing"]["liespline_ms"]))

    def _request(self, rgb, tcp, gripper_q, prompt):
        rgb = np.asarray(rgb)
        tcp = np.asarray(tcp, dtype=np.float32)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0 or rgb.dtype != np.uint8:
            raise ValueError("Expected a nonempty HWC uint8 RGB image")
        if tcp.shape != (6,) or not np.isfinite(tcp).all() or not np.isfinite(gripper_q):
            raise ValueError("Expected a finite 6D TCP pose and gripper opening")
        if not prompt.strip():
            raise ValueError("The task prompt must not be empty")
        # 服务端将观测归一化, 并把动作换回同一个 UR 基座系。
        observation = {
            "observation/image": rgb,
            "observation/state": np.concatenate([tcp, np.asarray([gripper_q], dtype=np.float32)]),
            "prompt": prompt,
        }
        return self._policy.infer(observation)
