"""UR5e 单相机数据与 π0.5 之间的输入/输出适配层。位姿均以 UR 基座为坐标系。"""

import dataclasses

import numpy as np
from scipy.spatial.transform import Rotation

from openpi import transforms


def _image(value):
    """统一为模型需要的 HWC、uint8 RGB 图像。"""
    # LeRobot 读出的图像通常是 CHW 和 [0,1] 浮点数。推理调用方也可直接传 HWC 图像。
    image = np.asarray(value)
    if image.ndim == 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if np.issubdtype(image.dtype, np.floating):
        # 浮点图像按 [0,1] 解释。先截断再映射到 [0,255]。
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got {image.shape}")
    return image


@dataclasses.dataclass(frozen=True)
class Inputs(transforms.DataTransformFn):
    """训练和推理共用的输入变换。

    原始 state/action: [xyz(米), 旋转向量(弧度), 夹爪开度(0~5)]。
    训练标签: [相对当前位置的 xyz, 相对当前姿态的旋转向量, 绝对夹爪开度]。
    未来每一步都相对同一个当前实测 TCP 位姿。不会相对前一个目标。
    """

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (7,):
            raise ValueError(f"Expected 7D state, got {state.shape}")
        image = _image(data["observation/image"])
        # π0.5 使用三个固定名称的视角。数据只有基座相机。两个腕部视角填零并设为无效。
        result = {
            "state": state,
            "image": {
                "base_0_rgb": image,
                "left_wrist_0_rgb": np.zeros_like(image),
                "right_wrist_0_rgb": np.zeros_like(image),
            },
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.False_, "right_wrist_0_rgb": np.False_},
        }
        if "actions" in data:
            # 只有训练数据包含目标动作。推理观测不需要 actions。
            targets = np.asarray(data["actions"], dtype=np.float32)
            if targets.shape[-1] != 7:
                raise ValueError(f"Expected 7D targets, got {targets.shape}")
            relative = targets.copy()
            relative[..., :3] -= state[:3]
            # R_rel = R_target * R_current^(-1)。不能直接相减旋转向量。
            relative[..., 3:6] = (
                Rotation.from_rotvec(targets[..., 3:6]) * Rotation.from_rotvec(state[3:6]).inv()
            ).as_rotvec()
            # 第 7 维夹爪开度保持绝对值。
            result["actions"] = relative
        if "prompt" in data:
            # 任务文本交给后续模型变换做 tokenization。
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class Outputs(transforms.DataTransformFn):
    """推理输出变换。将相对动作还原为 UR 基座系下的绝对 TCP 目标。"""

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["state"])
        # 模型动作维度可能被补齐。UR5e 只使用前 7 维。
        relative = np.asarray(data["actions"])[..., :7]
        targets = relative.copy()
        targets[..., :3] += state[:3]
        # R_target = R_rel * R_current。与 Inputs 中的旋转变换互为逆运算。
        targets[..., 3:6] = (Rotation.from_rotvec(relative[..., 3:6]) * Rotation.from_rotvec(state[3:6])).as_rotvec()
        return {"actions": targets}
