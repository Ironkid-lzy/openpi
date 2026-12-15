"""LieSpline-DP e27997c 的独立窗口拟合, 固定为 UR5e 的 10 帧、15 Hz 物理动作。

参考 common/bspline_se3_util.py 的 fit_cumulative_lie_lsq_se3_spline。
用 NumPy/SciPy 实现, 部署不需要 LieSpline-DP 仓库。
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# 均匀三次样条, 步距 2。相位 3 是实测边界, 不占用第一个目标。
_PHASE = 3 + np.arange(1, 11) / 2
DESIGN = BSpline.design_matrix(_PHASE, np.arange(12), 3).toarray()
# Q0..2 = anchor, Q5..7 = terminal。只有进入 Q3、Q4、Q5 的增量非零。
CUMULATIVE = np.cumsum(DESIGN[:, ::-1], axis=1)[:, ::-1][:, 3:6]


def _poses(tcp: np.ndarray) -> np.ndarray:
    poses = np.tile(np.eye(4), (len(tcp), 1, 1))
    poses[:, :3, :3] = Rotation.from_rotvec(tcp[:, 3:6]).as_matrix()
    poses[:, :3, 3] = tcp[:, :3]
    return poses


def _inverse(poses: np.ndarray) -> np.ndarray:
    result = poses.copy()
    rotation = poses[..., :3, :3].swapaxes(-1, -2)
    result[..., :3, :3] = rotation
    result[..., :3, 3:] = -rotation @ poses[..., :3, 3:]
    return result


def _left_jacobian(phi: np.ndarray) -> np.ndarray:
    """SE(3) 指数映射的平移项为 J(phi) rho。小角度使用级数避免消减误差。"""
    x, y, z = phi.T
    zero = np.zeros_like(x)
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)
    theta = np.linalg.norm(phi, axis=1)[:, None, None]
    a = 0.5 * np.sinc(theta / (2 * np.pi)) ** 2
    b = 1 / 6 - theta**2 / 120 + theta**4 / 5040
    np.divide(theta - np.sin(theta), theta**3, out=b, where=theta > 1e-3)
    return np.eye(3) + a * skew + b * (skew @ skew)


def _exp(twists: np.ndarray) -> np.ndarray:
    poses = _poses(twists)
    poses[:, :3, 3:] = _left_jacobian(twists[:, 3:]) @ twists[:, :3, None]
    return poses


def _log(poses: np.ndarray) -> np.ndarray:
    phi = Rotation.from_matrix(poses[:, :3, :3]).as_rotvec()
    rho = np.linalg.solve(_left_jacobian(phi), poses[:, :3, 3:])
    return np.column_stack((rho[..., 0], phi))


def _decode(controls: np.ndarray) -> np.ndarray:
    """按顺序右乘三个增量, controls 只存每组重复边界中的一个位姿。"""
    increments = _log(_inverse(controls[:-1]) @ controls[1:])
    twists = CUMULATIVE[..., None] * increments
    factors = _exp(twists.reshape(-1, 6)).reshape(10, 3, 4, 4)
    return controls[0] @ factors[:, 0] @ factors[:, 1] @ factors[:, 2]


def smooth_chunk(tcp: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """从实测 [xyz_m, rotvec_rad] 拟合绝对动作, 保留原 dtype、夹爪及末帧。"""
    tcp = np.asarray(tcp, dtype=np.float64)
    actions = np.asarray(actions)
    if tcp.shape != (6,) or not np.isfinite(tcp).all():
        raise ValueError("Expected finite TCP [6]")
    if actions.shape != (10, 7) or actions.dtype.kind != "f" or not np.isfinite(actions).all():
        raise ValueError("Expected finite floating point actions [10, 7]")

    # 静止时保留原 rotvec 分支, 避免在 pi 附近因浮点舍入翻转符号。
    if np.all(actions[:, :6] == tcp):
        return actions.copy()

    anchor = _poses(tcp[None])[0]
    targets = _poses(actions[:, :6].astype(np.float64))
    inverse_targets = _inverse(targets)
    tangent = _log(_inverse(anchor) @ targets)
    rhs = tangent - DESIGN[:, 5:].sum(axis=1, keepdims=True) * tangent[-1]
    initial = np.linalg.lstsq(DESIGN[:, 3:5], rhs, rcond=None)[0]

    def predict(free):
        internal = anchor @ _exp(free.reshape(2, 6))
        return _decode(np.concatenate((anchor[None], internal, targets[-1:])))

    def residual(free):
        # 与上游相同的等权几何残差, 尺度分别为 1 m 和 1 rad。
        return _log(inverse_targets @ predict(free)).ravel()

    # 只有 12 个变量, 使用稠密有限差分。
    fit = least_squares(residual, initial.ravel(), method="trf", max_nfev=100)
    if not fit.success:
        raise RuntimeError(f"UR5e LieSpline fit failed: {fit.message}")
    poses = predict(fit.x)
    result = actions.copy()
    result[:-1, :3] = poses[:-1, :3, 3]
    result[:-1, 3:6] = Rotation.from_matrix(poses[:-1, :3, :3]).as_rotvec()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite UR5e LieSpline output")
    return result
