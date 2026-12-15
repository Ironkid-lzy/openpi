"""独立窗口的几何、边界和失败行为。"""

# ruff: noqa: SLF001
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openpi.policies import ur5e_liespline as spline
from scripts.benchmark_ur5e_liespline import sample


def test_upstream_reference():
    tcp, _, raw = sample(np.random.default_rng(42))
    before = raw.copy()
    out = spline.smooth_chunk(tcp, raw)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(out[:, 6], raw[:, 6])
    np.testing.assert_array_equal(out[-1], raw[-1])
    # LieSpline-DP e27997c, start_pose=tcp, degree=3, control_point_stride=2
    expected = [
        [
            [-0.860664600, -0.173202899, 0.478808106, 0.400711676],
            [-0.031858468, -0.920204763, -0.390138734, -0.199480479],
            [0.508174659, -0.351032691, 0.786469685, 0.299895974],
        ],
        [
            [-0.823743222, -0.234887306, 0.516018466, 0.429820376],
            [-0.031243012, -0.889955905, -0.454975123, -0.175661287],
            [0.566101561, -0.390904645, 0.725756558, 0.294975565],
        ],
    ]
    np.testing.assert_allclose(spline._poses(out)[[0, 4], :3], expected, atol=2e-7)


@pytest.mark.parametrize("angle", [0, 1e-10, np.pi - 1e-8, np.pi + 1e-8])
def test_rotation_roundtrip_and_hold(angle):
    tcp = np.array([0.3, 0.1, -0.2, angle, 0, 0])
    pose = spline._poses(tcp[None])
    np.testing.assert_allclose(spline._exp(spline._log(pose)), pose, atol=1e-12)
    raw = np.tile(np.r_[tcp, 1.0], (10, 1)).astype(np.float32)
    out = spline.smooth_chunk(raw[0, :6], raw)
    assert out.dtype == raw.dtype
    np.testing.assert_array_equal(out, raw)
    np.testing.assert_allclose(spline._poses(out), spline._poses(raw), atol=3e-7)


def test_cross_pi_and_timing():
    # 单轴定螺距运动跨越 rotvec 分支, 精确可表示的三次曲线应能逐帧还原。
    tcp = np.array([0.1, -0.2, 0.3, 0, 0, np.pi - 0.05])
    t = np.arange(1, 11) / 2

    # 三次均匀样条的累计基函数 (截断幂形式)。
    def cumulative(x):
        return sum(c * np.maximum(x - i, 0) ** 3 for i, c in enumerate([1, -3, 3, -1])) / 6

    distance = 0.04 * cumulative(t) + 0.02 * cumulative(t - 1) + 0.04 * cumulative(t - 2)
    raw = np.tile(np.r_[tcp, 2.0], (10, 1))
    raw[:, 2] += distance
    raw[:, 5] += distance
    raw[:, 3:6] = Rotation.from_rotvec(raw[:, 3:6]).as_rotvec()
    out = spline.smooth_chunk(tcp, raw)
    np.testing.assert_allclose(spline._poses(out), spline._poses(raw), atol=1e-10)


@pytest.mark.parametrize(
    "bad", [np.zeros((9, 7)), np.zeros((10, 32)), np.full((10, 7), np.inf), np.zeros((10, 7), int)]
)
def test_invalid_chunk(bad):
    with pytest.raises(ValueError, match="actions"):
        spline.smooth_chunk(np.zeros(6), bad)


def test_invalid_anchor_and_failed_fit(monkeypatch):
    tcp, _, raw = sample(np.random.default_rng(1))
    with pytest.raises(ValueError, match="TCP"):
        spline.smooth_chunk(tcp * np.nan, raw)
    monkeypatch.setattr(spline, "least_squares", lambda *a, **kw: SimpleNamespace(success=False, message="limit"))
    with pytest.raises(RuntimeError, match="limit"):
        spline.smooth_chunk(tcp, raw)
