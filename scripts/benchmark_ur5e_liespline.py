"""固定合成转弯、夹爪事件及交替扰动, 评估独立动作块的失真、动态和耗时。"""

import time

import numpy as np
from scipy.spatial.transform import Rotation

from openpi.policies import ur5e_liespline


def sample(rng):
    """返回实测锚点、无噪参考和带扰动的预测。"""
    tcp = np.array([0.4, -0.2, 0.3, 0.8, -0.6, 2.9])
    t = np.arange(1, 11) / 10
    xyz = tcp[:3] + np.column_stack((0.06 * t, 0.02 * np.sin(np.pi * t), -0.01 * t))
    rot = Rotation.from_rotvec(np.column_stack((0.12 * t, 0.06 * np.sin(np.pi * t), -0.08 * t)))
    rot = rot * Rotation.from_rotvec(tcp[3:])
    clean = np.column_stack((xyz, rot.as_rotvec(), np.where(t < 0.6, 5.0, 0.0)))
    raw = clean.copy()
    signs = (-1.0) ** np.arange(10)
    raw[:, :3] += rng.normal(0, 0.0005, (10, 3))
    raw[:, 1] += 0.002 * signs
    noise = rng.normal(0, 0.002, (10, 3))
    noise[:, 0] += 0.01 * signs
    raw[:, 3:6] = (Rotation.from_rotvec(noise) * rot).as_rotvec()
    return tcp, clean, raw


def metrics(reference, actions):
    """仅取块内差分, 角速度在基座系计算。"""
    xyz = actions[:, :3]
    rot = Rotation.from_rotvec(actions[:, 3:6])
    error = rot * Rotation.from_rotvec(reference[:, 3:6]).inv()
    omega = (rot[1:] * rot[:-1].inv()).as_rotvec() * 15
    return {
        "position_mm": np.linalg.norm(xyz - reference[:, :3], axis=1) * 1000,
        "angle_rad": error.magnitude(),
        "jerk_m_s3": np.linalg.norm(np.diff(xyz, n=3, axis=0), axis=1) * 15**3,
        "angular_acc_rad_s2": np.linalg.norm(np.diff(omega, axis=0), axis=1) * 15,
        "path_mm": np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum() * 1000,
        "peak_y_mm": (xyz[:, 1].max() + 0.2) * 1000,
    }


def main():
    rng = np.random.default_rng(42)
    tcp, _, raw = sample(rng)
    for _ in range(5):
        ur5e_liespline.smooth_chunk(tcp, raw)
    times = []
    records = {"raw": [], "smooth": [], "fit": []}
    for index in range(100):
        tcp, clean, raw = sample(rng)
        start = time.perf_counter()
        try:
            smooth = ur5e_liespline.smooth_chunk(tcp, raw)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            print("failed", index, exc)
            continue
        times.append((time.perf_counter() - start) * 1000)
        np.testing.assert_array_equal(raw[:, 6], smooth[:, 6])
        np.testing.assert_array_equal(raw[-1], smooth[-1])
        records["raw"].append(metrics(clean, raw))
        records["smooth"].append(metrics(clean, smooth))
        records["fit"].append(metrics(raw, smooth))
    print("failures / 100", 100 - len(times))
    if not times:
        raise RuntimeError("No successful fits")
    print("latency_ms p50 p95", np.percentile(times, [50, 95]))
    for name, rows in records.items():
        for key in rows[0]:
            if name == "fit" and key not in ("position_mm", "angle_rad"):
                continue
            values = np.asarray([row[key] for row in rows])
            if values.ndim == 1:
                print(name, key, "mean", values.mean())
            else:
                print(name, key, "RMS p95", np.sqrt(np.mean(values**2)), np.percentile(values, 95))


if __name__ == "__main__":
    main()
