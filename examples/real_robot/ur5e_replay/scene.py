"""Motion-only scene ported from LieSpline-DP e27997c (see LICENSE.LieSpline-DP).

The recorded camera and measured state are the only policy inputs.
"""

# robosuite exposes the native MuJoCo state and joint indices via private attributes.
# ruff: noqa: SLF001

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def make_scene():
    """创建仅含 UR5e、夹爪和桌面的场景。录像视角不是策略输入。"""
    from robosuite.controllers import load_composite_controller_config
    from robosuite.environments.manipulation.lift import Lift
    from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
    from robosuite.models.arenas import TableArena
    from robosuite.models.tasks import ManipulationTask

    class MotionReplay(Lift):
        """借用 robosuite 的机器人接口, 绕过 Lift 的立方体与任务逻辑。"""

        def reward(self, action=None):
            """本场景只检查动作, 不定义抓放奖励。"""
            return 0.0

        def _check_success(self):
            """没有任务物体, 因此不计算任务成功。"""
            return False

        def _load_model(self):
            """装配机器人和桌面, 删除内置相机后仅留录像用虚拟视角。"""
            # 直接调用 ManipulationEnv, 避免 Lift._load_model() 创建立方体。
            ManipulationEnv._load_model(self)
            robot = self.robots[0].robot_model
            robot.set_base_xpos(robot.base_xpos_offset["table"](self.table_full_size[0]))
            arena = TableArena(
                table_full_size=self.table_full_size, table_friction=self.table_friction, table_offset=self.table_offset
            )
            arena.set_origin([0, 0, 0])
            self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot], mujoco_objects=[])
            # Keep only a virtual recording viewpoint. It is never a policy sensor.
            for parent in self.model.worldbody.iter():
                for child in list(parent):
                    if child.tag == "camera":
                        parent.remove(child)
            ET.SubElement(
                self.model.worldbody,
                "camera",
                name="replay_view",
                pos="0.8 -1.5 1.7",
                xyaxes="0.882 0.471 0 -0.16 0.30 0.94",
                fovy="45",
            )

        def _setup_references(self):
            """只建立机器人引用, 跳过 Lift 对立方体 body 的引用。"""
            ManipulationEnv._setup_references(self)

        def _setup_observables(self):
            """保留机器人状态观测, 不添加立方体或仿真图像观测。"""
            return ManipulationEnv._setup_observables(self)

        def _reset_internal(self):
            """只重置机器人, 跳过 Lift 的立方体随机摆放。"""
            ManipulationEnv._reset_internal(self)

    return MotionReplay(
        robots="UR5e",
        gripper_types="Robotiq85Gripper",
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        render_camera="replay_view",
        control_freq=15,
        horizon=1000,
        ignore_done=True,
        table_full_size=(0.8, 0.8, 0.05),
        initialization_noise=None,
    )


def base_transform(scene):
    """返回 UR 基座到 MuJoCo 世界的平移和旋转。

    该变换来自仿真机器人根 body。不包含真实夹具的额外工具偏移。
    """
    model = scene.sim.model._model
    data = scene.sim.data._data
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, scene.robots[0].robot_model.root_body)
    return data.xpos[body_id].copy(), data.xmat[body_id].reshape(3, 3).copy()


def pose_from_sim(scene):
    """把仿真 grip site 位姿从世界坐标变回记录使用的 UR 基座坐标。"""
    data = scene.sim.data._data
    site_id = scene.robots[0].eef_site_id["right"]
    p_world = data.site_xpos[site_id].copy()
    r_world = Rotation.from_matrix(data.site_xmat[site_id].reshape(3, 3))
    base_p, base_r = base_transform(scene)
    return base_r.T @ (p_world - base_p), Rotation.from_matrix(base_r.T) * r_world


def align_first_pose(scene, position, quaternion_xyzw):
    """用逆运动学对齐记录首帧的 TCP 位置和姿态。

    假定仿真 grip site 对应真实 TCP。误差超过 2 cm 或 5° 就拒绝回放。
    """
    model = scene.sim.model._model
    data = scene.sim.data._data
    robot = scene.robots[0]
    q_indices = np.asarray(robot._ref_joint_pos_indexes)
    site_id = robot.eef_site_id["right"]
    base_p, base_r = base_transform(scene)
    target_p = base_p + base_r @ np.asarray(position, dtype=float)
    target_r = Rotation.from_matrix(base_r) * Rotation.from_quat(quaternion_xyzw)
    q0 = data.qpos[q_indices].copy()
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in robot.robot_model.joints]
    lower = model.jnt_range[joint_ids, 0].copy()
    upper = model.jnt_range[joint_ids, 1].copy()
    # UR joint XML bounds can be ±2π; stay inside limits with a small margin.
    lower = np.where(model.jnt_limited[joint_ids], lower + 1e-4, -2 * np.pi)
    upper = np.where(model.jnt_limited[joint_ids], upper - 1e-4, 2 * np.pi)

    def residual(q):
        """IK 残差 平移单位为米, 旋转角乘 0.2 m/rad 后共同优化。"""
        data.qpos[q_indices] = q
        mujoco.mj_forward(model, data)
        p = data.site_xpos[site_id]
        r = Rotation.from_matrix(data.site_xmat[site_id].reshape(3, 3))
        return np.r_[p - target_p, (target_r * r.inv()).as_rotvec() * 0.2]

    try:
        result = least_squares(
            residual, np.clip(q0, lower, upper), bounds=(lower, upper), max_nfev=180, xtol=1e-8, ftol=1e-8, gtol=1e-8
        )
        error = residual(result.x)
        pos_error = float(np.linalg.norm(error[:3]))
        rot_error = float(np.linalg.norm(error[3:]) / 0.2)
        if pos_error > 0.02 or rot_error > np.deg2rad(5):
            raise RuntimeError(f"Initial TCP alignment failed: {pos_error:.4f} m, {np.rad2deg(rot_error):.2f} deg")
        # Direct qpos writes bypass robosuite's cache. Otherwise the first OSC
        # goal uses the pre-IK pose and drives the arm down even for a hold.
        robot.composite_controller.get_controller("right").update(force=True)
        robot.composite_controller.reset()
        return {
            "position_error_m": pos_error,
            "rotation_error_deg": float(np.rad2deg(rot_error)),
            "joint_position_rad": result.x.tolist(),
        }
    except Exception:
        data.qpos[q_indices] = q0
        mujoco.mj_forward(model, data)
        raise


def target_to_osc(pose, target):
    """把 UR 基座下的绝对 TCP/夹爪目标转为 robosuite OSC 增量命令。

    位置用 0.05 m、旋转用 0.5 rad 归一化到控制器 [-1,1] 范围。
    夹爪以 2.5 q 为开关阈值。仅对仿真生效。
    """
    target = np.asarray(target, dtype=float)
    p, r = pose
    delta_p = target[:3] - p
    delta_r = (Rotation.from_rotvec(target[3:6]) * r.inv()).as_rotvec()
    return np.r_[np.clip(delta_p / 0.05, -1, 1), np.clip(delta_r / 0.5, -1, 1), -1.0 if target[6] > 2.5 else 1.0]


def render(scene, width=640, height=480):
    """从虚拟观察视角渲染视频帧, 检测并重建异常 EGL 画面。"""
    if not hasattr(scene, "_recording_renderer"):
        scene._recording_renderer = mujoco.Renderer(scene.sim.model._model, height=height, width=width)
    scene._recording_renderer.update_scene(scene.sim.data._data, camera="replay_view")
    image = scene._recording_renderer.render().copy()
    # 曾观察到整幅画面变为彩色噪声。纵向像素梯度用于识别该渲染故障。
    spatial_change = float(np.abs(np.diff(image.astype(np.int16), axis=0)).mean())
    if spatial_change > 30.0:
        scene._renderer_resets = getattr(scene, "_renderer_resets", 0) + 1
        scene._recording_renderer.close()
        scene._recording_renderer = mujoco.Renderer(scene.sim.model._model, height=height, width=width)
        scene._recording_renderer.update_scene(scene.sim.data._data, camera="replay_view")
        image = scene._recording_renderer.render().copy()
        spatial_change = float(np.abs(np.diff(image.astype(np.int16), axis=0)).mean())
        if spatial_change > 30.0:
            raise RuntimeError(
                f"Recording renderer returned corrupted image after retry (gradient={spatial_change:.1f})"
            )
    return image


def close_renderer(scene):
    """在关闭 MuJoCo 场景前释放本脚本创建的录像渲染器。"""
    renderer = getattr(scene, "_recording_renderer", None)
    if renderer is not None:
        renderer.close()
        del scene._recording_renderer


def gripper_q(scene):
    """Approximate the measured opening scale from the simulated finger joint."""
    index = scene.robots[0]._ref_gripper_joint_pos_indexes["right"][0]
    return float(5 * (1 - np.clip(scene.sim.data.qpos[index] / 0.8, 0, 1)))


def table_contact(scene):
    model = scene.sim.model._model
    data = scene.sim.data._data
    for contact in data.contact[: data.ncon]:
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in (contact.geom1, contact.geom2)]
        if any("table" in n or "floor" in n for n in names) and any("robot0" in n or "gripper0" in n for n in names):
            return True
    return False
