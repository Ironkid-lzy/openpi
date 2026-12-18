"""Interactive MuJoCo playback with separate integration and inspection state."""

import json
import time

import mujoco
from scipy.spatial.transform import Rotation

from examples.real_robot.ur5e_replay import recording
from examples.real_robot.ur5e_replay import render
from examples.real_robot.ur5e_replay import scene


class Viewport:
    def __init__(self):
        self.sim = scene.make_scene()
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0  # Hide collision proxies only in the inspection view.
        self.reset_camera()
        self.rows = []
        self.positions = []
        self.steps = None

    def reset_camera(self):
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = [-0.15, 0, 1.12]
        self.camera.azimuth = 124
        self.camera.elevation = -22
        self.camera.distance = 1.85

    def move(self, action, dx, dy):
        mujoco.mjv_moveCamera(self.model, action, dx, dy, self.renderer.scene, self.camera)

    def _reset_view(self):
        if self.renderer:
            self.renderer.close()
        self.model = self.sim.sim.model._model  # noqa: SLF001
        self.view = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = 896
        self.model.vis.global_.offheight = 672
        self.renderer = mujoco.Renderer(self.model, height=672, width=896)

    def preview(self, episode):
        self.episode = episode
        self.data, _ = recording.load_recording(episode)
        tcp = self.data["tcp_actual"][0]
        self.sim.reset()
        scene.align_first_pose(self.sim, tcp[:3], Rotation.from_rotvec(tcp[3:]).as_quat())
        self.positions = [self.sim.sim.data.qpos.copy()]
        self._reset_view()

    def load(self, run, output):
        self.info, self.episode, self.data, chunks = render.load_run(run)
        self.rows = []
        self.positions = []
        self.output = output
        self.summary = {"input": self.info, "warnings": {}, "status": "incomplete"}
        self.steps = render.motion(self.sim, self.info, self.data, chunks, self.summary)
        self.advance()
        self._reset_view()

    def advance(self, budget=0.0):
        """Integrate in short slices so mouse and playback events keep working."""
        end = time.monotonic() + budget
        while self.steps is not None:
            row = next(self.steps)
            self.rows.append(row)
            self.positions.append(self.sim.sim.data.qpos.copy())
            for flag in row["warnings"]:
                self.summary["warnings"].setdefault(flag, []).append(row["frame"])
            if len(self.rows) == self.info["frames"]:
                self.steps = None
                self.output.mkdir(exist_ok=True, parents=True)
                with (self.output / "steps.jsonl").open("w") as log:
                    for sample in self.rows:
                        print(json.dumps(sample, allow_nan=False), file=log)
                self.summary.update(status="completed", frames=len(self.rows), limits=render.LIMITS)
                recording.dump(self.output / "summary.json", self.summary)
            if time.monotonic() >= end:
                break

    def draw(self, index):
        # Seeking or camera manipulation must never change OSC's state.
        self.view.qpos[:] = self.positions[index]
        mujoco.mj_forward(self.model, self.view)
        self.renderer.update_scene(self.view, camera=self.camera, scene_option=self.options)
        return self.renderer.render()

    def close(self):
        if self.renderer:
            self.renderer.close()
        self.sim.close()
