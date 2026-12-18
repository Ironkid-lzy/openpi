"""Regression tests for offline prediction, chunk alignment and simulation diagnostics."""

import json

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

from examples.real_robot.ur5e_replay import predict
from examples.real_robot.ur5e_replay import recording
from examples.real_robot.ur5e_replay import render


@pytest.fixture
def episode(tmp_path):
    path = tmp_path / "episode_000"
    path.mkdir()
    meta = {
        "camera_mode": "single",
        "rgb_keys": ["main_rgb"],
        "robot_state_frame": "UR base frame",
        "tcp_target_quat_order": "xyzw",
        "frequency_hz": 15,
        "success": True,
    }
    (path / "meta.json").write_text(json.dumps(meta))
    names = []
    for i in range(13):
        names.append(f"{i}.png")
        Image.new("RGB", (224, 224), (i, 1, 2)).save(path / names[-1])
    ts = np.arange(len(names)) / 15
    tcp = np.tile([0.495, -0.128, 0.504, -2.22, 2.22, 0.0], (len(ts), 1))
    tcp[:, 1] += ts * 0.015
    np.savez(
        path / "steps.npz",
        timestamp=ts,
        active=ts >= 0,
        source_observation_timestamp=ts,
        source_command_started=ts + 0.01,
        tcp_actual=tcp,
        tcp_target_position=tcp[:, :3],
        tcp_target_quat=Rotation.from_rotvec(tcp[:, 3:]).as_quat(),
        gripper_actual_q=ts * 0 + 5,
        gripper_target_q=ts * 0,
        main_rgb_path=names,
    )
    return path


class StubPolicy:
    def reset(self):
        self.seen = []

    def infer(self, obs, **kwargs):
        assert set(obs) == {"observation/image", "observation/state", "prompt"}
        i = int(obs["observation/image"][0, 0, 0])
        state = obs["observation/state"]
        assert state[1] == pytest.approx(-0.128 + i * 0.001)
        assert state[-1] == 5
        self.seen.append(i)
        plan = np.tile(state, (10, 1))
        return {"actions": plan, "raw_actions": plan + 0.001}


def test_recorded_inputs_and_partial_chunk(episode, tmp_path):
    out = tmp_path / "run"
    policy = StubPolicy()
    predict.predict(policy, {}, episode, out, execute_steps=6)
    assert policy.seen == [0, 6, 12]
    info, _, _, chunks = render.load_run(out)
    assert info["frames"] == 13
    assert chunks[-1]["raw_actions"].shape == (10, 7)
    assert chunks[1]["actions"][0, 1] == pytest.approx(-0.122)
    with pytest.raises(FileExistsError):
        predict.predict(policy, {}, episode, out)


@pytest.mark.parametrize("bad", [np.zeros((8, 7)), np.zeros((10, 32)), np.full((10, 7), np.nan)])
def test_invalid_chunk(bad):
    with pytest.raises(ValueError, match="finite"):
        recording.checked_chunk(bad)


@pytest.mark.parametrize("corruption", ["status", "steps_sha256", "hz", "chunks"])
def test_invalid_replay_input(episode, tmp_path, corruption):
    out = tmp_path / "run"
    predict.predict(StubPolicy(), {}, episode, out)
    if corruption == "chunks":
        path = out / "chunks.jsonl"
        path.write_text(path.read_text().splitlines()[0])
    else:
        path = out / "manifest.json"
        info = json.loads(path.read_text())
        info[corruption] = "invalid"
        recording.dump(path, info)
    with pytest.raises(ValueError, match="Incomplete|Recording changed|misaligned"):
        render.load_run(out)


def test_motion_checks_keep_original_and_use_so3():
    previous = np.array([0.5, 0, 0.4, 0, 0, np.pi - 0.01, 5])
    target = np.array([0.8, 0, 0.4, 0, 0, -np.pi + 0.01, 5.2])
    applied, flags, metrics = render.check_action(target, previous, (previous[:3], Rotation.from_rotvec(previous[3:6])))
    assert set(flags) == {"position_jump", "workspace_out_of_bounds", "gripper_out_of_bounds", "large_tracking_error"}
    assert metrics["rotation_step_rad"] == pytest.approx(0.02)
    assert applied[0] == 0.745
    assert applied[-1] == 5
    assert target[0] == 0.8
    assert target[-1] == 5.2


def test_mujoco_first_goal_and_video(episode, tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "1")
    pytest.importorskip("robosuite")
    out = tmp_path / "run"
    predict.predict(StubPolicy(), {}, episode, out)
    dest = out / "sim"
    render.replay(out, dest)
    rows = list(map(json.loads, (dest / "steps.jsonl").read_text().splitlines()))
    assert len(rows) == 13
    assert [r["observation_frame"] for r in rows] == [0] * 10 + [10] * 3
    assert all("before_postprocess" in row for row in rows)
    assert max(np.linalg.norm(np.array(r["sim_tcp"][:3]) - r["target"][:3]) for r in rows[:5]) < 1e-3
    assert "__REPLAY_DATA__" not in (dest / "review.html").read_text()
    assert (dest / "replay.mp4").stat().st_size > 0
    assert json.loads((dest / "summary.json").read_text())["status"] == "completed"


def test_websocket_smoothing_outputs(episode, tmp_path):
    import argparse
    import threading

    server = pytest.importorskip("websockets.sync.server")
    from openpi_client import msgpack_numpy

    def handler(ws):
        ws.send(msgpack_numpy.packb({"action_frame": "UR base", "action_horizon": 10}))
        policy = StubPolicy()
        policy.reset()
        for payload in ws:
            ws.send(msgpack_numpy.packb(policy.infer(msgpack_numpy.unpackb(payload))))

    with server.serve(handler, "127.0.0.1", 0) as service:
        thread = threading.Thread(target=service.serve_forever, daemon=True)
        thread.start()
        args = argparse.Namespace(checkpoint=None, host="127.0.0.1", port=service.socket.getsockname()[1])
        policy, source = predict.load_policy(args)
        out = tmp_path / "from_server"
        predict.predict(policy, source, episode, out, max_frames=2)
        service.shutdown()
        thread.join(timeout=3)
    _, _, _, chunks = render.load_run(out)
    assert len(chunks) == 1
    np.testing.assert_allclose(chunks[0]["raw_actions"] - chunks[0]["actions"], 0.001, atol=1e-6)


def test_checkpoint_selection(tmp_path):
    from examples.real_robot.ur5e_replay import batch

    teacher = tmp_path / predict.TEACHER / "experiment" / "17239"
    (teacher / "params").mkdir(parents=True)
    (teacher / "assets").mkdir()
    assert batch.checkpoints(tmp_path, "teacher") == [teacher]
    for method, step in [("cm", "900"), ("cm", "4000"), ("spline-cm", "3400")]:
        directory = tmp_path / method / step
        directory.mkdir(parents=True)
        recording.dump(directory / "manifest.json", {"method": method})
    for kind in ("cm", "smooth"):
        assert [p.name for p in batch.checkpoints(tmp_path, kind)] == ["4000", "900"]
    assert batch.checkpoints(tmp_path, "spline-cm") == [tmp_path / "spline-cm/3400"]


def test_desktop_review(episode, tmp_path, monkeypatch):
    import os

    if not os.environ.get("DISPLAY"):
        pytest.skip("Requires X11 or xvfb-run")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "1")
    pytest.importorskip("robosuite")
    tk = pytest.importorskip("tkinter")
    from examples.real_robot.ur5e_replay import viewer

    out = tmp_path / "predictions" / episode.name
    predict.predict(StubPolicy(), {}, episode, out)
    root = tk.Tk()
    args = viewer.parse_args(["--dataset", str(tmp_path), "--output", str(tmp_path), "--run", str(out.parent)])
    app = viewer.Viewer(root, args)
    try:
        assert not app.playing
        assert app.listbox.curselection() == (0,)
        view = app.viewport
        view.advance()
        current = view.sim.sim.data.qpos.copy()
        app.seek(0)
        app.move(viewer.mujoco.mjtMouse.mjMOUSE_ROTATE_V, 0.1, 0.1)
        np.testing.assert_array_equal(current, view.sim.sim.data.qpos)
        while view.steps is not None:
            view.advance()
        app.toggle()
        assert app.playing
        app.seek(12)
        assert not app.playing
        assert app.index == 12
        assert (view.output / "steps.jsonl").read_text().count("\n") == 13
        assert not (out / "inspection").exists()
    finally:
        app.close()
