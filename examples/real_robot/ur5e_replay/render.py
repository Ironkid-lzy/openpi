"""Replay saved UR5e predictions in MuJoCo. No model, network or robot connection."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from scipy.spatial.transform import Rotation

from examples.real_robot.ur5e_replay import recording

# LieSpline-DP e27997c, ur5e_recorded_replay.py (see LICENSE.LieSpline-DP).
# These are diagnostic thresholds for this dataset, not hardware limits.
LOW = np.array([0.345, -0.28, 0.3])
HIGH = np.array([0.745, 0.22, 0.6])
LIMITS = {
    "position_step_m": 0.4 / recording.HZ,
    "rotation_step_rad": 2 / recording.HZ,
    "pre_step_tracking_m": 0.05,
    "pre_step_tracking_rad": float(np.deg2rad(15)),
}


def load_run(run):
    manifest = json.loads((run / "manifest.json").read_text())
    if (manifest["status"], manifest["format"], manifest["hz"]) != ("completed", recording.FORMAT, recording.HZ):
        raise ValueError("Incomplete predictions or incompatible units or frequency")
    episode = Path(manifest["episode"])
    data, digest = recording.load_recording(episode)
    if manifest["steps_sha256"] != digest:
        raise ValueError("Recording changed since inference")
    count, stride = manifest["frames"], manifest["execute_steps"]
    if not 1 <= count <= len(data["timestamp"]) or not 1 <= stride <= recording.HORIZON:
        raise ValueError("Invalid frame count or execution stride")
    chunks = [json.loads(line) for line in (run / "chunks.jsonl").read_text().splitlines()]
    if [chunk["observation_frame"] for chunk in chunks] != list(range(0, count, stride)):
        raise ValueError("Missing, extra or misaligned prediction chunks")
    for chunk in chunks:
        chunk["actions"] = recording.checked_chunk(chunk["actions"])
        if "raw_actions" in chunk:
            chunk["raw_actions"] = recording.checked_chunk(chunk["raw_actions"])
    return manifest, episode, data, chunks


def check_action(target, previous, before):
    flags = []
    applied = target.copy()
    applied[:3] = np.clip(target[:3], LOW, HIGH)
    applied[6] = np.clip(target[6], 0, 5)
    if not np.array_equal(applied[:3], target[:3]):
        flags.append("workspace_out_of_bounds")
    if applied[6] != target[6]:
        flags.append("gripper_out_of_bounds")
    rotation = Rotation.from_rotvec(target[3:6])
    metrics = {
        "position_step_m": float(np.linalg.norm(target[:3] - previous[:3])),
        "rotation_step_rad": float((rotation * Rotation.from_rotvec(previous[3:6]).inv()).magnitude()),
        "pre_step_tracking_m": float(np.linalg.norm(target[:3] - before[0])),
        "pre_step_tracking_rad": float((rotation * before[1].inv()).magnitude()),
    }
    for key, flag in {
        "position_step_m": "position_jump",
        "rotation_step_rad": "rotation_jump",
        "pre_step_tracking_m": "large_tracking_error",
        "pre_step_tracking_rad": "large_rotation_tracking_error",
    }.items():
        if metrics[key] > LIMITS[key]:
            flags.append(flag)
    return applied, flags, metrics


def video_frame(rgb, simulated, row, name):
    canvas = Image.new("RGB", (1152, 640), "#101720")
    canvas.paste(Image.fromarray(rgb).resize((480, 480), Image.Resampling.BILINEAR), (12, 52))
    canvas.paste(Image.fromarray(simulated), (500, 52))
    draw = ImageDraw.Draw(canvas)
    white, teal, amber = "#edf3fc", "#65e3d0", "#ffb66e"
    label = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=16)
    i = row["frame"]
    draw.text((16, 16), f"Recorded RGB    /    {name}", fill=white, font=label)
    draw.text((504, 16), "MuJoCo    /    UR5e", fill=teal, font=label)
    draw.text(
        (1134, 16),
        f"{i / recording.HZ:05.2f} s     Frame {i:03d}     Plan from {row['observation_frame']:03d}",
        anchor="ra",
        fill=white,
        font=label,
    )
    for x, key, title in [
        (16, "recorded_tcp", "Recorded"),
        (396, "target", "Predicted"),
        (776, "sim_tcp", "Simulated"),
    ]:
        pos = np.rint(np.array(row[key][:3]) * 1000).astype(int)
        draw.text((x, 546), f"{title} XYZ   {pos[0]}   {pos[1]}   {pos[2]} mm", fill=white, font=label)
    draw.text((16, 582), f"Gripper target   {row['target'][6]:.3f}   /   5", fill=teal, font=small)
    for j, line in enumerate((row["warnings"][:3], row["warnings"][3:])):
        draw.text((330, 580 + j * 24), "    ".join(line), fill=amber, font=small)
    draw.rectangle((0, 634, 1151, 639), fill="#2f4054")
    draw.rectangle((0, 634, round(1151 * (i + 1) / row["total_frames"]), 639), fill=teal)
    return np.asarray(canvas)


def write_review(output, info):
    """Embed just the diagnostic traces so the viewer also works on file://."""
    samples = []
    with (output / "steps.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            samples.append(
                [row["position_step_m"] * 1000, np.rad2deg(row["rotation_step_rad"]), row["target"][6], row["warnings"]]
            )
    data = {
        "name": Path(info["episode"]).name,
        "hz": info["hz"],
        "stride": info["execute_steps"],
        "limits": [LIMITS["position_step_m"] * 1000, np.rad2deg(LIMITS["rotation_step_rad"])],
        "samples": samples,
    }
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("review.html").read_text()
    (output / "review.html").write_text(template.replace("__REPLAY_DATA__", payload))


def motion(sim, info, data, chunks, summary):
    """Advance physics exactly once per recorded frame for both viewers."""
    from examples.real_robot.ur5e_replay import scene

    sim.reset()
    previous = np.r_[data["tcp_actual"][0], data["gripper_actual_q"][0]]
    summary["alignment"] = scene.align_first_pose(sim, previous[:3], Rotation.from_rotvec(previous[3:6]).as_quat())
    if abs(scene.gripper_q(sim) - previous[6]) > 0.5:
        raise ValueError("Initial simulated gripper differs from recording by more than 0.5 q")
    last_flip = -8
    for i in range(info["frames"]):
        block, offset = divmod(i, info["execute_steps"])
        chunk = chunks[block]
        target = chunk["actions"][offset]
        before = scene.pose_from_sim(sim)
        applied, flags, metrics = check_action(target, previous, before)
        if (target[6] > 2.5) != (previous[6] > 2.5):
            if i - last_flip < 8:
                flags.append("gripper_chatter")
            last_flip = i
        command = scene.target_to_osc(before, applied)
        if np.max(np.abs(command[:6])) >= 0.999:
            flags.append("controller_saturation")
        sim.step(command)
        if scene.table_contact(sim):
            flags.append("robot_table_contact")
        pos, rotation = scene.pose_from_sim(sim)
        row = {
            "frame": i,
            "total_frames": info["frames"],
            "observation_frame": chunk["observation_frame"],
            "timestamp": float(data["timestamp"][i]),
            "recorded_tcp": data["tcp_actual"][i].tolist(),
            "recorded_gripper_q": float(data["gripper_actual_q"][i]),
            "target": target.tolist(),
            "applied_target": applied.tolist(),
            "osc_command": command.tolist(),
            "sim_tcp": np.r_[pos, rotation.as_rotvec()].tolist(),
            "sim_gripper_q_estimate": scene.gripper_q(sim),
            "warnings": flags,
            **metrics,
        }
        if "raw_actions" in chunk:
            row["before_postprocess"] = chunk["raw_actions"][offset].tolist()
        previous = target
        yield row


def replay(run: Path, output: Path):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    from examples.real_robot.ur5e_replay import scene

    info, episode, data, chunks = load_run(run)
    output.mkdir(parents=True, exist_ok=False)
    warning_frames = defaultdict(list)
    summary = {
        "status": "incomplete",
        "frames": 0,
        "input": info,
        "warnings": warning_frames,
        "workspace_m": [LOW.tolist(), HIGH.tolist()],
        "limits": LIMITS,
    }
    recording.dump(output / "summary.json", summary)
    sim = scene.make_scene()
    try:
        with (
            (output / "steps.jsonl").open("x") as log,
            imageio.get_writer(str(output / "replay.mp4"), fps=recording.HZ, codec="libx264", quality=8) as writer,
        ):
            for row in motion(sim, info, data, chunks, summary):
                i = row["frame"]
                print(json.dumps(row, allow_nan=False), file=log)
                rgb = recording.image_at(episode, data, i)
                writer.append_data(video_frame(rgb, scene.render(sim), row, episode.name))
                for flag in row["warnings"]:
                    warning_frames[flag].append(i)
                summary["frames"] += 1
        write_review(output, info)
        summary["renderer_resets"] = getattr(sim, "_renderer_resets", 0)
        summary["status"] = "completed"
    except Exception as exc:
        summary["error"] = str(exc)
        raise
    finally:
        recording.dump(output / "summary.json", summary)
        scene.close_renderer(sim)
        sim.close()
    print(f"Saved {summary['frames']} frames to {output}")
    print("Warnings", {key: len(frames) for key, frames in warning_frames.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with manifest.json and chunks.jsonl")
    parser.add_argument("--output", type=Path, help="New directory (default RUN/sim)")
    args = parser.parse_args()
    replay(args.run, args.output or args.run / "sim")


if __name__ == "__main__":
    main()
