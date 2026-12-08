"""Convert verified single-camera UR5e episodes to a local LeRobot dataset.

Run with --audit-only first. The source is never changed, and an existing
destination is never overwritten. Output defaults to this repository's ignored
data/lerobot directory.
"""

import argparse
import json
import pathlib

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

TASK = "Put the yellow cube on the table into the white plate."


def read_episode(path: pathlib.Path) -> dict:
    # Reject recordings whose camera, pose, or timing conventions differ from this converter.
    meta = json.loads((path / "meta.json").read_text())
    if meta.get("camera_mode") != "single" or meta.get("rgb_keys") != ["main_rgb"]:
        raise ValueError(f"{path}: not a verified single-camera episode")
    if meta.get("robot_state_frame") != "UR base frame" or meta.get("tcp_target_quat_order") != "xyzw":
        raise ValueError(f"{path}: unexpected pose convention")
    if meta.get("frequency_hz") != 15 or meta.get("success") is not True:
        raise ValueError(f"{path}: unexpected frequency or success flag")
    with np.load(path / "steps.npz", allow_pickle=False) as source:
        z = {key: source[key] for key in source.files}
    n = len(z["timestamp"])
    shapes = {
        "tcp_actual": (n, 6),
        "tcp_target_position": (n, 3),
        "tcp_target_quat": (n, 4),
        "gripper_actual_q": (n,),
        "gripper_target_q": (n,),
        "main_rgb_path": (n,),
    }
    for key, shape in shapes.items():
        if z[key].shape != shape:
            raise ValueError(f"{path}: {key} shape {z[key].shape}, expected {shape}")
    numeric = [
        "timestamp",
        "tcp_actual",
        "tcp_target_position",
        "tcp_target_quat",
        "gripper_actual_q",
        "gripper_target_q",
    ]
    if any(not np.isfinite(z[key]).all() for key in numeric):
        raise ValueError(f"{path}: nonfinite data")
    if n < 10 or not np.all(np.diff(z["timestamp"]) > 0):
        raise ValueError(f"{path}: short or unordered episode")
    if not np.all(z["active"]):
        raise ValueError(f"{path}: inactive frames require explicit segmentation")
    # Each action label must begin after its paired observation, so training does not use future information.
    if not np.all(z["source_command_started"] >= z["source_observation_timestamp"]):
        raise ValueError(f"{path}: action starts before its paired observation")
    if not np.allclose(np.diff(z["timestamp"]), 1 / 15, atol=1e-3):
        raise ValueError(f"{path}: timestamp spacing differs from 15 Hz")
    if not np.allclose(np.linalg.norm(z["tcp_target_quat"], axis=1), 1, atol=1e-3):
        raise ValueError(f"{path}: invalid target quaternion")
    if not np.all((z["gripper_actual_q"] >= 0) & (z["gripper_actual_q"] <= 5)):
        raise ValueError(f"{path}: measured gripper outside [0,5]")
    if not np.all((z["gripper_target_q"] >= 0) & (z["gripper_target_q"] <= 5)):
        raise ValueError(f"{path}: target gripper outside [0,5]")
    for name in z["main_rgb_path"]:
        image_path = path / str(name)
        if not image_path.is_file() or not image_path.resolve().is_relative_to(path.resolve()):
            raise ValueError(f"{path}: missing or unsafe image {name}")
    return z


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("--repo-id", default="local/ur5e_yellow_cube_white_plate")
    parser.add_argument("--output-root", type=pathlib.Path, default=pathlib.Path("data/lerobot"))
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.task.strip():
        parser.error("task must not be empty")
    episodes = sorted(args.source.glob("episode_*"))
    if not episodes:
        parser.error("no episodes found")
    checked = [(ep, read_episode(ep)) for ep in episodes]
    print(f"Validated {len(checked)} episodes, {sum(len(z['timestamp']) for _, z in checked)} frames")
    if args.audit_only:
        return

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    output = args.output_root.resolve() / args.repo_id
    # Never overwrite a prior conversion or write into the source episode tree.
    if output.exists():
        raise FileExistsError(f"Destination exists: {output}")
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=output,
        robot_type="ur5e",
        fps=15,
        use_videos=False,
        features={
            "image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (7,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=4,
        image_writer_processes=2,
    )
    for ep, z in checked:
        # LeRobot stores absolute targets; the policy converts them to relative actions during training.
        # The source target orientation is xyzw, while the 7D action uses a rotation vector.
        target_rotvec = Rotation.from_quat(z["tcp_target_quat"]).as_rotvec()
        for i, name in enumerate(z["main_rgb_path"]):
            with Image.open(ep / str(name)) as image:
                if image.size != (224, 224):
                    raise ValueError(f"{ep}: unexpected image size {image.size}")
                rgb = np.asarray(image.convert("RGB"))
            state = np.concatenate((z["tcp_actual"][i], [z["gripper_actual_q"][i]])).astype(np.float32)
            action = np.concatenate((z["tcp_target_position"][i], target_rotvec[i], [z["gripper_target_q"][i]])).astype(
                np.float32
            )
            dataset.add_frame({"image": rgb, "state": state, "actions": action, "task": args.task})
        # Keep source episode boundaries so 10-step action chunks cannot cross demonstrations.
        dataset.save_episode()
        print(f"Saved {ep.name}: {len(z['timestamp'])} frames")


if __name__ == "__main__":
    main()
