"""Data contract shared by the inference and simulation processes."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from examples.real_robot.convert_ur5e_to_lerobot import read_episode

HZ = 15
HORIZON = 10
FORMAT = "ur5e-base-xyz-m-rotvec-rad-gripper-q-v1"


def load_recording(episode: Path):
    data = read_episode(episode)
    digest = hashlib.sha256((episode / "steps.npz").read_bytes()).hexdigest()
    return data, digest


def image_at(episode: Path, data: dict, frame: int) -> np.ndarray:
    with Image.open(episode / data["main_rgb_path"][frame]) as image:
        if image.size != (224, 224):
            raise ValueError(f"Unexpected RGB dimensions at frame {frame}: {image.size}")
        return np.asarray(image.convert("RGB"))


def checked_chunk(value) -> np.ndarray:
    chunk = np.asarray(value, dtype=np.float64)
    if chunk.shape != (HORIZON, 7) or not np.isfinite(chunk).all():
        raise ValueError(f"Expected a finite [{HORIZON}, 7] action chunk, got {chunk.shape}")
    return chunk


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
