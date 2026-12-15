"""Reload both spline students and decode a complete training window without robot I/O."""

import argparse
from pathlib import Path

import jax
import numpy as np

from openpi.shared import nnx_utils
from openpi.training import ur5e_cm
from openpi.training import ur5e_distillation as dist
from openpi.training import ur5e_spline


def verify(teacher, checkpoint, seed):
    geometry = ur5e_spline.Geometry.from_teacher(teacher)
    obs, actions = next(dist._training_batches(teacher, seed))  # noqa: SLF001
    if actions.shape != (1, 10, 32):
        raise ValueError(f"Unexpected UR5e window {actions.shape}")
    for name in ("online", "ema"):
        weights = dist.load_artifact(teacher, checkpoint, method="spline-cm", weights=name)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(weights)):
            raise ValueError(f"Non-finite {name} parameters")
        student = ur5e_cm.make_inference_model(teacher.model, weights, geometry=geometry)
        sample = nnx_utils.module_jit(student.sample_actions, static_argnames=("return_both",))
        endpoints = sample(jax.random.key(seed), obs, return_both=True)
        for i, endpoint in enumerate(endpoints, start=1):
            if endpoint.shape != actions.shape or not np.isfinite(endpoint).all():
                raise ValueError(f"Invalid {name} endpoint {i}")
            print(f"{name} endpoint {i} {endpoint.shape} finite")
        del sample, student, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    verify(dist.load_teacher(args.teacher_checkpoint), args.checkpoint, args.seed)


if __name__ == "__main__":
    main()
