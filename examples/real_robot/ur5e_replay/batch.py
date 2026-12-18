"""One OpenPI process per selection. Only the student worker needs the research checkout."""

import argparse
import json
from pathlib import Path

from examples.real_robot.ur5e_replay import predict

MODELS = {
    "teacher": "LoRA Teacher  ·  Euler 8",
    "cm": "纯 CM Student",
    "smooth": "方案一  ·  CM + LieSpline",
    "spline-cm": "方案三  ·  Spline-CM",
}


def checkpoints(root: Path, kind: str) -> list[Path]:
    if kind == "teacher":
        paths = [p.parent for p in (root / predict.TEACHER).glob("*/*/params") if (p.parent / "assets").is_dir()]
    else:
        method = "cm" if kind == "smooth" else kind
        paths = []
        for manifest in root.glob("*/*/manifest.json"):
            if not manifest.parent.name.isdigit():
                continue
            try:
                if json.loads(manifest.read_text()).get("method") == method:
                    paths.append(manifest.parent)
            except (OSError, ValueError):
                continue
    return sorted((p for p in paths if p.name.isdigit()), key=lambda p: (int(p.name), str(p)), reverse=True)


def run(args):
    if args.kind == "teacher":
        policy, source = predict.load_policy(args)
    else:
        from openpi.policies import ur5e_vap_policy
        from openpi.training import config

        policy = ur5e_vap_policy.create_policy(
            None,
            method="cm" if args.kind == "smooth" else args.kind,
            artifact=args.checkpoint,
            weights=args.weights,
            liespline=args.kind == "smooth",
        )
        source = {
            "artifact": str(args.checkpoint.resolve()),
            "weights": args.weights,
            "metadata": policy.metadata,
            "seed": args.seed,
            "action_dim": config.get_config(predict.TEACHER).model.action_dim,
        }
    source["kind"] = args.kind
    for episode in args.episodes:
        print(episode.name, flush=True)
        predict.predict(
            policy,
            source,
            episode,
            args.output / episode.name,
            execute_steps=args.execute_steps,
            max_frames=args.max_frames,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", choices=("online", "ema"), default="online")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-steps", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.set_defaults(seed=0, euler_steps=8)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
