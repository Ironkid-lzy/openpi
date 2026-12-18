"""Generate absolute UR5e targets from recorded observations, without a robot connection."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from examples.real_robot.convert_ur5e_to_lerobot import TASK
from examples.real_robot.ur5e_replay import recording

TEACHER = "pi05_ur5e_single_camera_lora_teacher"


def load_policy(args):
    if args.checkpoint:
        from openpi.policies import policy_config
        from openpi.training import config

        settings = config.get_config(TEACHER)
        policy = policy_config.create_trained_policy(
            settings, args.checkpoint, sample_kwargs={"num_steps": args.euler_steps}
        )
        return policy, {
            "teacher": str(args.checkpoint.resolve()),
            "config": TEACHER,
            "euler_steps": args.euler_steps,
            "seed": args.seed,
            "action_dim": settings.model.action_dim,
        }

    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    policy = WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = policy.get_server_metadata()
    for key, expected in {
        "action_frame": "UR base",
        "action_format": "xyz_m_rotvec_rad_gripper_q",
        "action_horizon": recording.HORIZON,
        "action_hz": recording.HZ,
    }.items():
        if key in metadata and metadata[key] != expected:
            raise ValueError(f"Incompatible server metadata: {key}={metadata[key]!r}")
    return policy, {"host": args.host, "port": args.port, "metadata": metadata}


def predict(policy, source, episode, output, *, execute_steps=10, max_frames=None, prompt=TASK):
    if not 1 <= execute_steps <= recording.HORIZON or (max_frames is not None and max_frames < 1):
        raise ValueError("Expected 1-10 steps per request and a positive frame count")
    data, digest = recording.load_recording(episode)
    count = len(data["timestamp"])
    if max_frames is not None:
        count = min(count, max_frames)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "incomplete",
        "episode": str(episode.resolve()),
        "steps_sha256": digest,
        "policy": source,
        "prompt": prompt,
        "format": recording.FORMAT,
        "hz": recording.HZ,
        "frames": count,
        "execute_steps": execute_steps,
    }
    recording.dump(output / "manifest.json", manifest)
    policy.reset()
    with (output / "chunks.jsonl").open("x") as stream:
        for i in range(0, count, execute_steps):
            obs = {
                "observation/image": recording.image_at(episode, data, i),
                "observation/state": np.r_[data["tcp_actual"][i], data["gripper_actual_q"][i]].astype(np.float32),
                "prompt": prompt,
            }
            # Use independent noise per observation. A remote server owns its RNG.
            kwargs = {}
            if "action_dim" in source:
                rng = np.random.default_rng([source["seed"], i])
                kwargs["noise"] = rng.standard_normal((recording.HORIZON, source["action_dim"]), dtype=np.float32)
            started = time.monotonic()
            response = policy.infer(obs, **kwargs)
            row = {"observation_frame": i, "latency_s": time.monotonic() - started}
            for name in ("actions", "raw_actions"):
                if name == "actions" or name in response:
                    row[name] = recording.checked_chunk(response[name]).tolist()
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(f"Observation {i}/{count}  inference {row['latency_s']:.2f}s", flush=True)
    manifest["status"] = "completed"
    recording.dump(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True, help="Raw episode directory containing steps.npz")
    parser.add_argument("--output", type=Path, required=True, help="New directory for predictions")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--checkpoint", type=Path, help="Local UR5e SFT teacher step directory")
    policy.add_argument("--host", help="OpenPI UR5e WebSocket policy host")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--euler-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--execute-steps", type=int, default=recording.HORIZON, choices=range(1, 11))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--prompt", default=TASK)
    args = parser.parse_args()
    if args.host is not None and (args.euler_steps is not None or args.seed is not None):
        parser.error("--euler-steps and --seed apply to a local teacher only")
    args.euler_steps = 8 if args.euler_steps is None else args.euler_steps
    args.seed = 0 if args.seed is None else args.seed
    if args.euler_steps < 1 or args.seed < 0 or not args.prompt.strip():
        parser.error("Invalid Euler steps, seed or prompt")
    if args.output.exists() or not args.episode.is_dir():
        parser.error("Provide an existing episode and a new output directory")
    predict(
        *load_policy(args),
        args.episode,
        args.output,
        execute_steps=args.execute_steps,
        max_frames=args.max_frames,
        prompt=args.prompt,
    )


if __name__ == "__main__":
    main()
