"""组织 UR5e CM 所用的数据、训练循环和权重保存。

读取原 teacher 和训练示范, 累计梯度, 更新在线和 EMA 权重。CM 损失和末段 Euler 目标定义在 ur5e_cm.py。
"""

import argparse
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
import tempfile

from flax import nnx
import jax
import jax.numpy as jnp
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
import numpy as np
import optax
import orbax.checkpoint as ocp
import torch

from openpi import transforms
from openpi.models import model
from openpi.models import pi0
from openpi.training import checkpoints
from openpi.training import config
from openpi.training import data_loader

TEACHER_CONFIG = "pi05_ur5e_single_camera_lora_teacher"
TEACHER_STEPS = 8
ARTIFACT_VERSION = 1
SPLINE_FORMAT = {
    "version": 2,
    "method": "spline-cm",
    "representation": {
        "name": "ur5e-local-se3-v1",
        "horizon": 10,
        "dim": 32,
        "hz": 15,
        "degree": 3,
        "stride": 2,
        "anchor_phase": 3,
        "slots": [3, 4, 5],
        "boundary": "lie-lsq-final-euler",
        "head": "pooled-skip-sft-pose-v1",
        "normalization": "teacher-quantiles",
        "sampling_sigmas": [1.0, 0.5],
    },
}


def artifact_format(method):
    if method == "cm":
        return {"version": ARTIFACT_VERSION, "method": "cm"}
    if method == "spline-cm":
        return SPLINE_FORMAT
    raise ValueError(f"Unknown CM method {method!r}")


@dataclasses.dataclass(frozen=True)
class Teacher:
    """把冻结模型、原数据配置和归一化统计捆绑在一起。

    identity 包含权重及归一化文件的哈希, 供加载蒸馏产物时核对。
    """

    model: pi0.Pi0
    config: config.TrainConfig
    norm_stats: dict[str, transforms.NormStats]
    identity: dict[str, str]
    path: Path


def _positive_int(value: str) -> int:
    """校验命令行中的批量、更新数等参数至少为 1。"""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _seed(value: str) -> int:
    """将种子解析为 JAX 随机键使用的无符号 32 位范围内的整数。"""
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be in [0, 2**32)")
    return seed


def add_training_args(parser: argparse.ArgumentParser, *, max_updates: int, effective_batch_size: int) -> None:
    """为 CM 训练入口添加运行路径和训练预算选项。

    有效 batch 是每次优化器更新累计的样本数。
    """
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-updates", type=_positive_int, default=max_updates)
    parser.add_argument("--effective-batch-size", type=_positive_int, default=effective_batch_size)
    parser.add_argument("--seed", type=_seed, default=42)


def _file_hash(path: Path) -> str:
    """分块读取文件并计算 SHA-256, 避免一次把整个权重文件读进内存。"""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _params_hash(path: Path) -> str:
    # 哈希覆盖权重文件和相对路径。复制到另一台主机后仍能核对同一份 teacher。
    """对排序后的 checkpoint 文件路径及内容哈希再做一次 SHA-256。

    相同的目录内容复制到另一台机器后仍可通过身份核对。
    """
    digest = hashlib.sha256()
    files = sorted(file for file in path.rglob("*") if file.is_file())
    if not files:
        raise FileNotFoundError(f"No parameter files under {path}")
    for file in files:
        digest.update(file.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(_file_hash(file)))
    return digest.hexdigest()


def load_teacher(path: Path | str) -> Teacher:
    """从训练 checkpoint 严格恢复原 π0.5 主干和配套归一化统计。

    模型沿用原策略入口的 BF16 加载精度。返回的身份记录用于核对 CM LoRA 的来源。
    """
    path = Path(path).expanduser().resolve(strict=True)
    train_config = config.get_config(TEACHER_CONFIG)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    stats_path = path / "assets" / data_config.asset_id / "norm_stats.json"
    params_path = path / "params"
    identity = {
        "config": TEACHER_CONFIG,
        "norm_stats_sha256": _file_hash(stats_path),
        "params_sha256": _params_hash(params_path),
    }
    norm_stats = checkpoints.load_norm_stats(path / "assets", data_config.asset_id)
    params = model.restore_params(params_path, dtype=jnp.bfloat16)
    backbone = train_config.model.load(params, remove_extra_params=False)
    backbone.eval()
    return Teacher(backbone, train_config, norm_stats, identity, path)


def _complete_window_indices(episode_lengths: list[int], horizon: int) -> list[int]:
    """计算每条示范中还能取满 horizon 帧的窗口起点。

    返回的索引对应按 episode 顺序排列的数据行。跳过会触发 LeRobot 末帧补齐的尾段。
    """
    indices = []
    episode_start = 0
    for length in episode_lengths:
        indices.extend(range(episode_start, episode_start + max(0, length - horizon + 1)))
        episode_start += length
    return indices


def _training_batches(teacher: Teacher, seed: int):
    """按固定训练划分产生单条 JAX 观测和归一化动作块。

    先筛除不完整窗口, 再复用原 UR5e 变换和 teacher 统计。随机打乱由 seed 控制。
    """
    train_config = teacher.config
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    data_config = dataclasses.replace(data_config, norm_stats=teacher.norm_stats)
    horizon = train_config.model.action_horizon
    metadata = LeRobotDatasetMetadata(data_config.repo_id)
    episodes = sorted(data_config.episodes)
    lengths = [metadata.episodes[episode]["length"] for episode in episodes]
    dataset = data_loader.create_torch_dataset(data_config, horizon, train_config.model)
    if len(dataset) != sum(lengths):
        raise ValueError("LeRobot row count does not match the recorded teacher episode split")
    indices = _complete_window_indices(lengths, horizon)
    if not indices:
        raise ValueError("No complete action windows in the teacher training split")
    transformed = data_loader.transform_dataset(torch.utils.data.Subset(dataset, indices), data_config)
    loader = data_loader.TorchDataLoader(
        transformed, local_batch_size=1, shuffle=True, seed=seed, num_workers=0, framework="jax"
    )
    for batch in loader:
        yield model.Observation.from_dict(batch), batch["actions"]


def save_artifact(output_dir: Path, step: int, manifest: dict, params: nnx.State, ema: nnx.State) -> Path:
    """保存单次更新对应的 FP32 LoRA 权重和身份清单。

    在线权重写入 online。CM 的 EMA 单独写入 ema。写完后再把临时目录移到正式步数路径。
    """
    destination = output_dir / str(step)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        checkpoint = Path(staging) / "checkpoint"
        checkpoint.mkdir()
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(checkpoint / "online", {"params": params.to_pure_dict()})
            checkpointer.save(checkpoint / "ema", {"params": ema.to_pure_dict()})
        (checkpoint / "manifest.json").write_text(json.dumps({**manifest, "step": step}, indent=2) + "\n")
        checkpoint.rename(destination)
    return destination


def load_artifact(teacher: Teacher, path: Path | str, *, weights: str = "online", method: str = "cm") -> dict:
    """验证 CM 产物、原 teacher 与归一化统计后读取在线或 EMA LoRA。

    返回原样键名的参数字典并一次搬到 JAX 设备。组装模型时再核对参数树的形状和精度。
    """
    path = Path(path).expanduser().resolve(strict=True)
    manifest = json.loads((path / "manifest.json").read_text())
    if any(manifest.get(key) != value for key, value in artifact_format(method).items()):
        raise ValueError(f"Expected a CM artifact with matching method and representation ({method}): {path}")
    if manifest.get("teacher") != teacher.identity or manifest.get("teacher_steps") != TEACHER_STEPS:
        raise ValueError(f"Artifact was trained with different teacher weights, config, or statistics: {path}")
    if weights not in ("online", "ema"):
        raise ValueError(f"Invalid CM weight selection {weights!r}")
    # 蒸馏产物保存的是 NNX pure dict。直接读取可保留原始键名和 FP32 精度。
    with ocp.PyTreeCheckpointer() as checkpointer:
        item = {"params": checkpointer.metadata(path / weights)["params"]}
        restore_args = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item)
        params = checkpointer.restore(path / weights, args=ocp.args.PyTreeRestore(item=item, restore_args=restore_args))
    return jax.device_put(params["params"])


@jax.jit
def add_gradients(total, gradient):
    """用 FP32 合并当前微批梯度和已有梯度和。"""
    return jax.tree.map(lambda previous, current: previous + current.astype(jnp.float32), total, gradient)


def make_optimizer_step(optimizer: optax.GradientTransformation, batch_size: int, ema_decay: float):
    """创建作用于一个完整有效批量的 JIT 参数更新函数。"""

    @jax.jit
    def step(params, optimizer_state, gradient_sum, ema):
        """先平均梯度再交给优化器执行裁剪和更新。

        EMA 在在线参数更新后跟随一次。
        """
        gradients = jax.tree.map(lambda gradient: gradient / batch_size, gradient_sum)
        updates, optimizer_state = optimizer.update(gradients, optimizer_state, params)
        params = optax.apply_updates(params, updates)
        ema = jax.tree.map(lambda old, new: ema_decay * old + (1 - ema_decay) * new, ema, params)
        return params, optimizer_state, ema, optax.global_norm(gradients)

    return step


def run_training(
    *, teacher, args, params, frozen, optimizer, loss_and_grad, recipe, save_interval, ema_decay, method="cm"
) -> None:
    """按优化器更新次数执行训练并写入 run.json、train.jsonl 和步数目录。

    params 是唯一交给优化器更新的参数树。frozen 提供 CM 前向所需的冻结底座和 teacher LoRA。
    """
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        **artifact_format(method),
        "teacher": teacher.identity,
        "teacher_checkpoint": str(teacher.path),
        "teacher_steps": TEACHER_STEPS,
        "train_episodes": teacher.config.data.episodes,
        "seed": args.seed,
        "effective_batch_size": args.effective_batch_size,
        "max_updates": args.max_updates,
        "save_interval": save_interval,
        "ema_decay": ema_decay,
        "recipe": recipe,
    }
    (output_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")

    batches = iter(_training_batches(teacher, args.seed))
    rng = jax.random.key(args.seed)
    optimizer_state = optimizer.init(params)
    ema = params
    apply_step = make_optimizer_step(optimizer, args.effective_batch_size, ema_decay)
    zero_gradients = jax.tree.map(lambda parameter: jnp.zeros(parameter.shape, jnp.float32), params)
    # 保存时钟只在完整有效 batch 更新后前进。逐小批同步防止单卡排队占满内存。
    with (output_dir / "train.jsonl").open("w", buffering=1) as journal:
        for step in range(1, args.max_updates + 1):
            gradient_sum = zero_gradients
            loss_sum = 0.0
            for _ in range(args.effective_batch_size):
                obs, actions = next(batches)
                rng, batch_rng = jax.random.split(rng)
                loss, gradients = loss_and_grad(params, frozen, ema, batch_rng, obs, actions)
                loss_sum += float(loss)
                if not np.isfinite(loss_sum):
                    raise FloatingPointError(f"Non-finite loss before update {step}")
                gradient_sum = add_gradients(gradient_sum, gradients)
            params, optimizer_state, ema, grad_norm = apply_step(params, optimizer_state, gradient_sum, ema)
            grad_norm = float(grad_norm)
            if not np.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm at update {step}")
            metrics = {"step": step, "loss": loss_sum / args.effective_batch_size, "grad_norm": grad_norm}
            journal.write(json.dumps(metrics) + "\n")
            logging.info("%s", metrics)
            if step % save_interval == 0 or step == args.max_updates:
                logging.info("Saved %s", save_artifact(output_dir, step, manifest, params, ema))
