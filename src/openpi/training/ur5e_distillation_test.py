"""检查 UR5e 训练批量、checkpoint 身份校验和原 Euler 采样。"""

import argparse
import json
from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.models import pi0
from openpi.training import ur5e_distillation as distillation


class _ToyWeights(nnx.Module):
    """提供只有一个 FP32 参数的模型, 方便手算优化器和 EMA 更新。"""

    def __init__(self, value):
        """把指定标量包装成 NNX 参数。"""
        self.value = nnx.Param(jnp.asarray(value, dtype=jnp.float32))


class _ToyEuler:
    """用随时间和当前状态变化的向量场检查 Euler 采样的步数与端点。"""

    sample_actions = pi0.Pi0.sample_actions

    def prepare_action_context(self, observation):
        """直接返回数值条件, 避免在测试里构造实际图像缓存。"""
        return observation

    def predict_action_velocity(self, context, noisy_actions, timestep):
        """返回随当前动作、观测和噪声时间变化的可手算速度。"""
        return context + 0.1 * noisy_actions + timestep[:, None, None]


@pytest.mark.parametrize("steps", [1, 2, 8, 10])
def test_euler_matches_previous_recurrence(steps):
    """将重构后的采样与独立的原 Euler 递推比较, 覆盖 1、2、8、10 步。"""
    sampler = _ToyEuler()
    noise = jnp.array([[[0.2, -2.0]], [[0.4, 3.0]]], dtype=jnp.float32)
    conditioning = jnp.array([0.1, 0.2], dtype=jnp.float32)[:, None, None]

    # 旧入口在当前时间预测速度, 再走负步长。用独立循环计算参考值。
    expected = noise
    for i in range(steps):
        time = 1 - i / steps
        expected = expected - (conditioning + 0.1 * expected + time) / steps
    actual = jax.jit(lambda: sampler.sample_actions(jax.random.key(0), conditioning, noise=noise, num_steps=steps))()
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_complete_windows_remain_within_episodes():
    """检查索引跳过过短示范和每条示范的填充尾段。"""
    assert distillation._complete_window_indices([4, 2, 5], 3) == [0, 1, 6, 7, 8]  # noqa: SLF001


def test_training_averages_gradients_and_publishes_reloadable_artifacts(tmp_path, monkeypatch):
    """用已知梯度验证更新次数、累计平均、EMA 和产物身份校验。"""
    train_config = SimpleNamespace(data=SimpleNamespace(episodes=(1, 2)))
    teacher = SimpleNamespace(config=train_config, identity={"params_sha256": "teacher-id"}, path=tmp_path / "teacher")
    params = nnx.state(_ToyWeights(4))
    args = argparse.Namespace(
        output_dir=tmp_path / "artifacts",
        effective_batch_size=2,
        seed=42,
        max_updates=2,
    )

    # 两次更新分别取梯度均值 2 和 3。EMA 和保存都在优化器更新后执行。
    def batches(teacher, seed):
        """按固定顺序提供四个样本, 分别组成两次有效批量更新。"""
        assert teacher.identity == {"params_sha256": "teacher-id"}
        assert seed == 42
        for gradient in (1, 3, 2, 4):
            yield None, gradient

    def loss_and_grad(params, frozen, ema, rng, obs, actions):
        """返回手工设定的损失和梯度, 用来隔离验证公共训练循环。"""
        assert frozen == "frozen"
        return jnp.asarray(actions, dtype=jnp.float32), nnx.state(_ToyWeights(actions))

    monkeypatch.setattr(distillation, "_training_batches", batches)
    distillation.run_training(
        teacher=teacher,
        args=args,
        params=params,
        frozen="frozen",
        optimizer=optax.sgd(1.0),
        loss_and_grad=loss_and_grad,
        recipe={},
        save_interval=1,
        ema_decay=0.5,
    )
    log = [json.loads(line) for line in (args.output_dir / "train.jsonl").read_text().splitlines()]
    assert [record["loss"] for record in log] == [2.0, 3.0]
    assert [record["grad_norm"] for record in log] == [2.0, 3.0]
    assert distillation.load_artifact(teacher, args.output_dir / "1")["value"] == 2
    assert distillation.load_artifact(teacher, args.output_dir / "2")["value"] == -1
    assert distillation.load_artifact(teacher, args.output_dir / "2", weights="ema")["value"] == 1
    wrong_teacher = SimpleNamespace(identity={"params_sha256": "wrong"})
    with pytest.raises(ValueError, match="different teacher"):
        distillation.load_artifact(wrong_teacher, args.output_dir / "2")

    # CM 加载器只接受声明为 CM 的训练产物。
    manifest_path = args.output_dir / "2" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "method": "other"}))
    with pytest.raises(ValueError, match="Expected a CM artifact"):
        distillation.load_artifact(teacher, args.output_dir / "2")
