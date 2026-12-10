"""用解析例子和微型 backbone 验证 VAP 末段 Euler CM 的边界。"""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as _model
from openpi.shared import nnx_utils
from openpi.training import ur5e_cm


def test_teacher_terminal_skips_corrector_and_mixed_batch_keeps_heun():
    # 在设备执行时记录 teacher 实际看到的时间。
    """核对末段只查询一次速度, 混合批的非末段仍做 Heun 修正。"""
    queried_times = []

    def velocity(x, t):
        """提供随时间变化的模拟速度并记录实际查询时间。"""
        jax.debug.callback(queried_times.append, t, ordered=True)
        return x + t[:, None, None]

    run = jax.jit(lambda x, t, s: ur5e_cm.teacher_step(velocity, x, t, s))
    x = jnp.array([2.0, 3.0]).reshape(2, 1, 1)
    dt = 1 / ur5e_cm.GRID_STEPS
    terminal = run(x, jnp.full((2,), dt), jnp.zeros(2)).block_until_ready()
    np.testing.assert_allclose(terminal, x - dt * (x + dt))
    assert len(queried_times) == 1

    queried_times.clear()
    t = jnp.array([dt, 3 * dt])
    s = jnp.array([0.0, 2 * dt])
    mixed = run(x, t, s).block_until_ready()
    expected_euler = x - dt * (x + t[:, None, None])
    expected_heun = x - 0.5 * dt * (x + t[:, None, None] + expected_euler + s[:, None, None])
    np.testing.assert_allclose(mixed, jnp.concatenate((expected_euler[:1], expected_heun[1:])))
    np.testing.assert_array_equal(queried_times, jnp.array([[dt, 3 * dt], [dt, 2 * dt]]))


def test_consistency_loss_weights_intervals_and_stops_gradient():
    # 用已知误差和区间分开核对 pseudo-Huber 及 stop-gradient。
    """与手算 pseudo-Huber 比较, 并验证目标分支没有梯度。"""
    online = jnp.array([1.0, 2.0]).reshape(2, 1, 1)
    target = jnp.zeros_like(online)
    t = jnp.array([1.0, 0.5])
    s = jnp.zeros(2)
    loss, target_grad = jax.value_and_grad(ur5e_cm.consistency_loss, argnums=1)(online, target, t, s)
    expected = np.mean((np.sqrt(np.array([1.0, 4.0]) + 0.03**2) - 0.03) / np.array([1.0, 0.5]))
    np.testing.assert_allclose(loss, expected)
    np.testing.assert_array_equal(target_grad, target)


def test_sampling_makes_two_endpoint_calls_with_fixed_renoise():
    """核对两次调用的时间、第二份噪声的混合结果及最终动作。"""
    calls = []

    def velocity(x, t):
        """记录采样输入, 为两次端点预测提供确定性流速度。"""
        calls.append((x, t))
        return x + t[:, None, None]

    noise = jnp.arange(4.0).reshape(2, 1, 2)
    renoise = jnp.full_like(noise, 5.0)
    result = ur5e_cm.sample_consistency(velocity, noise, renoise)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][1], [1, 1])
    np.testing.assert_array_equal(calls[1][1], [0.5, 0.5])
    np.testing.assert_array_equal(calls[0][0], noise)
    np.testing.assert_array_equal(calls[1][0], 0.5 * (-1.0 + renoise))
    np.testing.assert_array_equal(result, jnp.full_like(noise, 0.75))


def test_vap_lr_schedule_is_independent_of_first_training_stop():
    """核对 100 次 warmup、1500 次停止点和 7023 次的余弦终点。"""
    schedule = ur5e_cm.LR_SCHEDULE.create()
    assert schedule(100) == pytest.approx(1e-5)
    assert schedule(7023) == pytest.approx(1e-6)
    assert schedule(1500) > schedule(7023)


class _TinyBackbone(nnx.Module):
    """沿用 Gemma 的参数树命名并用少量参数模拟三份模型角色。"""

    action_horizon = 1
    action_dim = 1

    def __init__(self):
        """用不同参数分别代表视觉语言 LoRA、动作 LoRA 和冻结动作权重。"""
        self.PaliGemma = nnx.Dict(
            llm=nnx.Dict(
                layers=nnx.Dict(
                    mlp=nnx.Dict(linear_lora_a=nnx.Param(jnp.array(0.5))),
                    mlp_1=nnx.Dict(linear_lora_a=nnx.Param(jnp.array(2.0)), linear=nnx.Param(jnp.array(0.25))),
                )
            )
        )

    def prepare_action_context(self, observation):
        """用冻结的视觉语言参数模拟观测前缀缓存。"""
        del observation
        return self.PaliGemma.llm.layers.mlp.linear_lora_a.value

    def predict_action_velocity(self, context, x, t):
        """构造依赖动作专家 LoRA 的速度, 以便验证准确的梯度路径。"""
        layers = self.PaliGemma.llm.layers
        return context + x * layers.mlp_1.linear_lora_a.value + t[:, None, None] * layers.mlp_1.linear.value


def test_train_and_reload_only_action_expert_lora():
    """验证动作 LoRA 有梯度、原主干未改动, 以及合法权重能用于两步推理。"""
    backbone = _TinyBackbone()
    graph, trainable, frozen = ur5e_cm.split_backbone(backbone)
    path = ("PaliGemma", "llm", "layers", "mlp_1", "linear_lora_a")
    assert set(trainable.flat_state()) == {path}
    assert ("PaliGemma", "llm", "layers", "mlp", "linear_lora_a") in frozen.flat_state()

    # 梯度只有动作 LoRA 一项。其他权重由原 backbone 提供。
    loss, grads = ur5e_cm.make_loss_and_grad(graph)(
        trainable, (frozen, trainable), trainable, jax.random.key(3), None, jnp.ones((2, 1, 1))
    )
    assert np.isfinite(loss)
    assert set(grads.flat_state()) == {path}
    assert abs(grads.flat_state()[path].value) > 0.0

    weights = jax.tree.map(lambda x: jnp.zeros_like(x), trainable).to_pure_dict()
    model = ur5e_cm.make_inference_model(backbone, weights)
    assert model.backbone.PaliGemma.llm.layers.mlp_1.linear_lora_a.value == 0.0
    assert backbone.PaliGemma.llm.layers.mlp_1.linear_lora_a.value == 2.0
    with pytest.raises(ValueError, match="different structure"):
        ur5e_cm.make_inference_model(backbone, {})

    sample_actions = nnx_utils.module_jit(model.sample_actions)
    observation = _model.Observation(images={}, image_masks={}, state=jnp.zeros((2, 1)))
    with pytest.raises(ValueError, match="shape"):
        model.sample_actions(jax.random.key(4), observation, noise=jnp.zeros((1, 1, 1)))
    actions = sample_actions(
        jax.random.key(4),
        observation,
        noise=jnp.zeros((2, 1, 1)),
        renoise=jnp.zeros((2, 1, 1)),
    )
    np.testing.assert_array_equal(actions, jnp.full((2, 1, 1), -0.6875))
