"""实现 VAP 末段 Euler 纯 CM 的训练目标和两步采样。

冻结 teacher 负责相邻区间积分, EMA student 负责生成监督端点, 在线 student 是唯一更新梯度的分支。
"""

from collections.abc import Callable

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import pi0
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils
from openpi.training import optimizer

GRID_STEPS = 32
HUBER_C = 0.03
EMA_DECAY = 0.99
SAMPLING_SIGMAS = (1.0, 0.5)
LR_SCHEDULE = optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=1e-5, decay_steps=7023, decay_lr=1e-6)

# Gemma 将动作专家的模块命名为 *_1。优化器只接收这些模块的 LoRA 参数。
ACTION_EXPERT_LORA = nnx.All(nnx.Param, nnx_utils.PathRegex(r"PaliGemma/llm/.+_1/.*lora_[ab]"))
PredictVelocity = Callable[[jax.Array, jax.Array], jax.Array]


def split_backbone(backbone: pi0.Pi0) -> tuple[nnx.GraphDef, nnx.State, nnx.State]:
    """把 π0.5 拆为模型结构、动作专家 LoRA 及冻结参数三部分。

    仅 LoRA 进入优化器和 EMA。其余权重由原 teacher、在线 student、EMA student 共用。
    """
    graph, lora, frozen = nnx.split(backbone, ACTION_EXPERT_LORA, ...)
    if not lora:
        raise ValueError("The π0.5 checkpoint has no action-expert LoRA parameters.")
    # 参数和 EMA 以 FP32 保存。Gemma 前向按自身的计算精度使用这些参数。
    return graph, jax.tree.map(lambda value: value.astype(jnp.float32), lora), frozen


def teacher_step(predict_velocity: PredictVelocity, x_t: jax.Array, t: jax.Array, s: jax.Array) -> jax.Array:
    """将带噪动作块 [B, H, D] 从噪声时间 t 积分到相邻 s。

    其中 H 为动作帧数, D 为模型动作维度。普通区间用 Heun, s=0 时保留 Euler 结果。
    """
    delta = (s - t)[:, None, None]
    v_t = predict_velocity(x_t, t).astype(jnp.float32)
    euler = x_t + delta * v_t
    terminal = s == 0

    def heun() -> jax.Array:
        # 非末段样本走 Heun。末段样本用正时间参与批处理并舍掉校正量。
        """用 Euler 预测状态上的第二次速度估计来修正普通区间。

        混合批里的末段样本使用正时间占位, 并保留原 Euler 输出。
        """
        v_s = predict_velocity(euler, jnp.where(terminal, t, s)).astype(jnp.float32)
        corrected = x_t + 0.5 * delta * (v_t + v_s)
        return jnp.where(terminal[:, None, None], euler, corrected)

    # 全批都在末段时省掉第二次前向。teacher 始终在正时间查询速度。
    return jax.lax.cond(jnp.all(terminal), lambda: euler, heun)


def _endpoint(x: jax.Array, t: jax.Array, velocity: jax.Array) -> jax.Array:
    # openpi 的噪声时间从纯噪声 t=1 走向干净动作 t=0。
    """用当前位置 x 和流速度估计完整的干净动作块 x - t * velocity。"""
    return x - t[:, None, None] * velocity.astype(jnp.float32)


def _ema_endpoint(predict_velocity: PredictVelocity, x_s: jax.Array, t: jax.Array, s: jax.Array) -> jax.Array:
    """用 EMA 权重把 teacher 给出的 x_s 映射为干净端点。

    s=0 时端点就是输入 x_s, 可省去整批的 EMA 前向。
    """
    terminal = s == 0

    def predict() -> jax.Array:
        # F(x, 0) 是恒等映射。EMA 与 teacher 一样只查询正时间。
        """为正噪声时间预测端点, 并将同批 s=0 项还原为 x_s。"""
        velocity = predict_velocity(x_s, jnp.where(terminal, t, s))
        predicted = _endpoint(x_s, s, velocity)
        return jnp.where(terminal[:, None, None], x_s, predicted)

    return jax.lax.cond(jnp.all(terminal), lambda: x_s, predict)


def consistency_loss(endpoint: jax.Array, target: jax.Array, t: jax.Array, s: jax.Array) -> jax.Array:
    """比较在线端点与停止梯度的 EMA 端点。

    逐动作元素计算 pseudo-Huber, 按 1/(t-s) 加权并取均值。
    """
    error_squared = jnp.square(endpoint - jax.lax.stop_gradient(target))
    penalty = error_squared / (jnp.sqrt(error_squared + HUBER_C**2) + HUBER_C)
    return jnp.mean(penalty / (t - s)[:, None, None])


def make_loss_and_grad(graph: nnx.GraphDef) -> Callable:
    """创建 JIT 编译的单微批损失与梯度函数。"""

    def loss(
        online: nnx.State,
        fixed: tuple[nnx.State, nnx.State],
        ema: nnx.State,
        rng: jax.Array,
        observation: _model.Observation,
        actions: jax.Array,
    ) -> jax.Array:
        """抽相邻噪声时间并把真实动作与噪声混合成 x_t。

        teacher 用 x_t 构造 x_s, EMA 产生目标, 在线 student 预测端点后与目标比较。
        """
        frozen, teacher_lora = fixed
        teacher = nnx.merge(graph, frozen, teacher_lora)
        ema_model = nnx.merge(graph, frozen, ema)
        student = nnx.merge(graph, frozen, online)

        # 三者只在动作专家 LoRA 有差别。图像和指令的 KV cache 可以共用。
        context = teacher.prepare_action_context(observation)
        time_rng, noise_rng = jax.random.split(rng)
        grid_index = jax.random.randint(time_rng, (actions.shape[0],), 1, GRID_STEPS + 1)
        t = grid_index / GRID_STEPS
        s = (grid_index - 1) / GRID_STEPS
        noise = jax.random.normal(noise_rng, actions.shape, dtype=jnp.float32)
        t_action = t[:, None, None]
        x_t = (1.0 - t_action) * actions.astype(jnp.float32) + t_action * noise

        x_s = teacher_step(lambda x, time: teacher.predict_action_velocity(context, x, time), x_t, t, s)
        target = _ema_endpoint(lambda x, time: ema_model.predict_action_velocity(context, x, time), x_s, t, s)
        student_velocity = student.predict_action_velocity(context, x_t, t)
        return consistency_loss(_endpoint(x_t, t, student_velocity), target, t, s)

    # 梯度只传给 online。冻结底座、teacher 参数和 EMA 均以动态参数传入。
    return jax.jit(jax.value_and_grad(loss))


def sample_consistency(predict_velocity: PredictVelocity, noise: jax.Array, renoise: jax.Array) -> jax.Array:
    """先从纯噪声预测动作, 再独立加噪到 0.5 并预测一次。

    两次前向都操作整个 [B, H, D] 动作块。
    """
    first, second = SAMPLING_SIGMAS
    batch_size = noise.shape[0]
    t = jnp.full((batch_size,), first, dtype=jnp.float32)
    a_hat = _endpoint(noise, t, predict_velocity(noise, t))

    # 用独立高斯噪声把第一次的动作预测送回 t=0.5 再预测一次。
    x_s = (1.0 - second) * a_hat + second * renoise
    s = jnp.full((batch_size,), second, dtype=jnp.float32)
    return _endpoint(x_s, s, predict_velocity(x_s, s))


class ConsistencyPolicyModel(nnx.Module):
    """在 π0.5 backbone 上提供 VAP 两步动作采样入口。"""

    def __init__(self, backbone: pi0.Pi0):
        """接收已经叠加相应 LoRA 的主干, 作为两步 CM 的速度预测器。"""
        self.backbone = backbone

    @property
    def action_horizon(self) -> int:
        """取主干的动作块长度, 用于确定两份噪声的 H。"""
        return self.backbone.action_horizon

    @property
    def action_dim(self) -> int:
        """取主干的填充后动作维度, 用于确定两份噪声的 D。"""
        return self.backbone.action_dim

    def sample_actions(
        self,
        rng: jax.Array,
        observation: _model.Observation,
        *,
        noise: jax.Array | None = None,
        renoise: jax.Array | None = None,
    ) -> jax.Array:
        """编码观测一次, 然后用同一个缓存运行两步 CM。

        可显式传入初始噪声和第二次噪声。它们都应为 [B, H, D], 用于复现配对推理。
        """
        batch_size = observation.state.shape[0]
        shape = (batch_size, self.action_horizon, self.action_dim)
        noise_rng, renoise_rng = jax.random.split(rng)
        if noise is None:
            noise = jax.random.normal(noise_rng, shape, dtype=jnp.float32)
        if renoise is None:
            renoise = jax.random.normal(renoise_rng, shape, dtype=jnp.float32)
        if noise.shape != shape or renoise.shape != shape:
            raise ValueError(f"CM noise and renoise must both have shape {shape}.")
        context = self.backbone.prepare_action_context(observation)
        return sample_consistency(
            lambda x, t: self.backbone.predict_action_velocity(context, x, t),
            noise.astype(jnp.float32),
            renoise.astype(jnp.float32),
        )


def make_inference_model(backbone: pi0.Pi0, weights: at.Params) -> ConsistencyPolicyModel:
    """严格核对 LoRA 参数名、形状和精度, 再装配成独立 CM 推理模型。

    原 backbone 对象继续保留 teacher 权重。
    """
    graph, student, frozen = split_backbone(backbone)
    at.check_pytree_equality(expected=student.to_pure_dict(), got=weights, check_shapes=True, check_dtypes=True)
    student.replace_by_pure_dict(weights)
    return ConsistencyPolicyModel(nnx.merge(graph, frozen, student))
