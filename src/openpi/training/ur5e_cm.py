"""实现纯 CM 和样条端点 CM 的训练目标和两步采样。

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
from openpi.training import ur5e_spline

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
    return endpoint_target(lambda x, time: _endpoint(x, time, predict_velocity(x, time)), x_s, t, s)


def endpoint_target(predict, x_s, t, s, *, project=None):
    x_s = jax.lax.stop_gradient(x_s)
    terminal = s == 0
    boundary = x_s
    if project is not None:
        boundary = jax.lax.cond(jnp.any(terminal), lambda: project(x_s, terminal), lambda: x_s)

    def positive():
        predicted = predict(x_s, jnp.where(terminal, t, s))
        return jnp.where(terminal[:, None, None], boundary, predicted)

    return jax.lax.stop_gradient(jax.lax.cond(jnp.all(terminal), lambda: boundary, positive))


def spline_params(backbone, lora):
    """Independent, trainable temporal pooling and SFT-initialized pose readout."""
    if (backbone.action_horizon, backbone.action_dim) != (10, 32):
        raise ValueError("Spline CM requires [B,10,32]")
    proj = backbone.action_out_proj

    def param(value):
        return nnx.Param(jnp.asarray(value, jnp.float32)).to_state()

    return nnx.State(
        {
            "lora": lora.raw_mapping,
            "head": {
                "pool": param(ur5e_spline.POOL),
                "kernel": param(proj.kernel.value[:, :6]),
                "bias": param(proj.bias.value[:6]),
            },
        }
    )


def spline_endpoint(model, head, geometry, state, context, x, t):
    hidden = model.action_features(context, x, t)
    velocity = model.action_out_proj(hidden)
    auxiliary = _endpoint(x[..., 6:], t, velocity[..., 6:])
    # Pool the noisy skip and hidden features with the same time map.
    pool = head["pool"].value
    features = pool @ hidden.astype(jnp.float32)
    readout = features @ head["kernel"].value + pool.sum(-1, keepdims=True) * head["bias"].value
    slots = _endpoint(pool @ x[..., :6], t, readout)
    return geometry.endpoint(state, slots, auxiliary, mass=pool.sum(-1, keepdims=True))


def consistency_loss(endpoint: jax.Array, target: jax.Array, t: jax.Array, s: jax.Array) -> jax.Array:
    """比较在线端点与停止梯度的 EMA 端点。

    逐动作元素计算 pseudo-Huber, 按 1/(t-s) 加权并取均值。
    """
    error_squared = jnp.square(endpoint - jax.lax.stop_gradient(target))
    penalty = error_squared / (jnp.sqrt(error_squared + HUBER_C**2) + HUBER_C)
    return jnp.mean(penalty / (t - s)[:, None, None])


def make_loss_and_grad(graph: nnx.GraphDef, *, geometry: ur5e_spline.Geometry | None = None) -> Callable:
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
        ema_model = nnx.merge(graph, frozen, ema if geometry is None else ema["lora"])
        student = nnx.merge(graph, frozen, online if geometry is None else online["lora"])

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
        if geometry is not None:
            state = observation.state
            target = endpoint_target(
                lambda x, time: spline_endpoint(ema_model, ema["head"], geometry, state, context, x, time),
                x_s,
                t,
                s,
                project=lambda x, mask: geometry.project(state, x, mask),
            )
            prediction = spline_endpoint(student, online["head"], geometry, state, context, x_t, t)
            return consistency_loss(prediction, target, t, s)
        target = _ema_endpoint(lambda x, time: ema_model.predict_action_velocity(context, x, time), x_s, t, s)
        student_velocity = student.predict_action_velocity(context, x_t, t)
        return consistency_loss(_endpoint(x_t, t, student_velocity), target, t, s)

    # 梯度只传给 online。冻结底座、teacher 参数和 EMA 均以动态参数传入。
    return jax.jit(jax.value_and_grad(loss))


def sample_consistency(predict_velocity: PredictVelocity, noise: jax.Array, renoise: jax.Array) -> jax.Array:
    """先从纯噪声预测动作, 再独立加噪到 0.5 并预测一次。

    两次前向都操作整个 [B, H, D] 动作块。
    """
    return sample_endpoints(lambda x, t: _endpoint(x, t, predict_velocity(x, t)), noise, renoise)[1]


def sample_endpoints(predict, noise, renoise):
    """Return both decoded endpoints for paired evaluation."""
    first, second = SAMPLING_SIGMAS
    batch_size = noise.shape[0]
    t = jnp.full((batch_size,), first, dtype=jnp.float32)
    a_hat = predict(noise, t)

    # 用独立高斯噪声把第一次的动作预测送回 t=0.5 再预测一次。
    x_s = (1.0 - second) * a_hat + second * renoise
    s = jnp.full((batch_size,), second, dtype=jnp.float32)
    return a_hat, predict(x_s, s)


class ConsistencyPolicyModel(nnx.Module):
    """在 π0.5 backbone 上提供 VAP 两步动作采样入口。"""

    def __init__(self, backbone: pi0.Pi0, *, head=None, geometry=None):
        """接收已经叠加相应 LoRA 的主干, 作为两步 CM 的速度预测器。"""
        self.backbone = backbone
        self.head = head
        self.geometry = geometry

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
        return_both: bool = False,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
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

        def predict(x, t):
            if self.geometry is None:
                return _endpoint(x, t, self.backbone.predict_action_velocity(context, x, t))
            return spline_endpoint(self.backbone, self.head, self.geometry, observation.state, context, x, t)

        endpoints = sample_endpoints(predict, noise.astype(jnp.float32), renoise.astype(jnp.float32))
        return endpoints if return_both else endpoints[1]


def make_inference_model(
    backbone: pi0.Pi0, weights: at.Params, *, geometry: ur5e_spline.Geometry | None = None
) -> ConsistencyPolicyModel:
    """Validate the complete trainable tree before attaching it to the frozen backbone."""
    graph, student, frozen = split_backbone(backbone)
    if geometry is not None:
        student = spline_params(backbone, student)
    at.check_pytree_equality(expected=student.to_pure_dict(), got=weights, check_shapes=True, check_dtypes=True)
    student.replace_by_pure_dict(weights)
    if geometry is None:
        return ConsistencyPolicyModel(nnx.merge(graph, frozen, student))
    head = nnx.Dict(**{k: nnx.Param(v.value) for k, v in student["head"].items()})
    return ConsistencyPolicyModel(nnx.merge(graph, frozen, student["lora"]), head=head, geometry=geometry)
