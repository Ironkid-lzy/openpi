"""用小型动作模型验证 Euler 和 CM 的加载、采样和 UR5e 动作还原。"""

from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import msgpack_numpy
import pytest
import tyro

from openpi import transforms
from openpi.models import pi0
from openpi.policies import ur5e_liespline
from openpi.policies import ur5e_single_camera_policy
from openpi.training import config
from openpi.training import ur5e_cm
from openpi.training import ur5e_distillation as distillation
from scripts import serve_policy


class _ToyBackbone(nnx.Module):
    """提供可保存的小尺寸 LoRA 主干来验证两条完整策略路径。"""

    action_dim = 32
    action_horizon = 10
    sample_actions = pi0.Pi0.sample_actions

    def __init__(self):
        """构造符合生产命名规则的 LoRA 参数。"""
        self.PaliGemma = nnx.Dict(llm=nnx.Dict(q_einsum_1=nnx.Dict(lora_a=nnx.Param(jnp.zeros(1)))))

    def prepare_action_context(self, observation):
        """直接传递观测, 作为小模型的缓存替代。"""
        return observation

    def predict_action_velocity(self, context, noisy_actions, timestep):
        """用终点为零的流场验证两个策略都能正确还原绝对 TCP。"""
        return noisy_actions / timestep[:, None, None]


@pytest.mark.parametrize(("method", "calls", "smooth"), [("euler", 8, False), ("cm", 2, False), ("cm", 2, True)])
def test_policy_load_and_absolute_actions(method, calls, smooth, tmp_path, monkeypatch):
    """走真实权重保存和策略加载路径, 验证输出格式、坐标与采样调用次数元数据。"""
    backbone = _ToyBackbone()
    data_config = config.DataConfig(
        data_transforms=transforms.Group(
            inputs=[ur5e_single_camera_policy.Inputs()], outputs=[ur5e_single_camera_policy.Outputs()]
        )
    )
    train_config = SimpleNamespace(
        data=SimpleNamespace(create=lambda *_: data_config), policy_metadata={}, model=None, assets_dirs=None
    )
    teacher = SimpleNamespace(model=backbone, config=train_config, norm_stats={}, identity={"params_sha256": "toy"})

    def load_teacher(path):
        assert str(path) == str(tmp_path)
        return teacher

    monkeypatch.setattr(distillation, "load_teacher", load_teacher)
    artifact = None
    if method == "cm":
        _, params, _ = ur5e_cm.split_backbone(backbone)
        metadata = {
            "version": distillation.ARTIFACT_VERSION,
            "method": method,
            "teacher_steps": distillation.TEACHER_STEPS,
            "teacher": teacher.identity,
            "teacher_checkpoint": str(tmp_path / "moved" if smooth else tmp_path),
        }
        artifact = distillation.save_artifact(tmp_path, 1, metadata, params, params)

    role = "cm-student" if artifact else "sft-teacher"
    args = [f"policy:ur5e-{role}", "--policy.checkpoint", str(artifact or tmp_path)]
    if smooth:
        args.extend(["--policy.postprocess", "liespline-dp-se3-smoothing"])
        with pytest.raises(ValueError, match="--policy.sft-backbone"):
            serve_policy.create_policy(tyro.cli(serve_policy.Args, args=args))
        args.extend(["--policy.sft-backbone", str(tmp_path)])
        teacher.norm_stats = {
            "actions": transforms.NormStats(mean=np.array([0.02, 0, 0, 0, 0, 0, 3.0]), std=np.ones(7)),
            "state": transforms.NormStats(mean=np.ones(7), std=np.ones(7) * 2),
        }
    policy = serve_policy.create_policy(tyro.cli(serve_policy.Args, args=args))
    state = np.array([0.4, 0.2, 0.3, 0.15, 0.2, -0.5, 4.0], dtype=np.float32)
    noise = np.asarray(jax.random.normal(jax.random.key(0), (10, 32)))
    result = policy.infer(
        {"observation/image": np.zeros((224, 224, 3), dtype=np.uint8), "observation/state": state},
        noise=noise,
    )
    assert policy.metadata["action_network_calls"] == calls
    assert policy.metadata["model_role"] == role
    assert policy.metadata["postprocess"] == ("liespline-dp-se3-smoothing" if smooth else "none")
    if smooth:
        response = msgpack_numpy.unpackb(msgpack_numpy.packb(result))
        raw = response["raw_actions"]
        np.testing.assert_allclose(raw[:, 0], state[0] + 0.02, atol=1e-6)
        np.testing.assert_allclose(raw[:, 6], 3.0, atol=1e-6)
        np.testing.assert_allclose(response["actions"], ur5e_liespline.smooth_chunk(state[:6], raw))
        assert response["policy_timing"]["liespline_ms"] > 0
        assert response["actions"][0, 0] < raw[0, 0]
        return
    assert "raw_actions" not in result
    np.testing.assert_allclose(result["actions"][:, :6], np.tile(state[:6], (10, 1)), atol=1e-6)
    np.testing.assert_allclose(result["actions"][:, 6], 0, atol=1e-6)


def test_single_sample_and_anchor_snapshot():
    from openpi.policies import ur5e_vap_policy

    calls = []
    state = np.array([0.2, 0.3, 0.1, 0.1, -0.5, 0.7, 4], np.float32)
    raw = np.tile(state, (10, 1))
    raw[:, 0] += np.linspace(0, 0.1, 10)
    noise = np.ones((10, 32))

    def infer(obs, *, noise):
        calls.append(noise)
        obs["observation/state"][:] = 0
        return {"actions": raw, "policy_timing": {"infer_ms": 1.0}}

    policy = ur5e_vap_policy.LieSplinePolicy(SimpleNamespace(metadata={}, infer=infer))
    with pytest.raises(ValueError, match="state"):
        policy.infer({"observation/state": np.full(7, np.nan)})
    result = policy.infer({"observation/state": state.copy()}, noise=noise)
    assert len(calls) == 1
    assert calls[0] is noise
    np.testing.assert_array_equal(result["raw_actions"], raw)
    np.testing.assert_array_equal(result["actions"], ur5e_liespline.smooth_chunk(state[:6], raw))


def test_legacy_cli():
    args = tyro.cli(
        serve_policy.Args,
        args=[
            "policy:ur5e-vap",
            "--policy.teacher-checkpoint",
            "sft",
            "--policy.method",
            "cm",
            "--policy.artifact",
            "cm",
            "--policy.liespline",
        ],
    )
    assert args.policy == serve_policy.Ur5eVap("sft", method="cm", artifact="cm", liespline=True)
