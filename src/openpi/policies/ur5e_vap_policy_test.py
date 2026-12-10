"""用小型动作模型验证 Euler 和 CM 的加载、采样和 UR5e 动作还原。"""

from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi import transforms
from openpi.models import pi0
from openpi.policies import ur5e_single_camera_policy
from openpi.policies import ur5e_vap_policy
from openpi.training import config
from openpi.training import ur5e_cm
from openpi.training import ur5e_distillation as distillation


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


@pytest.mark.parametrize(("method", "calls"), [("euler", 8), ("cm", 2)])
def test_policy_load_and_absolute_actions(method, calls, tmp_path, monkeypatch):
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
    monkeypatch.setattr(distillation, "load_teacher", lambda _: teacher)
    artifact = None
    if method == "cm":
        _, params, _ = ur5e_cm.split_backbone(backbone)
        metadata = {
            "version": distillation.ARTIFACT_VERSION,
            "method": method,
            "teacher_steps": distillation.TEACHER_STEPS,
            "teacher": teacher.identity,
        }
        artifact = distillation.save_artifact(tmp_path, 1, metadata, params, params)

    policy = ur5e_vap_policy.create_policy(tmp_path, method=method, artifact=artifact)
    state = np.array([0.4, 0.2, 0.3, 0.15, 0.2, -0.5, 4.0], dtype=np.float32)
    noise = np.asarray(jax.random.normal(jax.random.key(0), (10, 32)))
    result = policy.infer(
        {"observation/image": np.zeros((224, 224, 3), dtype=np.uint8), "observation/state": state},
        noise=noise,
    )
    np.testing.assert_allclose(result["actions"][:, :6], np.tile(state[:6], (10, 1)), atol=1e-6)
    np.testing.assert_allclose(result["actions"][:, 6], 0, atol=1e-6)
    assert policy.metadata["action_network_calls"] == calls
