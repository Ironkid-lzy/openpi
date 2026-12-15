"""用模拟推理端验证 UR5e 客户端的坐标布局和无效动作拦截。"""

import numpy as np
import pytest

from examples.real_robot import ur5e_vap_client


class _MockPolicy:
    """记录请求并返回预设动作, 替代实际 WebSocket 服务。"""

    def __init__(self, actions):
        """保存测试希望服务端返回的动作块。"""
        self.actions = actions
        self.observation = None

    def infer(self, observation):
        """记录收到的观测以便断言, 并把动作块包装成策略响应。"""
        self.observation = observation
        return {"actions": self.actions}


def test_ur5e_client_preserves_absolute_tcp_and_gripper():
    """检查观测字段和绝对动作的顺序、单位接口及默认指令。"""
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    state = np.array([0.2, 0.3, 0.4, 1.0, 0.5, -0.5], dtype=np.float32)
    actions = np.full((10, 7), 0.25, dtype=np.float32)
    policy = _MockPolicy(actions)
    client = ur5e_vap_client.UR5eVapClient(policy)

    np.testing.assert_array_equal(client.predict_chunk(rgb, state, 5.0), actions)
    np.testing.assert_array_equal(policy.observation["observation/state"], [*state, 5.0])
    assert policy.observation["observation/image"] is rgb
    assert policy.observation["prompt"] == ur5e_vap_client.DEFAULT_PROMPT


@pytest.mark.parametrize("actions", [np.zeros((10, 6)), np.full((10, 7), np.nan)])
def test_ur5e_client_rejects_invalid_commands(actions):
    """检查尺寸错误或含 NaN 的动作块会被客户端拒绝。"""
    client = ur5e_vap_client.UR5eVapClient(_MockPolicy(actions))
    with pytest.raises(ValueError, match="invalid UR5e action"):
        client.predict_chunk(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros(6), 1.0)


def test_pair_single_request():
    raw = np.ones((10, 7), dtype=np.float32)
    smooth = raw.copy()
    smooth[1, 0] += 0.01
    calls = []

    class Service:
        def infer(self, obs):
            calls.append(obs)
            return {"actions": smooth, "raw_actions": raw, "policy_timing": {"liespline_ms": 7.0}}

    client = ur5e_vap_client.UR5eVapClient(Service())
    inputs = (np.zeros((2, 2, 3), np.uint8), np.zeros(6), 1.0)
    pair = client.predict_pair(*inputs)
    assert len(calls) == 1
    np.testing.assert_array_equal(pair.raw_actions, raw)
    np.testing.assert_array_equal(pair.actions, smooth)
    assert pair.liespline_ms == 7
    np.testing.assert_array_equal(client.predict_chunk(*inputs), smooth)
    smooth[0, 6] = 4
    with pytest.raises(ValueError, match="gripper"):
        client.predict_pair(*inputs)
    with pytest.raises(ValueError, match="liespline"):
        ur5e_vap_client.UR5eVapClient(_MockPolicy(raw)).predict_pair(*inputs)
