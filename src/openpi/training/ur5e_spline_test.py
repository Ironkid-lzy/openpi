"""Geometric parity and full spline CM training/serving on a tiny expert."""

# ruff: noqa: SLF001  # Compare directly with the independent SciPy primitives.
import json
import sys
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import msgpack_numpy
import pytest
from scipy.spatial.transform import Rotation
import tyro

from openpi import transforms
from openpi.models import model
from openpi.models import pi0
from openpi.policies import ur5e_liespline as ref
from openpi.policies import ur5e_single_camera_policy as camera
from openpi.policies import ur5e_vap_policy as vap
from openpi.shared import nnx_utils
from openpi.training import config
from openpi.training import ur5e_cm as cm
from openpi.training import ur5e_distillation as dist
from openpi.training import ur5e_spline as sp
from scripts import serve_policy
from scripts import train_ur5e_cm
from scripts import verify_ur5e_spline_cm


def test_geometry():
    axis = np.array([1, 2, -3]) / np.sqrt(14)
    controls = np.random.default_rng(4).normal(size=(4, 3, 6)) * 0.07
    controls[:, 0, 3:] = np.array([0.0, 1e-8, 0.5, np.pi - 1e-5])[:, None] * axis
    controls[0] = 0
    controls = jnp.asarray(controls, jnp.float32)
    p, phi = sp.decode(controls)
    for i, ctrl in enumerate(np.asarray(controls, dtype=float)):
        expected = ref._decode(np.concatenate((np.eye(4)[None], ref._exp(ctrl))))
        np.testing.assert_allclose(p[i], expected[:, :3, 3], atol=1e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(phi[i]).as_matrix(), expected[:, :3, :3], atol=2e-6)

    def total(x):
        return sum(a.sum() for a in sp.decode(x))

    grad = jax.jit(jax.grad(total))(controls)
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(sp.log(*sp.exp(controls)), controls, atol=1e-6)


class Tiny(nnx.Module):
    action_horizon = 10
    action_dim = 32
    predict_action_velocity = pi0.Pi0.predict_action_velocity

    def __init__(self):
        self.PaliGemma = nnx.Dict(llm=nnx.Dict(q_1=nnx.Dict(lora_a=nnx.Param(jnp.full((32,), 0.025)))))
        self.action_out_proj = nnx.Linear(32, 32, rngs=nnx.Rngs(0))

    def prepare_action_context(self, obs):
        return obs.state

    def action_features(self, context, x, t):
        return x * self.PaliGemma.llm.q_1.lora_a.value + t[:, None, None] + context[:, None]


@pytest.fixture
def teacher(tmp_path):
    tokenizer = SimpleNamespace(tokenize=lambda prompt, state: (np.array([1], np.int32), np.array([True])))
    data = config.DataConfig(
        use_quantile_norm=True,
        model_transforms=transforms.Group(
            inputs=[transforms.TokenizePrompt(tokenizer, discrete_state_input=True), transforms.PadStatesAndActions(32)]
        ),
        data_transforms=transforms.Group(inputs=[camera.Inputs()], outputs=[camera.Outputs()]),
    )
    cfg = SimpleNamespace(
        data=SimpleNamespace(create=lambda *_: data, episodes=(1,)), assets_dirs=None, model=None, policy_metadata={}
    )

    def stats(scale):
        return transforms.NormStats(
            mean=np.zeros(7), std=np.ones(7), q01=-scale * np.ones(7), q99=2 * scale * np.ones(7)
        )

    return dist.Teacher(
        Tiny(),
        cfg,
        {"actions": stats(0.04), "state": stats(1.0)},
        {"params_sha256": "a", "norm_stats_sha256": "b"},
        tmp_path,
    )


def test_anchor_and_mixed_target(teacher):
    geo = sp.Geometry.from_teacher(teacher)
    rng = np.random.default_rng(1)
    state = jnp.asarray(rng.normal(size=(2, 32)), jnp.float32)
    x = jnp.asarray(rng.normal(size=(2, 10, 32)), jnp.float32)
    slots = x[:, :3, :6]
    pred = geo.endpoint(state, slots, x[..., 6:])
    target = jax.jit(
        lambda: cm.endpoint_target(
            lambda a, t: a + t[:, None, None],
            x,
            jnp.array([1, 3]) / 32,
            jnp.array([0, 2]) / 32,
            project=lambda a, m: geo.project(state, a, m),
        )
    )()
    np.testing.assert_allclose(target[1], x[1] + 2 / 32)
    np.testing.assert_array_equal(target[0, :, 6:], x[0, :, 6:])
    np.testing.assert_array_equal(target[0, -1], x[0, -1])

    def physical(actions):
        data = transforms.Unnormalize(teacher.norm_stats, use_quantiles=True)(
            {"state": np.asarray(state[0]), "actions": np.asarray(actions[0])}
        )
        return data["state"][:6], camera.Outputs()(data)["actions"]

    tcp, raw = physical(x)
    np.testing.assert_allclose(physical(target)[1], ref.smooth_chunk(tcp, raw), atol=1e-6)
    expected = ref._decode(ref._poses(np.vstack((tcp, raw[:3, :6]))))
    np.testing.assert_allclose(ref._poses(physical(pred)[1][:, :6]), expected, atol=1e-6)
    np.testing.assert_array_equal(pred[..., 6:], x[..., 6:])


def test_cli_update_reload_service(teacher, tmp_path, monkeypatch):
    geo = sp.Geometry.from_teacher(teacher)
    obs = model.Observation(images={}, image_masks={}, state=jnp.zeros((2, 32)))
    x = jax.random.normal(jax.random.key(8), (2, 10, 32))
    monkeypatch.setattr(dist, "load_teacher", lambda path: teacher)
    monkeypatch.setattr(dist, "_training_batches", lambda *_: iter([(obs, x)] * 2))
    run = tmp_path / "run"
    # First microbatch contains both t=1 and t=1/32.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--method",
            "spline-cm",
            "--teacher-checkpoint",
            str(tmp_path),
            "--output-dir",
            str(run),
            "--max-updates",
            "2",
            "--effective-batch-size",
            "1",
            "--seed",
            "16",
        ],
    )
    saved = {}
    save = dist.save_artifact

    def capture(output_dir, step, manifest, params, ema):
        saved.update(online=params.to_pure_dict(), ema=ema.to_pure_dict())
        return save(output_dir, step, manifest, params, ema)

    monkeypatch.setattr(dist, "save_artifact", capture)
    train_ur5e_cm.main()
    path = run / "2"
    _, lora, _ = cm.split_backbone(teacher.model)
    initial = cm.spline_params(teacher.model, lora).to_pure_dict()
    online = dist.load_artifact(teacher, path, method="spline-cm")
    ema = dist.load_artifact(teacher, path, method="spline-cm", weights="ema")
    jax.tree.map(np.testing.assert_array_equal, saved, {"online": online, "ema": ema})
    for key in ("head", "lora"):
        assert any(
            np.any(a != b) for a, b in zip(jax.tree.leaves(initial[key]), jax.tree.leaves(ema[key]), strict=True)
        )
        assert any(
            np.any(a != b) for a, b in zip(jax.tree.leaves(initial[key]), jax.tree.leaves(online[key]), strict=True)
        )
        assert any(np.any(a != b) for a, b in zip(jax.tree.leaves(online[key]), jax.tree.leaves(ema[key]), strict=True))
    with pytest.raises(ValueError, match="artifact"):
        dist.load_artifact(teacher, path)
    with pytest.raises(ValueError, match="different teacher"):
        dist.load_artifact(
            SimpleNamespace(identity={**teacher.identity, "norm_stats_sha256": "c"}), path, method="spline-cm"
        )
    with pytest.raises(ValueError, match="structure"):
        cm.make_inference_model(teacher.model, online["lora"], geometry=geo)
    with pytest.raises(ValueError, match="postprocessing"):
        vap.create_policy(tmp_path, method="spline-cm", artifact=path, liespline=True)
    student = cm.make_inference_model(teacher.model, online, geometry=geo)
    calls = []
    original = Tiny.action_features

    def track(self, context, x, t):
        calls.append((x, t))
        return original(self, context, x, t)

    with monkeypatch.context() as patch:
        patch.setattr(Tiny, "action_features", track)
        first, second = student.sample_actions(jax.random.key(0), obs, noise=x, renoise=-x, return_both=True)
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0][1], np.ones(2))
    np.testing.assert_array_equal(calls[1][1], np.ones(2) * 0.5)
    np.testing.assert_allclose(calls[1][0], (first - x) * 0.5)
    again = nnx_utils.module_jit(student.sample_actions)(jax.random.key(1), obs, noise=x, renoise=-x)
    np.testing.assert_allclose(again, second, atol=2e-5)
    args = tyro.cli(
        serve_policy.Args,
        args=["policy:ur5e-spline-cm-student", "--policy.checkpoint", str(path), "--policy.weights", "ema"],
    )
    policy = serve_policy.create_policy(args)
    result = policy.infer(
        {
            "observation/image": np.zeros((224, 224, 3), np.uint8),
            "observation/state": np.zeros(7, np.float32),
            "prompt": "test",
        }
    )
    actions = msgpack_numpy.unpackb(msgpack_numpy.packb(result))["actions"]
    assert actions.shape == (10, 7)
    assert np.isfinite(actions).all()
    assert policy.metadata["model_role"] == "spline-cm-student"
    assert policy.metadata["postprocess"] == "none"
    assert policy.metadata["action_network_calls"] == 2
    assert policy.metadata["weights"] == "ema"
    monkeypatch.setattr(
        dist,
        "_training_batches",
        lambda *_: iter([(model.Observation(images={}, image_masks={}, state=obs.state[:1]), x[:1])]),
    )
    verify_ur5e_spline_cm.verify(teacher, path, 42)
    manifest = path / "manifest.json"
    original_manifest = manifest.read_text()
    data = json.loads(original_manifest)
    data["representation"]["stride"] = 3
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="representation"):
        dist.load_artifact(teacher, path, method="spline-cm")
    manifest.write_text(original_manifest)


def test_production_shapes(teacher):
    cfg = config.get_config(dist.TEACHER_CONFIG).model
    geometry = sp.Geometry.from_teacher(teacher)

    def check(key):
        backbone = cfg.create(key)
        graph, lora, frozen = cm.split_backbone(backbone)
        params = cm.spline_params(backbone, lora)
        obs = cfg.fake_obs()
        loss, grad = cm.make_loss_and_grad(graph, geometry=geometry)(
            params, (frozen, lora), params, key, obs, cfg.fake_act()
        )
        student = cm.make_inference_model(backbone, params.to_pure_dict(), geometry=geometry)
        return loss, grad["head"].to_pure_dict(), student.sample_actions(key, obs, return_both=True)

    loss, head, outputs = jax.eval_shape(check, jax.random.key(42))
    assert loss.shape == ()
    assert head["kernel"].shape == (1024, 6)
    assert head["pool"].shape == (3, 10)
    assert all(g.dtype == jnp.float32 for g in head.values())
    assert [x.shape for x in outputs] == [(1, 10, 32)] * 2
