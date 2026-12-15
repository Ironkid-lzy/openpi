"""UR5e independent windows. Poses are (translation, scalar-first unit quaternion)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from openpi.policies import ur5e_liespline as reference

# Solve for the two internal slots with the last slot fixed to the final command.
_LAST = np.eye(10)[-1:]
POOL = np.vstack((np.linalg.pinv(reference.DESIGN[:, 3:5]) @ (np.eye(10) - reference.CUMULATIVE[:, 2:] @ _LAST), _LAST))


def _mul(a, b):
    w, u = a[..., :1], a[..., 1:]
    v, z = b[..., :1], b[..., 1:]
    return jnp.concatenate((w * v - jnp.sum(u * z, axis=-1, keepdims=True), w * z + v * u + jnp.cross(u, z)), axis=-1)


def _inv(q):
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=jnp.float32)


def _rotate(q, x):
    v = q[..., 1:]
    return x + 2 * jnp.cross(v, q[..., :1] * x + jnp.cross(v, x))


def _square(x):
    return jnp.sum(x * x, axis=-1, keepdims=True)


def _quat(phi):
    # Keep inactive branches finite under reverse-mode AD, including at zero.
    r = _square(phi)
    theta = jnp.sqrt(jnp.maximum(r, 1e-12))
    w = jnp.where(r < 1e-6, 1 - r / 8, jnp.cos(theta / 2))
    k = jnp.where(r < 1e-6, 0.5 - r / 48, jnp.sin(theta / 2) / theta)
    return jnp.concatenate((w, k * phi), axis=-1)


def _rotvec(q):
    q = q / jnp.sqrt(_square(q))
    q = jnp.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    r = _square(v)
    n = jnp.sqrt(jnp.maximum(r, 1e-12))
    return v * jnp.where(r < 1e-6, 2 + r / 3, 2 * jnp.arctan2(n, q[..., :1]) / n)


def exp(xi):
    rho, phi = xi[..., :3], xi[..., 3:]
    r = _square(phi)
    theta = jnp.sqrt(jnp.maximum(r, 1e-4))
    a = 0.5 * jnp.sinc(theta / (2 * jnp.pi)) ** 2
    b = jnp.where(r < 0.01, 1 / 6 - r / 120 + r * r / 5040, (theta - jnp.sin(theta)) / theta**3)
    cross = jnp.cross(phi, rho)
    return rho + jnp.where(r < 1e-4, 0.5 - r / 24, a) * cross + b * jnp.cross(phi, cross), _quat(phi)


def log(p, q):
    phi = _rotvec(q)
    r = _square(phi)
    half = 0.5 * jnp.sqrt(jnp.maximum(r, 1e-4))
    c = jnp.where(r < 0.01, 1 / 12 + r / 720 + r * r / 30240, (1 - half / jnp.tan(half)) / (4 * half**2))
    cross = jnp.cross(phi, p)
    return jnp.concatenate((p - 0.5 * cross + c * jnp.cross(phi, cross), phi), axis=-1)


def decode(controls):
    """Q0 is identity in the anchor frame. Return all ten poses in that frame."""
    p, q = exp(controls.astype(jnp.float32))
    prev = _inv(q[:, :-1])
    delta = log(_rotate(prev, p[:, 1:] - p[:, :-1]), _mul(prev, q[:, 1:]))
    increments = jnp.concatenate((log(p[:, :1], q[:, :1]), delta), axis=1)
    factors, rotations = exp(jnp.asarray(reference.CUMULATIVE, jnp.float32)[..., None] * increments[:, None])
    pos, rot = factors[:, :, 0], rotations[:, :, 0]
    for i in (1, 2):
        pos = pos + _rotate(rot, factors[:, :, i])
        rot = _mul(rot, rotations[:, :, i])
    return pos, _rotvec(rot)


def _fit(state, relative, terminal):
    """CPU reference solver only for stopped terminal targets, never in deployment."""
    result = np.array(relative, dtype=np.float64)
    for i in np.flatnonzero(terminal):
        tcp = np.asarray(state[i], np.float64)
        anchor = Rotation.from_rotvec(tcp[3:])
        actions = np.zeros((10, 7))
        actions[:, :3] = tcp[:3] + result[i, :, :3]
        actions[:, 3:6] = (Rotation.from_rotvec(result[i, :, 3:]) * anchor).as_rotvec()
        fitted = reference.smooth_chunk(tcp, actions)
        result[i, :, :3] = fitted[:, :3] - tcp[:3]
        result[i, :, 3:] = (Rotation.from_rotvec(fitted[:, 3:6]) * anchor.inv()).as_rotvec()
    return result.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class Geometry:
    # Immutable tuples keep the NNX graph hashable.
    state: tuple
    actions: tuple

    @classmethod
    def from_teacher(cls, teacher):
        config = teacher.config.data.create(teacher.config.assets_dirs, teacher.config.model)

        if not config.use_quantile_norm:
            raise ValueError("UR5e spline CM requires teacher quantiles")

        def affine(key):
            stats = teacher.norm_stats[key]
            low, high = stats.q01, stats.q99
            if low is None or high is None or low.shape != high.shape or np.any(high < low):
                raise ValueError(f"Invalid {key} quantiles")
            scale = (high - low + 1e-6) / 2
            center = low + scale
            values = np.asarray([center, scale], np.float32)
            if values.ndim != 2 or values.shape[1] < 7 or not np.isfinite(values).all() or np.any(values[1] <= 0):
                raise ValueError(f"Invalid {key} statistics")
            return tuple(map(tuple, values[:, :6]))

        return cls(affine("state"), affine("actions"))

    def endpoint(self, state, slots, auxiliary, *, mass=1.0):
        # Translation of the anchor cancels in p_i - p_o. Both base-frame
        # displacement and left-relative rotvec rotate by R_o^T into local axes.
        offset, scale = jnp.asarray(self.actions)
        center, std = jnp.asarray(self.state)
        anchor = _quat((state[:, :6] * std + center)[:, None, 3:])
        # Pooling weights need not sum to one (the omitted anchor is zero
        # in physical coordinates). Apply the same weights to the offset.
        pose = slots * scale + mass * offset
        local = log(_rotate(_inv(anchor), pose[..., :3]), _quat(_rotate(_inv(anchor), pose[..., 3:])))
        p, phi = decode(local)
        relative = jnp.concatenate((_rotate(anchor, p), _rotate(anchor, phi)), axis=-1)
        return jnp.concatenate(((relative - offset) / scale, auxiliary), axis=-1)

    def project(self, state, x, terminal):
        offset, scale = jnp.asarray(self.actions)
        center, std = jnp.asarray(self.state)
        relative = x[..., :6] * scale + offset
        fit = jax.pure_callback(
            _fit, jax.ShapeDtypeStruct(relative.shape, jnp.float32), state[:, :6] * std + center, relative, terminal
        )
        return x.at[:, :-1, :6].set((fit[:, :-1] - offset) / scale)
