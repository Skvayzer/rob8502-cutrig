"""Rigid transforms, point-set registration and surface fits. Pure numpy/scipy, no hardware.

Conventions
-----------
- ``T_A_B`` is a 4x4 homogeneous transform that maps coordinates in frame B into frame A:
  ``p_A = T_A_B @ p_B`` (same notation as the course: ``ᴬT_B``).
- Points are (N, 3) arrays in metres.
- Frames used in the project: W (testbed/sponge, = SOFA world), C (left stereo camera),
  B<i> (base of arm i), E (tool frame reported by the arm, origin at the instrument tip).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def make_T(R: np.ndarray | None = None, t: np.ndarray | None = None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t, float).ravel()
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Transform (N,3) or (3,) points."""
    p = np.asarray(p, float)
    return p @ T[:3, :3].T + T[:3, 3]


def T_from_vec(x: np.ndarray) -> np.ndarray:
    """[rotvec(3), t(3)] -> 4x4."""
    return make_T(Rotation.from_rotvec(x[:3]).as_matrix(), x[3:6])


def vec_from_T(T: np.ndarray) -> np.ndarray:
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def T_error(T_est: np.ndarray, T_true: np.ndarray) -> tuple[float, float]:
    """(translation error [m], rotation error [deg]) between two transforms."""
    d = inv_T(T_true) @ T_est
    return float(np.linalg.norm(d[:3, 3])), rot_angle_deg(d[:3, :3])


def kabsch(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Least-squares rigid transform T with dst ≈ T @ src (Kabsch/Umeyama without scale)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 3 or src.shape != dst.shape:
        raise ValueError(f"kabsch needs >=3 matched points, got {src.shape} vs {dst.shape}")
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    cs, cd = w @ src, w @ dst
    H = (src - cs).T @ ((dst - cd) * w[:, None])
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return make_T(R, cd - R @ cs)


@dataclass(frozen=True)
class FitStats:
    rms: float          # [m]
    max: float          # [m]
    n: int
    n_outliers: int

    def to_json(self) -> dict:
        return {"rms_mm": self.rms * 1e3, "max_mm": self.max * 1e3, "n": self.n, "n_outliers": self.n_outliers}


def robust_kabsch(src: np.ndarray, dst: np.ndarray, thresh: float = 0.003,
                  iters: int = 3) -> tuple[np.ndarray, np.ndarray, FitStats]:
    """Kabsch with iterative outlier rejection: drop pairs whose residual > max(thresh, 3*MAD-sigma).

    Returns (T, inlier mask, stats on inliers).
    """
    mask = np.ones(len(src), bool)
    T = kabsch(src, dst)
    for _ in range(iters):
        r = np.linalg.norm(apply_T(T, src) - dst, axis=1)
        sigma = 1.4826 * np.median(np.abs(r[mask] - np.median(r[mask])))
        new = r < max(thresh, np.median(r[mask]) + 3 * sigma)
        if new.sum() < 3 or np.array_equal(new, mask):
            break
        mask = new
        T = kabsch(src[mask], dst[mask])
    r = np.linalg.norm(apply_T(T, src[mask]) - dst[mask], axis=1)
    return T, mask, FitStats(float(np.sqrt(np.mean(r ** 2))), float(r.max()), int(mask.sum()), int((~mask).sum()))


def fit_hand_eye_points(T_B_E: np.ndarray, p_W: np.ndarray, T_W_B0: np.ndarray | None = None,
                        offset0: np.ndarray | None = None, fit_offset: bool = True,
                        loss_scale: float = 0.002) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-point hand-eye registration (lecture 8 chain, eye-to-hand form).

    A point fixed on the tool at unknown offset ``o`` in the tool frame E is observed in W:
        p_W[k] ≈ T_W_B @ T_B_E[k] @ o
    Solves for T_W_B (6 dof) and o (3 dof) with a robust (soft-L1) loss. ``T_B_E`` is (N,4,4).
    Returns (T_W_B, o, residuals (N,3)).
    """
    T_B_E = np.asarray(T_B_E, float)
    o0 = np.zeros(3) if offset0 is None else np.asarray(offset0, float)
    if T_W_B0 is None:
        T_W_B0 = kabsch(apply_T_batch(T_B_E, o0), p_W)

    def unpack(x):
        return T_from_vec(x[:6]), (x[6:9] if fit_offset else o0)

    def resid(x):
        T, o = unpack(x)
        return (apply_T(T, apply_T_batch(T_B_E, o)) - p_W).ravel()

    x0 = np.r_[vec_from_T(T_W_B0), o0] if fit_offset else vec_from_T(T_W_B0)
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=loss_scale, x_scale="jac")
    T, o = unpack(sol.x)
    return T, o, resid(sol.x).reshape(-1, 3)


def apply_T_batch(Ts: np.ndarray, o: np.ndarray) -> np.ndarray:
    """Apply each of (N,4,4) transforms to the same point o -> (N,3)."""
    return np.einsum("nij,j->ni", Ts[:, :3, :3], o) + Ts[:, :3, 3]


# ---------------------------------------------------------------- surfaces
@dataclass(frozen=True)
class Plane:
    """z = a + b x + c y in some frame (the sponge top in W)."""
    a: float
    b: float
    c: float

    def z(self, x, y):
        return self.a + self.b * np.asarray(x) + self.c * np.asarray(y)

    def normal(self) -> np.ndarray:
        n = np.array([-self.b, -self.c, 1.0])
        return n / np.linalg.norm(n)

    def height_of(self, p: np.ndarray) -> np.ndarray:
        """Signed distance of points above the plane, along its normal [m]."""
        p = np.atleast_2d(p)
        return (p[:, 2] - self.z(p[:, 0], p[:, 1])) * self.normal()[2]

    def shifted(self, dz: float) -> Plane:
        return Plane(self.a + dz, self.b, self.c)

    def to_json(self) -> dict:
        return {"a": self.a, "b": self.b, "c": self.c}

    @staticmethod
    def from_json(d: dict) -> Plane:
        return Plane(float(d["a"]), float(d["b"]), float(d["c"]))


def fit_plane(p: np.ndarray, weights: np.ndarray | None = None, trim: float = 3.0,
              keep: np.ndarray | None = None) -> tuple[Plane, np.ndarray]:
    """Robust z=a+bx+cy fit: weighted LSQ, drop points beyond `trim` robust sigmas, refit.

    ``keep`` marks points that are never trimmed. Returns (plane, inlier mask); the plane is
    always the fit on exactly the returned mask.
    """
    p = np.asarray(p, float)
    if len(p) < 3:
        raise ValueError("fit_plane needs >= 3 points")
    w = np.ones(len(p)) if weights is None else np.asarray(weights, float)
    keep = np.zeros(len(p), bool) if keep is None else np.asarray(keep, bool)
    A = np.c_[np.ones(len(p)), p[:, 0], p[:, 1]]

    def solve(m):
        sw = np.sqrt(w[m])
        return np.linalg.lstsq(A[m] * sw[:, None], p[m, 2] * sw, rcond=None)[0]

    mask = np.ones(len(p), bool)
    coef = solve(mask)
    for _ in range(5):
        r = p[:, 2] - A @ coef
        sigma = max(1.4826 * np.median(np.abs(r[mask])), 1e-5)
        new = (np.abs(r) < trim * sigma) | keep
        if new.sum() < 3 or np.array_equal(new, mask):
            break
        mask = new
        coef = solve(mask)
    return Plane(*map(float, coef)), mask


def project_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Progress s in [0, L] along segment a->b in the xy-plane and the signed lateral error (xy).

    Lateral error is positive to the left of the direction a->b.
    """
    d = (b - a)[:2]
    L = float(np.linalg.norm(d))
    u = d / L
    n = np.array([-u[1], u[0]])
    v = (np.asarray(p) - a)[:2]
    return float(np.clip(v @ u, 0.0, L)), float(v @ n)
