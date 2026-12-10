"""Calibration of the real cutting rig: camera, arms, sponge surface, force sensing.

Same structure as the Team07 rig calibration (views + sweep + surface -> one map, warnings
instead of refusals), but the camera is a calibrated STEREO pair and there are no fiducials:
the camera is located from the sponge itself (known size, sponge_pose.py) and the tool marker
is triangulated to 3D, so every registration is a 3D fit instead of PnP.

Chain (course notation, ``ᴬT_B`` = ``T_A_B``):

    p_W = T_W_C · p_C                       camera   <- sponge top plane + outline     (sponge_pose)
    p_W = T_W_B · T_B_E(q) · o              arm i    <- tool marker in stereo over a sweep
                                                        (+ optional tip touches)      (solve_arm)
    z_W = a + b x + c y                     sponge   <- stereo surface points +
                                                        force-detected contacts       (solve_surface)
    F   = Σ g_i (raw_i - o_i)               force    <- tare + known weights          (fit_force_channels)
    F   = k · d^n                           foam     <- indentation presses           (fit_stiffness)
    δ   = c · F                             tool     <- FK vs stereo tip under load   (fit_compliance)

Results are stored in one JSON (``RigCalibration``), default ``config/rig_calibration.json``.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .geometry import (
    Plane,
    T_from_vec,
    apply_T,
    apply_T_batch,
    fit_plane,
    inv_T,
    kabsch,
    robust_kabsch,
    vec_from_T,
)

VERSION = 1
# Acceptance thresholds (OK below the first value, FAIL above the second).
CAMERA_OUTLINE_PX = (1.0, 2.5)     # sponge outline fit residual
ARM_RMS_MM = (1.5, 4.0)
ARM_TOUCH_MM = (1.0, 2.5)          # residual of the corner-touch fit
SURFACE_RMS_MM = (1.0, 3.0)


class CalibrationError(ValueError):
    """Raised only when nothing can be computed from the data."""


def grade(value: float, limits: tuple[float, float]) -> str:
    return "OK" if value < limits[0] else ("FAIL" if value > limits[1] else "WARN")


# ------------------------------------------------------------------ arm
@dataclass(frozen=True)
class ArmObservation:
    """One arm pose and a point on the tool observed in W.

    kind = "marker": the stereo-tracked tool marker (unknown offset o in the tool frame E);
    kind = "touch":  the instrument tip held on a known point in W (offset = tip = 0), optional.
    """
    T_B_E: np.ndarray        # 4x4 tool pose from the arm's forward kinematics
    p_W: np.ndarray          # (3,)
    kind: str = "marker"
    sigma: float = 0.001     # measurement std [m]


@dataclass
class ArmCalibration:
    T_W_B: np.ndarray
    marker_offset_E: np.ndarray                  # tool-marker position in the tool frame E [m]
    correction: np.ndarray | None = None         # (4,3) affine residual model in W, or None
    stats: dict = field(default_factory=dict)

    def tip_W(self, T_B_E: np.ndarray, point_E: np.ndarray | None = None) -> np.ndarray:
        """World position of a tool point (default the tip) for an FK pose, with correction."""
        o = np.zeros(3) if point_E is None else point_E
        p = apply_T(self.T_W_B, apply_T(T_B_E, o))
        return p + self.correct(p)

    def correct(self, p_W: np.ndarray) -> np.ndarray:
        if self.correction is None:
            return np.zeros_like(np.asarray(p_W, float))
        p = np.atleast_2d(p_W)
        d = np.c_[p, np.ones(len(p))] @ self.correction
        return d.reshape(np.shape(p_W))

    def world_to_base(self, p_W: np.ndarray) -> np.ndarray:
        """Command point in W -> point in the arm base frame, compensating the residual model."""
        p_W = np.asarray(p_W, float)
        return apply_T(inv_T(self.T_W_B), p_W - self.correct(p_W))

    def to_json(self) -> dict:
        return {"T_W_B": self.T_W_B.tolist(), "marker_offset_E": self.marker_offset_E.tolist(),
                "correction": None if self.correction is None else self.correction.tolist(),
                "stats": self.stats}

    @staticmethod
    def from_json(d: dict) -> ArmCalibration:
        c = d.get("correction")
        return ArmCalibration(np.array(d["T_W_B"]), np.array(d["marker_offset_E"]),
                              None if c is None else np.array(c), d.get("stats", {}))


def _arm_residuals(x, Ts, pW, is_marker, sig):
    T_W_B = T_from_vec(x[:6])
    o = x[6:9]
    pts = np.where(is_marker[:, None], apply_T_batch(Ts, o), Ts[:, :3, 3])
    return ((apply_T(T_W_B, pts) - pW) / sig[:, None]).ravel()


def solve_arm(obs: list[ArmObservation], T_W_B0: np.ndarray | None = None,
              fit_correction: bool = True) -> ArmCalibration:
    """Joint robust LSQ for T_W_B and the tool-marker offset from marker + touch observations.

    Initial guess: Kabsch on the tool origins (offset 0). If ``fit_correction``, an affine
    residual model p_err = [p 1] A is fitted (systematic FK error, plain least squares) and kept only if it lowers
    the leave-one-out error by > 20 %.
    """
    if len(obs) < 4:
        raise CalibrationError(f"arm: need >= 4 observations, got {len(obs)}")
    Ts = np.array([o.T_B_E for o in obs])
    pW = np.array([o.p_W for o in obs])
    is_marker = np.array([o.kind == "marker" for o in obs])
    sig = np.array([o.sigma for o in obs])
    warnings, notes = [], []
    if T_W_B0 is None:
        T_W_B0, _, _ = robust_kabsch(Ts[:, :3, 3], pW, thresh=0.02)
    x0 = np.r_[vec_from_T(T_W_B0), np.zeros(3)]
    if not is_marker.any():
        x0 = x0[:6]
    fun = (lambda x: _arm_residuals(np.r_[x, np.zeros(3)], Ts, pW, is_marker, sig)) if not is_marker.any() \
        else (lambda x: _arm_residuals(x, Ts, pW, is_marker, sig))
    sol = least_squares(fun, x0, loss="soft_l1", f_scale=2.0, x_scale="jac")
    x = np.r_[sol.x, np.zeros(3)] if len(sol.x) == 6 else sol.x
    r = (_arm_residuals(x, Ts, pW, is_marker, sig).reshape(-1, 3)) * sig[:, None]
    rn = np.linalg.norm(r, axis=1)
    inl = rn < max(0.004, 4 * np.median(rn))
    if (~inl).any():
        warnings.append(f"{int((~inl).sum())} arm observations rejected as outliers (> {1e3 * rn[~inl].min():.1f} mm)")
        sol = least_squares(lambda x: _arm_residuals(x, Ts[inl], pW[inl], is_marker[inl], sig[inl]),
                            x, loss="soft_l1", f_scale=2.0, x_scale="jac")
        x = sol.x
    cal = ArmCalibration(T_from_vec(x[:6]), x[6:9].copy())
    if is_marker.any() and np.ptp(Ts[is_marker][:, :3, :3].reshape(-1, 9), axis=0).max() < 0.05:
        warnings.append("tool orientation barely varied: marker offset along the shaft is poorly observed")

    # observed points in W predicted by the rigid model
    pts = np.where(is_marker[:, None], apply_T_batch(Ts, cal.marker_offset_E), Ts[:, :3, 3])
    pred = apply_T(cal.T_W_B, pts)
    res = pW - pred
    rigid_rms = float(np.sqrt(np.mean(np.sum(res[inl] ** 2, axis=1))))
    if fit_correction and inl.sum() >= 12:
        loo_rigid, loo_aff = _loo_affine(pred[inl], res[inl])
        if loo_aff < 0.8 * loo_rigid:
            A = np.c_[pred[inl], np.ones(inl.sum())]
            cal.correction = np.linalg.lstsq(A, res[inl], rcond=None)[0]
        else:
            notes.append(f"affine FK correction not kept (LOO {1e3 * loo_aff:.2f} vs rigid {1e3 * loo_rigid:.2f} mm)")
    final = pW - (pred + cal.correct(pred))
    rms = float(np.sqrt(np.mean(np.sum(final[inl] ** 2, axis=1))))
    cal.stats = {"n": len(obs), "n_marker": int(is_marker.sum()), "n_touch": int((~is_marker).sum()),
                 "n_outliers": int((~inl).sum()), "rigid_rms_mm": 1e3 * rigid_rms, "rms_mm": 1e3 * rms,
                 "max_mm": 1e3 * float(np.linalg.norm(final[inl], axis=1).max()),
                 "touch_rms_mm": 1e3 * float(np.sqrt(np.mean(np.sum(final[inl & ~is_marker] ** 2, axis=1))))
                 if (inl & ~is_marker).any() else None,
                 "corrected": cal.correction is not None, "status": grade(1e3 * rms, ARM_RMS_MM),
                 "warnings": warnings, "notes": notes}
    return cal


def solve_arm_touch(touches: list[ArmObservation], markers: list[ArmObservation | None] | None = None,
                    labels: list[str] | None = None, corners_W: np.ndarray | None = None) -> ArmCalibration:
    """Arm registration from tool-tip touches on known points (the sponge top corners).

    A touch pairs the FK tip p_B (``measured_cp`` of a tip-frame tool) with the known point p_W:
    T_W_B is the rigid least-squares fit (Kabsch) of >= 3 non-collinear pairs, so commands in W
    go to the arm through ``world_to_base`` (the arm's own IK does the rest). No arm motion and
    no orientation variety are needed.
    Marker offset (for the stereo tip feedback): the sticker seen at a touch gives
    o_E = R_W_E^T (m_W - p_W) with R_W_E = R_W_B R_B_E; median over the touches.
    Checks: fit residuals, pairwise distances vs the known ones, touch order (best permutation),
    and, where the sticker was seen, that it lies nearest to the touched corner: a rectangle fits
    just as well rotated by 180 deg, only the camera tells the corners apart.
    """
    n = len(touches)
    labels = labels or [f"touch {k + 1}" for k in range(n)]
    markers = list(markers) if markers is not None else [None] * n
    if n < 3:
        raise CalibrationError(f"arm touch registration: need >= 3 touches, got {n}")
    Ts = np.array([o.T_B_E for o in touches])
    pB, pW = Ts[:, :3, 3], np.array([o.p_W for o in touches])
    if np.linalg.svd(pW - pW.mean(0), compute_uv=False)[1] < 0.01:
        raise CalibrationError("touch points are (nearly) collinear: the rotation is not determined")
    warnings, notes, fail = [], [], False
    T = kabsch(pB, pW)
    res = np.linalg.norm(apply_T(T, pB) - pW, axis=1)
    rms = float(np.sqrt(np.mean(res ** 2)))
    iu = np.triu_indices(n, 1)
    dB = np.linalg.norm(pB[:, None] - pB[None], axis=2)[iu]
    dW = np.linalg.norm(pW[:, None] - pW[None], axis=2)[iu]
    side_err = float(np.abs(dB - dW).max())
    order = "ok"
    if n <= 6 and rms > 1e-3 * ARM_TOUCH_MM[0]:
        from itertools import permutations
        best = min(permutations(range(n)), key=lambda q: np.sqrt(np.mean(np.sum(
            (apply_T(kabsch(pB, pW[list(q)]), pB) - pW[list(q)]) ** 2, axis=1))))
        q = list(best)
        rms_q = float(np.sqrt(np.mean(np.sum((apply_T(kabsch(pB, pW[q]), pB) - pW[q]) ** 2, axis=1))))
        if q != list(range(n)) and rms_q < 0.5 * rms:
            order = "the touches fit as " + ", ".join(f"{labels[k]}->{labels[j]}" for k, j in enumerate(q) if k != j)
            warnings.append(f"touch order looks wrong: {order} (fit {1e3 * rms_q:.1f} vs {1e3 * rms:.1f} mm)")
            fail = True
    # marker offset + camera check of the touched corners
    offs, corner_check = [], []
    for k, m in enumerate(markers):
        if m is None:
            corner_check.append(f"{labels[k]}: sticker not seen")
            continue
        R_W_E = T[:3, :3] @ Ts[k][:3, :3]
        offs.append(R_W_E.T @ (np.asarray(m.p_W) - pW[k]))
        if corners_W is not None:
            C = np.asarray(corners_W)
            is_corner = np.where(np.linalg.norm(C - pW[k], axis=1) < 1e-6)[0]
            if len(is_corner):
                j = int(np.argmin(np.linalg.norm(C[:, :2] - np.asarray(m.p_W)[:2], axis=1)))
                if j != is_corner[0]:
                    corner_check.append(f"{labels[k]}: sticker seen nearest corner {j + 1}")
                    warnings.append(f"{labels[k]}: the camera sees the sticker nearest corner {j + 1}: wrong corner "
                                    "touched, or the camera calibration is turned by 180 deg (check camera_dir_W)")
                    fail = True
                else:
                    corner_check.append(f"{labels[k]}: ok")
    if offs:
        offs = np.array(offs)
        offset = np.median(offs, axis=0)
        spread = float(np.linalg.norm(offs - offset, axis=1).max())
        if spread > 0.002:
            warnings.append(f"marker offset differs by {1e3 * spread:.1f} mm between touches (sticker loose? "
                            "partly hidden?): vision feedback less reliable")
    else:
        offset, spread = np.zeros(3), None
        warnings.append("tool sticker never seen at the touches: corners not verified by the camera and no marker "
                        "offset (cut with --no-vision, check the hover test carefully)")
    if side_err > 0.003:
        notes.append(f"distances between touched points differ from the known ones by up to {1e3 * side_err:.1f} mm")
    status = "FAIL" if fail else grade(1e3 * rms, ARM_TOUCH_MM)
    if status == "OK" and not len(offs):
        status = "WARN"
    cal = ArmCalibration(T, offset)
    cal.stats = {"method": "touch", "n": n, "n_touch": n, "n_marker": len(offs), "rms_mm": 1e3 * rms,
                 "touch_rms_mm": 1e3 * rms, "max_mm": 1e3 * float(res.max()), "side_err_mm": 1e3 * side_err,
                 "residual_mm": {labels[k]: 1e3 * float(res[k]) for k in range(n)},
                 "marker_spread_mm": None if spread is None else 1e3 * spread, "order_check": order,
                 "corner_check": corner_check, "corrected": False, "status": status,
                 "warnings": warnings, "notes": notes}
    return cal


def _loo_affine(p: np.ndarray, res: np.ndarray) -> tuple[float, float]:
    """Leave-one-out RMS of: no correction vs affine correction of residuals."""
    A = np.c_[p, np.ones(len(p))]
    errs = []
    for k in range(len(p)):
        m = np.arange(len(p)) != k
        coef = np.linalg.lstsq(A[m], res[m], rcond=None)[0]
        errs.append(res[k] - A[k] @ coef)
    return (float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))),
            float(np.sqrt(np.mean(np.sum(np.array(errs) ** 2, axis=1)))))


# ------------------------------------------------------------------ surface / force / foam
def solve_surface(stereo_W: np.ndarray | None, contacts_W: np.ndarray | None,
                  contact_indent: float = 0.0) -> tuple[Plane, dict]:
    """Sponge top plane in W from stereo surface points and force-detected contact points.

    Contact points are where the tip first exceeded the contact threshold, i.e. already
    ``contact_indent`` below the free surface; they are lifted by that before the fit.
    The two groups get equal total weight (a few contacts must not drown in thousands of
    stereo points), contacts are never trimmed as outliers, and with >= 3 contacts the
    plane height is finally set by the contacts (stereo then only contributes the tilt).
    """
    parts, w, keep = [], [], []
    n_s = 0 if stereo_W is None else len(stereo_W)
    n_c = 0 if contacts_W is None else len(contacts_W)
    if n_s:
        parts.append(np.asarray(stereo_W))
        w.append(np.full(n_s, 1.0 / n_s))
        keep.append(np.zeros(n_s, bool))
    if n_c:
        c = np.asarray(contacts_W) + [0, 0, contact_indent]
        parts.append(c)
        w.append(np.full(n_c, 1.0 / n_c))
        keep.append(np.ones(n_c, bool))
    if not parts:
        raise CalibrationError("surface: no stereo points and no contacts")
    p, wt = np.concatenate(parts), np.concatenate(w)
    plane, mask = fit_plane(p, wt, keep=np.concatenate(keep))
    if n_c >= 3 and n_s:
        dz = float(np.mean(c[:, 2] - plane.z(c[:, 0], c[:, 1])))
        plane = plane.shifted(dz)
    r = p[mask, 2] - plane.z(p[mask, 0], p[mask, 1])
    rms = float(np.sqrt(np.mean(r ** 2)))
    stats = {"n_stereo": 0 if stereo_W is None else len(stereo_W),
             "n_contacts": 0 if contacts_W is None else len(contacts_W),
             "n_outliers": int((~mask).sum()), "rms_mm": 1e3 * rms,
             "tilt_deg": float(np.degrees(np.arccos(plane.normal()[2]))),
             "status": grade(1e3 * rms, SURFACE_RMS_MM)}
    if n_c and n_s:
        s_pts = np.asarray(stereo_W)
        stats["stereo_vs_plane_mm"] = 1e3 * float(np.median(s_pts[:, 2] - plane.z(s_pts[:, 0], s_pts[:, 1])))
    return plane, stats


@dataclass
class ForceCalibration:
    """Load-cell channels -> total vertical force on the sponge, plus the foam model.

    ``fz(raw) = Σ g_i (raw_i - o_i)``; positive = pushing down on the sponge.
    """
    offsets: np.ndarray
    gains: np.ndarray
    stiffness_k: float = 400.0       # F = k d^n  [N/m^n]
    stiffness_n: float = 1.2
    compliance: dict = field(default_factory=dict)   # arm name -> tip deflection per N [m/N]
    stats: dict = field(default_factory=dict)

    def fz(self, raw: np.ndarray) -> float:
        return float(np.dot(self.gains, np.asarray(raw, float) - self.offsets))

    def cop(self, raw: np.ndarray, cell_xy: np.ndarray) -> np.ndarray:
        """Centre of pressure in W xy from per-cell forces and cell positions (8,2)."""
        f = self.gains * (np.asarray(raw, float) - self.offsets)
        return (f @ cell_xy) / max(f.sum(), 1e-6)

    def indentation(self, force: float) -> float:
        """Foam indentation [m] that produces `force` [N] (inverse of the fitted curve)."""
        return float((max(force, 0.0) / self.stiffness_k) ** (1.0 / self.stiffness_n))

    def force_at(self, depth: float) -> float:
        return float(self.stiffness_k * max(depth, 0.0) ** self.stiffness_n)

    def to_json(self) -> dict:
        return {"offsets": self.offsets.tolist(), "gains": self.gains.tolist(), "stiffness_k": self.stiffness_k,
                "stiffness_n": self.stiffness_n, "compliance": self.compliance, "stats": self.stats}

    @staticmethod
    def from_json(d: dict) -> ForceCalibration:
        return ForceCalibration(np.array(d["offsets"]), np.array(d["gains"]), d["stiffness_k"], d["stiffness_n"],
                                d.get("compliance", {}), d.get("stats", {}))


def fit_force_channels(tare: np.ndarray, loads: list[tuple[np.ndarray, float]],
                       ridge: float = 1e-2) -> ForceCalibration:
    """Offsets from unloaded samples (N,C); gains from known loads [(raw (C,), weight N)].

    Gains are a ridge fit pulled toward the mean single gain, so that a few loads placed at
    different spots are enough (one load -> equal gains).
    """
    tare = np.atleast_2d(tare)
    off = tare.mean(axis=0)
    C = tare.shape[1]
    if not loads:
        return ForceCalibration(off, np.ones(C), stats={"noise_N": tare.std(axis=0).tolist(), "gains": "unit"})
    X = np.array([r - off for r, _ in loads])
    y = np.array([w for _, w in loads])
    g0 = y.sum() / X.sum()
    lam = ridge * np.trace(X.T @ X) / C
    g = np.linalg.solve(X.T @ X + lam * np.eye(C), X.T @ y + lam * g0 * np.ones(C))
    res = X @ g - y
    return ForceCalibration(off, g, stats={"noise_N": tare.std(axis=0).tolist(),
                                           "load_rms_N": float(np.sqrt(np.mean(res ** 2))), "n_loads": len(loads)})


def fit_stiffness(depth: np.ndarray, force: np.ndarray, f_contact: float = 0.0,
                  min_force: float = 0.05) -> tuple[float, float, float]:
    """Fit F = k (d + d0)^n to press data. Returns (k, n, rms [N]).

    ``depth`` is measured from the point where the contact threshold ``f_contact`` was crossed,
    so the foam was already indented by d0 = (f_contact / k)^(1/n) there; d0 is kept consistent
    with (k, n) inside the fit.
    """
    d, f = np.asarray(depth, float), np.asarray(force, float)
    m = (d > -1e-4) & (f > max(min_force, f_contact))
    if m.sum() < 3:
        raise CalibrationError("stiffness: need >= 3 loaded samples")
    dm = np.clip(d[m], 1e-5, None)
    n0, logk0 = np.polyfit(np.log(dm), np.log(f[m]), 1)

    def resid(x):
        k, n = x
        d0 = (f_contact / k) ** (1.0 / n) if f_contact > 0 else 0.0
        return k * np.clip(d[m] + d0, 0, None) ** n - f[m]

    sol = least_squares(resid, [np.exp(logk0), np.clip(n0, 0.6, 2.9)], bounds=([1e-3, 0.5], [np.inf, 3.0]),
                        x_scale="jac")
    k, n = sol.x
    return float(k), float(n), float(np.sqrt(np.mean(sol.fun ** 2)))


def fit_compliance(fk_minus_vis: np.ndarray, force: np.ndarray, group: np.ndarray | None = None) -> float:
    """Tip deflection per newton [m/N]: δ = b_g + c F, one intercept b_g per group (press).

    The intercepts absorb the residual registration error at each press location, which would
    otherwise be read as deflection.
    """
    f = np.asarray(force, float)
    y = np.asarray(fk_minus_vis, float)
    g = np.zeros(len(f), int) if group is None else np.unique(np.asarray(group), return_inverse=True)[1]
    A = np.c_[f, np.eye(g.max() + 1)[g]]
    return float(np.linalg.lstsq(A, y, rcond=None)[0][0])


# ------------------------------------------------------------------ the stored map
@dataclass
class RigCalibration:
    T_W_C: np.ndarray
    arms: dict[str, ArmCalibration]
    surface: Plane
    force: ForceCalibration
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    sources: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"version": VERSION, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "frames": "W = testbed/sponge frame (origin sponge bottom centre, z up), C = left camera, "
                          "B<arm> = arm base; T_A_B maps B coords into A; metres",
                "T_W_C": self.T_W_C.tolist(), "arms": {k: v.to_json() for k, v in self.arms.items()},
                "surface": self.surface.to_json(), "force": self.force.to_json(), "stats": self.stats,
                "warnings": self.warnings, "sources": self.sources}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def from_json(d: dict) -> RigCalibration:
        if d.get("version") != VERSION:
            raise CalibrationError(f"calibration version {d.get('version')} != {VERSION}")
        return RigCalibration(np.array(d["T_W_C"]), {k: ArmCalibration.from_json(v) for k, v in d["arms"].items()},
                              Plane.from_json(d["surface"]), ForceCalibration.from_json(d["force"]),
                              d.get("stats", {}), d.get("warnings", []), d.get("sources", {}))

    @staticmethod
    def load(path: str | Path) -> RigCalibration:
        return RigCalibration.from_json(json.loads(Path(path).read_text()))

    def status(self) -> str:
        grades = [self.stats.get("camera", {}).get("status", "OK"), self.stats.get("surface", {}).get("status", "OK")]
        grades += [a.stats.get("status", "OK") for a in self.arms.values()]
        return "FAIL" if "FAIL" in grades else ("WARN" if "WARN" in grades or self.warnings else "OK")
