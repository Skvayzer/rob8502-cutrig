"""Staged bring-up of the real arms (also run against the simulator in the tests).

  check_rig     no motion: arm poses plausible (units), still; stereo size, sponge found, stickers
                seen; load-cell channels, noise and tare; calibration status
  jog_test      first motion, in air: a 0.3 mm micro-step, then +-d along each base axis at
                v; the measured pose must follow (direction, size, return); the stereo sticker
                motion gives the base axes in W (R_W_B) for jogging in sponge coordinates
  hover_test    after registration: the tip goes to h above each sponge corner (and A/B), the
                stereo tip must agree with the registration, the operator confirms by eye

All moves go through the rig's arms: give them a SafeRig (safety.py) on the real testbed.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .calibration import RigCalibration
from .geometry import apply_T, inv_T, make_T
from .io.base import RigIO
from .procedure import ProcedureConfig, apply_tools, servo_path
from .sponge_pose import SpongePoseError, corners_W
from .sponge_pose import estimate as estimate_sponge_pose
from .vision import locate_blobs

POS_RANGE_M = (0.01, 1.5)      # |measured_cp position| outside this: wrong units or frame


def _worst(items: list[dict]) -> str:
    st = [i["status"] for i in items]
    return "FAIL" if "FAIL" in st else ("WARN" if "WARN" in st else "OK")


def _item(name: str, status: str, detail: str) -> dict:
    return {"check": name, "status": status, "detail": detail}


# ------------------------------------------------------------------ check (no motion)
def check_rig(rig: RigIO, cfg: ProcedureConfig, cal: RigCalibration | None = None, n: int = 40) -> dict:
    out: list[dict] = []
    for name, arm in rig.arms.items():
        try:
            P = []
            for _ in range(n):
                T = arm.measured_cp()
                P.append(T[:3, 3])
                rig.step(0.0125)
            R = T[:3, :3]
            r = float(np.linalg.norm(np.mean(P, axis=0)))
            if not POS_RANGE_M[0] <= r <= POS_RANGE_M[1]:
                out.append(_item(f"{name} pose units", "FAIL", f"|position| = {r:.4g} m: outside "
                                 f"{POS_RANGE_M} m, wrong units? set ros.arms.{name}.position_scale"))
            elif np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
                out.append(_item(f"{name} pose", "FAIL", "orientation is not a rotation matrix"))
            else:
                out.append(_item(f"{name} pose units", "OK", f"|position| = {r * 1e3:.0f} mm"))
            sd = float(np.linalg.norm(np.std(P, axis=0)))
            out.append(_item(f"{name} still", "OK" if sd < 1e-4 else "WARN",
                             f"position std {sd * 1e3:.3f} mm over {n * 12.5:.0f} ms"))
        except Exception as e:
            out.append(_item(f"{name} pose", "FAIL", repr(e)))
    try:
        L, Rimg, _ = rig.stereo.grab()
        size = (L.shape[1], L.shape[0])
        ok = size == tuple(cfg.cam.size) and Rimg.shape == L.shape
        out.append(_item("stereo size", "OK" if ok else "FAIL",
                         f"images {size}, calibration {tuple(cfg.cam.size)}"))
        try:
            T, st = estimate_sponge_pose(cfg.cam, L, Rimg, cfg.sponge_hsv, cfg.sponge)
            from .calibration import CAMERA_OUTLINE_PX, grade
            out.append(_item("sponge seen", grade(st["outline_rms_px"], CAMERA_OUTLINE_PX),
                             f"outline fit {st['outline_rms_px']:.2f} px, top plane {st['plane_rms_mm']:.2f} mm"))
            if cal is not None:
                shift = float(np.linalg.norm(T[:3, 3] - cal.T_W_C[:3, 3]))
                out.append(_item("camera vs calibration", "OK" if shift < 0.002 else "WARN",
                                 f"camera position {shift * 1e3:.1f} mm from the calibrated one"
                                 + ("" if shift < 0.002 else ": camera or sponge moved, recalibrate")))
        except SpongePoseError as e:
            out.append(_item("sponge seen", "FAIL", f"{e} (lighting? hsv.sponge range?)"))
        for name, hsv in cfg.marker_hsv.items():
            p = locate_blobs(cfg.cam, L, Rimg, hsv, max_count=1)
            out.append(_item(f"{name} sticker", "OK" if len(p) else "WARN",
                             f"seen at {np.round(p[0] * 1e3)} mm (C)" if len(p) else
                             f"not seen (in view? hsv.marker_{name} range?)"))
    except Exception as e:
        out.append(_item("stereo", "FAIL", repr(e)))
    try:
        X = []
        for _ in range(50):
            X.append(np.asarray(rig.force.read(), float))
            rig.step(0.01)
        X = np.array(X)
        sd = float(X.std(axis=0).max())
        out.append(_item("load cells", "OK" if np.all(np.isfinite(X)) else "FAIL",
                         f"{X.shape[1]} channels, max channel std {sd:.4g} (raw units)"))
        if cal is not None and cal.force is not None:
            if len(cal.force.gains) != X.shape[1]:
                out.append(_item("load cells vs calibration", "FAIL",
                                 f"{X.shape[1]} channels, calibration has {len(cal.force.gains)}"))
            else:
                fz = np.array([cal.force.fz(x) for x in X])
                out.append(_item("Fz at rest", "OK" if abs(fz.mean()) < 0.3 and fz.std() < 0.05 else "WARN",
                                 f"{fz.mean():+.3f} N (std {fz.std():.3f} N); nothing should touch the sponge"))
    except Exception as e:
        out.append(_item("load cells", "FAIL", repr(e)))
    if cal is not None:
        st = cal.status()
        out.append(_item("calibration", st, f"status {st}; arms " + ", ".join(
            f"{k} {a.stats.get('method', 'sweep')} {a.stats.get('rms_mm', float('nan')):.2f} mm"
            for k, a in cal.arms.items())))
    return {"status": _worst(out), "items": out}


# ------------------------------------------------------------------ jog test (first motion)
def sticker_C(rig: RigIO, cfg: ProcedureConfig, name: str, frames: int = 3) -> np.ndarray | None:
    pts = []
    for _ in range(frames):
        L, R, _ = rig.stereo.grab()
        p = locate_blobs(cfg.cam, L, R, cfg.marker_hsv[name], max_count=1)
        if len(p):
            pts.append(p[0])
    return np.median(pts, axis=0) if len(pts) * 2 > frames else None


def _rotation_from_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """R minimising sum |b - R a|^2 (displacements, no translation)."""
    U, _, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def jog_test(rig: RigIO, cfg: ProcedureConfig, name: str, T_W_C: np.ndarray | None = None,
             d: float = 0.005, v: float = 0.002, micro: float = 0.0003, settle: float = 0.5,
             tol_frac: float = 0.15, tol_abs: float = 0.0002) -> dict:
    """Small moves in the base frame; the arm must be in free air with >= 3 cm clearance."""
    arm = rig.arms[name]
    T0 = arm.measured_cp()
    res: dict = {"arm": name, "distance_mm": d * 1e3, "speed_mm_s": v * 1e3, "moves": [], "items": []}

    def rest() -> np.ndarray:
        rig.step(settle)
        return arm.measured_cp()

    # 1. micro-step: does the arm follow at all, and by the right amount?
    T1 = make_T(T0[:3, :3], T0[:3, 3] + [micro, 0.0, 0.0])
    servo_path(rig, arm, T0, T1, speed=v)
    mv = rest()[:3, 3] - T0[:3, 3]
    ok = abs(mv[0] - micro) < 0.5 * micro and np.linalg.norm(mv[1:]) < 0.5 * micro
    res["items"].append(_item("micro-step", "OK" if ok else "FAIL",
                              f"commanded +{micro * 1e3:.2f} mm x, measured {np.round(mv * 1e3, 3)} mm"))
    servo_path(rig, arm, arm.measured_cp(), T0, speed=v)
    if not ok:
        res["items"].append(_item("stopped", "FAIL", "no further moves: the arm does not follow servo_cp "
                                  "as commanded (enabled? homed? topic? frame? units?)"))
        res["status"] = "FAIL"
        return res
    # 2. +-d along each base axis
    dB, dC = [], []
    for axis in range(3):
        for sgn in (1.0, -1.0):
            A = rest()
            cA = sticker_C(rig, cfg, name)
            cmd = sgn * d * np.eye(3)[axis]
            servo_path(rig, arm, A, make_T(A[:3, :3], A[:3, 3] + cmd), speed=v)
            B = rest()
            cB = sticker_C(rig, cfg, name)
            mv = B[:3, 3] - A[:3, 3]
            err = float(np.linalg.norm(mv - cmd))
            ang = float(np.degrees(np.arccos(np.clip(mv @ cmd / max(np.linalg.norm(mv) * d, 1e-12), -1, 1))))
            good = err <= tol_frac * d + tol_abs
            res["moves"].append({"axis": "xyz"[axis], "sign": int(sgn), "measured_mm": (mv * 1e3).tolist(),
                                 "error_mm": err * 1e3, "angle_deg": ang, "ok": good})
            res["items"].append(_item(f"move {'+' if sgn > 0 else '-'}{'xyz'[axis]}", "OK" if good else "FAIL",
                                      f"error {err * 1e3:.2f} mm, direction {ang:.1f} deg"))
            if cA is not None and cB is not None:
                dB.append(cmd)
                dC.append(cB - cA)
            servo_path(rig, arm, B, A, speed=v)
            if not good:
                res["items"].append(_item("stopped", "FAIL", "remaining moves skipped"))
                res["status"] = "FAIL"
                return res
    back = float(np.linalg.norm(rest()[:3, 3] - T0[:3, 3]))
    res["items"].append(_item("return", "OK" if back < 3e-4 else "WARN", f"{back * 1e3:.2f} mm from the start pose"))
    # 3. base axes as seen by the camera
    if len(dB) >= 4:
        dB, dC = np.array(dB), np.array(dC)
        R_C_B = _rotation_from_pairs(dB, dC)
        r = float(np.sqrt(np.mean(np.sum((dC - dB @ R_C_B.T) ** 2, axis=1))))
        res["R_C_B"] = R_C_B.tolist()
        res["camera_fit_mm"] = r * 1e3
        res["items"].append(_item("camera sees the moves", "OK" if r < 5e-4 else "WARN",
                                  f"sticker displacement vs commanded: {r * 1e3:.2f} mm RMS"))
        if T_W_C is not None:
            R_W_B = T_W_C[:3, :3] @ R_C_B
            res["R_W_B"] = R_W_B.tolist()
            res["base_axes_in_W"] = {a: np.round(R_W_B[:, k], 2).tolist() for k, a in enumerate("xyz")}
    else:
        res["items"].append(_item("camera sees the moves", "WARN", "sticker not seen: no axis estimate"))
    res["status"] = _worst(res["items"])
    return res


# ------------------------------------------------------------------ hover test (after registration)
def hover_test(rig: RigIO, cfg: ProcedureConfig, cal: RigCalibration, name: str,
               points: list[tuple[str, np.ndarray]] | None = None, heights: tuple[float, ...] = (0.02, 0.008),
               v: float = 0.008, confirm: Callable[[str], bool] | None = None, tol: float = 0.002) -> dict:
    """Tip to each height above each point (default: the 4 top corners), stereo check, back home."""
    arm, acal = rig.arms[name], cal.arms[name]
    apply_tools(rig, cal, [name])                     # tool point (instrument tip) from the calibration
    top = float(cfg.sponge.size[2])
    if points is None:
        points = [(f"corner {k + 1}", c) for k, c in enumerate(corners_W(cfg.sponge))]
    T0 = arm.measured_cp()
    R_B_E = T0[:3, :3]
    R_W_E = acal.T_W_B[:3, :3] @ R_B_E
    tip0 = acal.tip_W(T0)
    z_safe = max(tip0[2], top + max(heights))
    res: dict = {"arm": name, "points": [], "items": []}

    def go(p_W, speed=v):
        servo_path(rig, arm, arm.measured_cp(), make_T(R_B_E, acal.world_to_base(p_W)), speed=speed)

    try:
        go(np.r_[tip0[:2], z_safe])
        for label, p in points:
            p = np.asarray(p, float)
            go(np.r_[p[:2], z_safe])
            for h in sorted(heights, reverse=True):
                go(np.r_[p[:2], p[2] + h])
                rig.step(0.4)
                T = arm.measured_cp()
                fk = acal.tip_W(T)
                m = sticker_C(rig, cfg, name)
                vis = None if m is None else apply_T(cal.T_W_C, m) - R_W_E @ acal.marker_offset_E
                err = None if vis is None else float(np.linalg.norm(vis - fk))
                seen = True if confirm is None else bool(confirm(f"{name} tip {h * 1e3:.0f} mm above {label}?"))
                status = ("FAIL" if not seen or (err is not None and err > tol) else
                          "WARN" if err is None else "OK")
                res["points"].append({"label": label, "height_mm": h * 1e3, "fk_tip_W_mm": (fk * 1e3).tolist(),
                                      "stereo_tip_W_mm": None if vis is None else (vis * 1e3).tolist(),
                                      "stereo_vs_fk_mm": None if err is None else err * 1e3, "operator_ok": seen})
                res["items"].append(_item(f"{label} +{h * 1e3:.0f} mm", status,
                                          ("stereo tip not seen" if err is None else f"stereo vs FK {err * 1e3:.2f} mm")
                                          + ("" if seen else "; operator: NOT above the point")))
                if status == "FAIL":
                    raise RuntimeError(f"hover check failed at {label}")
            go(np.r_[p[:2], z_safe])
    except RuntimeError as e:
        res["items"].append(_item("stopped", "FAIL", str(e)))
    finally:
        T = arm.measured_cp()
        tip = acal.tip_W(T)
        if tip[2] < z_safe - 1e-4:
            go(np.r_[tip[:2], z_safe])
        servo_path(rig, arm, arm.measured_cp(), T0, speed=v)
    res["status"] = _worst(res["items"])
    return res


def project_W(cal: RigCalibration, cfg: ProcedureConfig, p_W: np.ndarray) -> np.ndarray:
    """Pixel position in the left image of W points (for overlays)."""
    return cfg.cam.project(apply_T(inv_T(cal.T_W_C), np.atleast_2d(p_W)))
