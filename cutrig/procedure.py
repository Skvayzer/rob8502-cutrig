"""Calibration procedure: drives any ``RigIO`` (simulated or real) through the steps and
returns a ``RigCalibration``. Each step is also callable on its own (``scripts/*/calibrate.py``).

Steps
  1 camera   stereo sees the sponge (known size): top plane + outline -> T_W_C  (no fiducials)
  2 force    tare, then known weights on the sponge     -> channel offsets / gains
  3 arms     per arm: the operator holds the tool tip lightly on the 4 sponge top corners
             (hand-guided / teleoperated / jogged), at each corner also leaning the instrument
             ~20 deg two ways with the tip kept on the corner: the reported poses give the tool
             length (tip offset in the arm's tool frame, pivot calibration) and T_W_B together;
             the stereo sticker at each touch -> marker offset + check of the touched corner.
             The tool offset is applied to the arm (set_tool). No arm motion by the program
             until the registration exists.
             (arm_method "sweep": the older automatic marker sweep, no touches)
  4 surface  stereo SGBM on the sponge + force-detected probe contacts -> top plane
  5 foam     slow presses: force vs indentation, FK vs stereo tip -> F = k d^n, compliance c

A rig that has ``on_calibration(kind, name, value)`` (the SafeRig of ``safety.py``) is told
each result as soon as it exists, so its checks use the registration from then on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import (
    ArmCalibration,
    ArmObservation,
    CalibrationError,
    ForceCalibration,
    RigCalibration,
    fit_compliance,
    fit_force_channels,
    fit_stiffness,
    solve_arm,
    solve_arm_touch,
    solve_surface,
)
from .geometry import Plane, T_from_vec, apply_T, make_T, vec_from_T
from .io.base import ArmIO, RigIO, SafetyError, tool_frame
from .sponge_pose import SpongeModel, SpongePoseError, corners_W
from .sponge_pose import estimate as estimate_sponge_pose
from .stereo import StereoCamera
from .vision import HSVRange, locate_blobs, surface_points

DT = 0.01
MAX_COMPLIANCE = 0.003          # [m/N] larger fitted instrument compliance is treated as a bad fit


@dataclass
class ProcedureConfig:
    cam: StereoCamera
    marker_hsv: dict[str, HSVRange]                 # arm -> tool-marker colour
    sponge_hsv: HSVRange
    sponge: SpongeModel = SpongeModel()             # known sponge size + which side the camera is on
    arm_method: str = "touch"                       # "touch" (4 corner touches) or "sweep"
    touch_f_max: float = 0.5                        # a touch pressing harder than this is repeated [N]
    tilt_corners: int = 4                           # corners touched also leaning two ways (tool length)
    tilt_deg: float = 20.0                          # how far the operator leans the instrument [deg]
    tool_prior_sigma: float = 0.1                   # trust in the arm's current tool point [m]
    sweep_half: float = 0.022                       # sweep box half-size around the start pose [m]
    sweep_n: int = 40
    sweep_tilt_deg: float = 25.0
    sweep_roll_deg: float = 60.0
    touch_points_W: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)  # optional touches
    weights_N: list[tuple[float, tuple[float, float]]] = field(default_factory=lambda: [
        (0.981, (0.0, 0.0)), (0.981, (0.025, 0.02)), (0.981, (-0.025, -0.02)), (1.962, (0.02, -0.015))])
    probe_arm: str = "cutter"
    probe_xy: list[tuple[float, float]] = field(default_factory=lambda: [
        (-0.025, -0.02), (0.025, -0.02), (0.0, 0.0), (-0.025, 0.02), (0.025, 0.02)])
    f_contact: float = 0.06                         # contact threshold on the summed cells [N]
    press_depth: float = 0.004                      # indentation past contact during presses [m]
    press_speed: float = 0.002                      # [m/s]
    press_f_abort: float = 3.0                      # stop a press above this force [N]
    frames: int = 5                                 # frames averaged per stereo measurement


# ------------------------------------------------------------------ helpers
def marker_W(rig: RigIO, cfg: ProcedureConfig, arm: str, T_W_C: np.ndarray, frames: int | None = None) -> np.ndarray | None:
    pts = []
    for _ in range(frames or cfg.frames):
        L, R, _ = rig.stereo.grab()
        p = locate_blobs(cfg.cam, L, R, cfg.marker_hsv[arm], max_count=1)
        if len(p):
            pts.append(apply_T(T_W_C, p[0]))
    return np.median(pts, axis=0) if len(pts) >= max(1, (frames or cfg.frames) // 2) else None


def servo_path(rig: RigIO, arm: ArmIO, T_from: np.ndarray, T_to: np.ndarray, speed: float = 0.02,
               on_tick=None) -> None:
    """Interpolate a base-frame pose move and stream it with servo_cp (slerp + linear).

    An arm with ``v_max`` / ``w_max`` attributes (SafeArm) caps the speed and turn rate; one with
    ``command_origin()`` (SafeArm) continues from its last command while streaming, not from the
    measured pose (which lags and is noisy: starting there would jump).
    """
    origin = getattr(arm, "command_origin", None)
    T_cmd = origin() if origin is not None else None
    if T_cmd is not None:
        T_from = T_cmd
    speed = min(speed, 0.9 * getattr(arm, "v_max", speed))
    w = 0.9 * getattr(arm, "w_max", np.radians(30.0))
    d = np.linalg.norm(T_to[:3, 3] - T_from[:3, 3])
    rots = Rotation.from_matrix(np.stack([T_from[:3, :3], T_to[:3, :3]]))
    ang = (rots[0].inv() * rots[1]).magnitude()
    n = max(2, int(np.ceil(d / (speed * DT))), int(np.ceil(ang / (w * DT))))
    from scipy.spatial.transform import Slerp
    sl = Slerp([0, 1], rots)
    for s in np.linspace(0, 1, n)[1:]:
        T = make_T(sl(s).as_matrix(), (1 - s) * T_from[:3, 3] + s * T_to[:3, 3])
        arm.servo_cp(T)
        rig.step(DT)
        if on_tick is not None and on_tick():
            return


def pose_in_base(cal: ArmCalibration, p_W: np.ndarray, R_B_E: np.ndarray) -> np.ndarray:
    return make_T(R_B_E, cal.world_to_base(p_W))


def set_arm_tool(arm: ArmIO, d_E: np.ndarray) -> bool:
    """Apply a software tool offset to an arm driver; False if the driver has no tool setting."""
    fn = getattr(arm, "set_tool", None)
    if fn is None:
        return False
    fn(np.asarray(d_E, float))
    return True


def apply_tools(rig: RigIO, cal: RigCalibration, names: list[str] | None = None) -> None:
    """Set each arm's tool point from the calibration (do this before using a saved calibration)."""
    for k in names or list(cal.arms):
        a = cal.arms.get(k)
        if a is None or k not in rig.arms:
            continue
        if not set_arm_tool(rig.arms[k], a.tool_offset_E) and np.linalg.norm(a.tool_offset_E) > 1e-4:
            raise SafetyError(f"{k}: the arm driver cannot apply the calibrated tool offset "
                              f"{np.round(1e3 * a.tool_offset_E, 1)} mm")


def tilt_directions(cfg: ProcedureConfig, T_W_C: np.ndarray | None) -> list[tuple[str, np.ndarray]]:
    """Two lean directions (unit xy in W) with operator wording: toward the camera, to its left."""
    if T_W_C is None:
        return [("toward -y of the sponge", np.array([0.0, -1.0])), ("toward -x of the sponge", np.array([-1.0, 0.0]))]
    back = -T_W_C[:2, 2]                    # horizontal direction from the scene toward the camera
    left = -T_W_C[:2, 0]                    # image left
    return [("toward the camera", back / np.linalg.norm(back)), ("to the LEFT as seen in the camera image",
                                                                 left / np.linalg.norm(left))]


def notify(rig: RigIO, kind: str, name: str | None, value) -> None:
    hook = getattr(rig, "on_calibration", None)
    if hook is not None:
        hook(kind, name, value)


def corner_names(cfg: ProcedureConfig, T_W_C: np.ndarray | None) -> list[str]:
    """Human description of each top corner (corners_W order) as seen in the left image."""
    C = corners_W(cfg.sponge)
    if T_W_C is None:
        return [f"x {c[0] * 1e3:+.0f} mm, y {c[1] * 1e3:+.0f} mm" for c in C]
    from .geometry import inv_T
    uv = cfg.cam.project(apply_T(inv_T(T_W_C), C))
    mu, mv = np.median(uv, axis=0)
    return [f"{'far' if v < mv else 'near'}-{'left' if u < mu else 'right'} as seen from the camera"
            for u, v in uv]


# ------------------------------------------------------------------ steps
def step_camera(rig: RigIO, cfg: ProcedureConfig) -> tuple[np.ndarray, dict]:
    """T_W_C from the sponge (no fiducials): per-frame estimates, averaged (median pose vector)."""
    from .calibration import CAMERA_OUTLINE_PX, grade
    Ts, stats, errors = [], [], []
    for _ in range(cfg.frames):
        L, R, _ = rig.stereo.grab()
        try:
            T, st = estimate_sponge_pose(cfg.cam, L, R, cfg.sponge_hsv, cfg.sponge)
            Ts.append(vec_from_T(T))
            stats.append(st)
        except SpongePoseError as e:
            errors.append(str(e))
        rig.step(DT)
    if not Ts:
        raise CalibrationError(f"camera: sponge not found ({'; '.join(sorted(set(errors)))})")
    V = np.array(Ts)
    T = T_from_vec(np.median(V, axis=0))
    spread = 1e3 * float(np.max(np.linalg.norm(V[:, 3:] - V[:, 3:].mean(0), axis=1))) if len(V) > 1 else 0.0
    outline = float(np.median([s["outline_rms_px"] for s in stats]))
    out = {"frames": len(Ts), "outline_rms_px": outline, "plane_rms_mm": float(np.median([s["plane_rms_mm"] for s in stats])),
           "band_mm": float(np.median([s["band_mm"] for s in stats])), "frame_spread_mm": spread,
           "hulls_px": stats[-1]["hulls_px"], "status": grade(outline, CAMERA_OUTLINE_PX)}
    return T, out


def _sweep_rotation(cfg: ProcedureConfig, rng: np.random.Generator) -> np.ndarray:
    # tilt about the tool x/y axes and roll about the shaft (z_E): roll is what makes the
    # lateral part of the marker offset observable
    return Rotation.from_rotvec(np.radians([cfg.sweep_tilt_deg, cfg.sweep_tilt_deg, cfg.sweep_roll_deg])
                                * rng.uniform(-1, 1, 3)).as_matrix()


def step_arm(rig: RigIO, cfg: ProcedureConfig, name: str, T_W_C: np.ndarray,
             force: ForceCalibration | None = None) -> tuple[ArmCalibration, list[ArmObservation]]:
    if cfg.arm_method == "touch":
        cal, obs = step_arm_touch(rig, cfg, name, T_W_C, force)
    elif cfg.arm_method == "sweep":
        cal, obs = step_arm_sweep(rig, cfg, name, T_W_C)
    else:
        raise ValueError(f"unknown arm_method {cfg.arm_method!r} (touch | sweep)")
    if cal.stats.get("status") != "FAIL":
        notify(rig, "arm", name, cal)
    return cal, obs


def step_arm_touch(rig: RigIO, cfg: ProcedureConfig, name: str, T_W_C: np.ndarray | None,
                   force: ForceCalibration | None = None) -> tuple[ArmCalibration, list[ArmObservation]]:
    """Operator holds the tool tip on the 4 sponge top corners (+ optional extra points); at the
    first ``tilt_corners`` corners also leaning the instrument two ways, tip kept on the corner.

    The fit gives T_W_B and the tool offset (tip in the arm's tool frame); the offset is applied
    to the arm with set_tool. The program sends no command until the registration exists; then
    it lifts the tip 15 mm straight up and returns to the pose the arm had before the step (only
    if the fit passed; a return the safety layer refuses is left to the operator).
    """
    arm = rig.arms[name]
    T0 = arm.measured_cp()
    tool_before = np.array(getattr(arm, "tool_E", np.zeros(3)), float)
    C = corners_W(cfg.sponge)
    names = corner_names(cfg, T_W_C)
    pts = [(f"corner {k + 1}", C[k], names[k], k) for k in range(4)]
    pts += [(f"point {k + 1}", np.asarray(p, float), "extra touch point", None)
            for k, p in enumerate(cfg.touch_points_W.get(name, []))]
    leans = tilt_directions(cfg, T_W_C)
    f0 = force.fz(rig.force.read()) if force is not None else 0.0
    touches, markers, labels, obs = [], [], [], []
    for label, p, where, k in pts:
        variants = [None] + (leans if k is not None and k < cfg.tilt_corners else [])
        for v in variants:
            how = ("and hold it there" if v is None else
                   f"and, keeping the tip ON the corner, lean the top of the instrument ~{cfg.tilt_deg:.0f} deg {v[0]}")
            task = {"kind": "touch", "arm": name, "point_W": p, "label": label,
                    "corner": None if k is None else (int(np.sign(p[0])), int(np.sign(p[1]))),
                    "tilt": None if v is None else {"toward_W": v[1].tolist(), "deg": cfg.tilt_deg},
                    "text": f"{name}: put the tool tip LIGHTLY on {label} ({where}, W {np.round(p * 1e3, 1)} mm) {how}"}
            for _ in range(5):
                rig.operator(task)
                fz = force.fz(rig.force.read()) - f0 if force is not None else None
                if fz is None or fz <= cfg.touch_f_max:
                    break
                task = {**task, "text": f"{name}: Fz {fz:.2f} N at {label}: pressing too hard (max "
                                        f"{cfg.touch_f_max} N). Lift slightly and hold"}
            else:
                raise CalibrationError(f"{name}: {label} touched too hard five times")
            T = arm.measured_cp()
            touches.append(ArmObservation(T, p, "touch", 0.001))   # placement ~0.7 mm + arm accuracy
            labels.append(label)
            m = marker_W(rig, cfg, name, T_W_C) if T_W_C is not None else None
            markers.append(None if m is None else ArmObservation(T, m, "marker", 0.0008))
            obs += [touches[-1]] + ([markers[-1]] if m is not None else [])
    rig.operator({"kind": "release", "arm": name,
                  "text": f"{name}: let go of the arm and keep clear (it will lift 15 mm and return slowly)"})
    cal = solve_arm_touch(touches, markers, labels, C, tool_E0=tool_before, tool_prior_sigma=cfg.tool_prior_sigma)
    if cal.stats["status"] == "FAIL":
        rig.operator({"kind": "release", "arm": name,
                      "text": f"{name}: registration FAILED ({'; '.join(cal.stats['warnings'])}). The program will "
                              "not move this arm: move it clear by hand"})
        return cal, obs
    if not set_arm_tool(arm, cal.tool_offset_E):
        cal.tool_offset_E = tool_before
        cal.stats["warnings"].append("the arm driver has no tool setting: tool offset not applied")
    notify(rig, "arm", name, cal)
    T0 = tool_frame(T0, cal.tool_offset_E - tool_before)        # the start pose, with the new tool point
    T = arm.measured_cp()
    up = make_T(T[:3, :3], cal.world_to_base(cal.tip_W(T) + [0.0, 0.0, 0.015]))
    try:
        servo_path(rig, arm, T, up, speed=0.01)
        servo_path(rig, arm, up, T0, speed=0.02)
    except SafetyError as e:
        rig.operator({"kind": "release", "arm": name,
                      "text": f"{name}: return move refused ({e}). Move the arm back to its start pose by hand"})
    rig.step(0.2)
    return cal, obs


def step_arm_sweep(rig: RigIO, cfg: ProcedureConfig, name: str, T_W_C: np.ndarray,
                   rng: np.random.Generator | None = None) -> tuple[ArmCalibration, list[ArmObservation]]:
    """Coarse-to-fine sweep (no fiducials, no operator needed), then optional touches.

    1. coarse: half the poses in a base-frame box around the current (parked) pose;
    2. fine: the other half commanded through the coarse registration into the working volume
       over the sponge (tip 4..30 mm above the top, on the arm's own side), so the final fit
       interpolates the FK errors where the cut happens instead of extrapolating them.
    """
    rng = rng or np.random.default_rng(0)
    arm = rig.arms[name]
    T0 = arm.measured_cp()
    obs: list[ArmObservation] = []
    T_prev = T0

    def visit(T):
        nonlocal T_prev
        servo_path(rig, arm, T_prev, T, speed=0.05)
        T_prev = T
        rig.step(0.2)                          # settle
        p = marker_W(rig, cfg, name, T_W_C)
        if p is not None:
            obs.append(ArmObservation(arm.measured_cp(), p, "marker", 0.0008))

    n1 = cfg.sweep_n // 2
    for _ in range(n1):
        visit(make_T(T0[:3, :3] @ _sweep_rotation(cfg, rng), T0[:3, 3] + rng.uniform(-cfg.sweep_half, cfg.sweep_half, 3)))
    if len(obs) >= 6:
        coarse = solve_arm(obs, fit_correction=False)
        top = cfg.sponge.size[2]
        side = np.sign(coarse.tip_W(T0)[0]) or 1.0
        lx, ly = cfg.sponge.size[0] / 2, cfg.sponge.size[1] / 2
        for _ in range(cfg.sweep_n - n1):
            p_W = np.r_[side * rng.uniform(-0.2 * lx, 0.8 * lx), rng.uniform(-0.7 * ly, 0.7 * ly),
                        top + rng.uniform(0.004, 0.030)]
            visit(pose_in_base(coarse, p_W, T0[:3, :3] @ _sweep_rotation(cfg, rng)))
        # back up out of the working volume before returning to the parked pose
        up = T_prev.copy()
        up[:3, 3] = coarse.world_to_base(coarse.tip_W(T_prev) + [0, 0, 0.03])
        servo_path(rig, arm, T_prev, up, speed=0.03)
        T_prev = up
    servo_path(rig, arm, T_prev, T0, speed=0.05)
    for k, p in enumerate(cfg.touch_points_W.get(name, [])):
        p = np.asarray(p, float)
        rig.operator({"kind": "touch", "arm": name, "point_W": p, "label": f"point {k}",
                      "text": f"Hold the {name} tip on touch point {k} at {np.round(p * 1e3, 1)} mm (W), then ENTER"})
        obs.append(ArmObservation(arm.measured_cp(), p, "touch", 0.0007))
    if obs and any(o.kind == "touch" for o in obs):
        rig.operator({"kind": "release", "arm": name, "text": "Release the arm (it will return to the sweep "
                                                             "start pose slowly), then ENTER"})
        servo_path(rig, arm, arm.measured_cp(), T0, speed=0.02)
        rig.step(0.2)
    if len(obs) < 6:
        raise CalibrationError(f"{name}: only {len(obs)} usable observations (marker not seen?)")
    return solve_arm(obs), obs


def step_force(rig: RigIO, cfg: ProcedureConfig, n: int = 50) -> ForceCalibration:
    def avg():
        x = []
        for _ in range(n):
            x.append(rig.force.read())
            rig.step(DT)
        return np.array(x)

    rig.operator({"kind": "unload", "text": "Nothing on the sponge, tools clear, then ENTER"})
    tare = avg()
    loads = []
    for w, xy in cfg.weights_N:
        rig.operator({"kind": "load", "weight_N": w, "xy": xy,
                      "text": f"Put {w / 9.81 * 1e3:.0f} g at x={xy[0] * 1e3:.0f} y={xy[1] * 1e3:.0f} mm, then ENTER"})
        loads.append((avg().mean(axis=0), w))
        rig.operator({"kind": "unload", "text": "Remove the weight, then ENTER"})
    return fit_force_channels(tare, loads)


@dataclass
class PressLog:
    xy: np.ndarray
    contact_W: np.ndarray | None = None
    tip_W: list = field(default_factory=list)       # FK tip in W (no compliance correction)
    vis_W: list = field(default_factory=list)       # stereo tip in W (marker - offset), or nan
    fz: list = field(default_factory=list)
    aborted: str = ""


def press(rig: RigIO, cfg: ProcedureConfig, cal: ArmCalibration, force: ForceCalibration, T_W_C: np.ndarray,
          xy, top_guess: float, watch_vision: bool = True) -> PressLog:
    """Descend at xy until contact, keep pressing cfg.press_depth further, come back up."""
    name = cfg.probe_arm
    arm = rig.arms[name]
    R_B_E = arm.measured_cp()[:3, :3]
    log = PressLog(np.asarray(xy, float))
    start = np.r_[xy, top_guess + 0.008]
    servo_path(rig, arm, arm.measured_cp(), pose_in_base(cal, start, R_B_E), speed=0.03)
    rig.step(0.1)
    z, z_stop = start[2], None
    R_W_E = cal.T_W_B[:3, :3] @ R_B_E
    try:
        while z > top_guess - 0.015:
            z -= cfg.press_speed * DT
            try:
                arm.servo_cp(pose_in_base(cal, np.r_[xy, z], R_B_E))
            except SafetyError as e:
                log.aborted = f"command refused: {e}"
                break
            rig.step(DT)
            fz = force.fz(rig.force.read())
            if not np.isfinite(fz) or fz > cfg.press_f_abort:
                log.aborted = f"force {fz:.2f} N during press"
                break
            tip = cal.tip_W(arm.measured_cp())
            if log.contact_W is None and fz > cfg.f_contact:
                log.contact_W = tip
                z_stop = z - cfg.press_depth
            if log.contact_W is not None:
                vis = np.full(3, np.nan)
                if watch_vision and len(log.fz) % 8 == 7:
                    m = marker_W(rig, cfg, name, T_W_C, frames=3)
                    if m is not None:
                        vis = m - R_W_E @ cal.marker_offset_E
                        # the grab paused the descent: pair the image with tip/force around it
                        tip = 0.5 * (tip + cal.tip_W(arm.measured_cp()))
                        fz = 0.5 * (fz + force.fz(rig.force.read()))
                log.tip_W.append(tip)
                log.fz.append(fz)
                log.vis_W.append(vis)
            if z_stop is not None and z <= z_stop:
                break
    finally:
        servo_path(rig, arm, arm.measured_cp(), pose_in_base(cal, start, R_B_E), speed=0.01)
    return log


def step_surface_and_foam(rig: RigIO, cfg: ProcedureConfig, cal: ArmCalibration, force: ForceCalibration,
                          T_W_C: np.ndarray) -> tuple[Plane, dict, ForceCalibration]:
    L, R, _ = rig.stereo.grab()
    pts_W = apply_T(T_W_C, surface_points(cfg.cam, L, R, cfg.sponge_hsv))
    hx, hy = cfg.sponge.size[0] / 2 - 0.006, cfg.sponge.size[1] / 2 - 0.006
    pts_W = pts_W[(np.abs(pts_W[:, 0]) < hx) & (np.abs(pts_W[:, 1]) < hy)]
    plane0, _ = solve_surface(pts_W, None) if len(pts_W) > 20 else (Plane(cfg.sponge.size[2], 0, 0), {})
    logs = [press(rig, cfg, cal, force, T_W_C, xy, float(plane0.z(*xy))) for xy in cfg.probe_xy]
    contacts = np.array([lg.contact_W for lg in logs if lg.contact_W is not None and not lg.aborted])
    press_warn = [f"press at {np.round(lg.xy * 1e3)} mm: {lg.aborted or 'no contact'}" for lg in logs
                  if lg.aborted or lg.contact_W is None]
    # foam model: indentation measured from the contact point, compliance from FK vs stereo tip
    d_all, f_all, dz, fv, grp = [], [], [], [], []
    for i, lg in enumerate(logs):
        if lg.contact_W is None:
            continue
        tip, f = np.array(lg.tip_W), np.array(lg.fz)
        vis = np.array(lg.vis_W)
        ok = ~np.isnan(vis[:, 2])
        dz.extend((vis[ok, 2] - tip[ok, 2]).tolist())        # tool pushed up by the reaction
        fv.extend(f[ok].tolist())
        grp.extend([i] * int(ok.sum()))
    comp_warn = None
    if len(fv) >= 8:
        c = fit_compliance(np.array(dz), np.array(fv), np.array(grp))
        if not 0.0 <= c <= MAX_COMPLIANCE:
            comp_warn = f"compliance fit {c * 1e3:.2f} mm/N implausible, clamped to [0, {MAX_COMPLIANCE * 1e3:.0f}]"
            c = float(np.clip(c, 0.0, MAX_COMPLIANCE))
    else:
        c = 0.0
        comp_warn = f"only {len(fv)} stereo samples during presses: compliance set to 0 (no compensation)"
    for lg in logs:
        if lg.contact_W is None:
            continue
        tip, f = np.array(lg.tip_W), np.array(lg.fz)
        d_all.extend((lg.contact_W[2] - (tip[:, 2] + c * f)).tolist())
        f_all.extend(f.tolist())
    k, n, rms = fit_stiffness(np.array(d_all), np.array(f_all), f_contact=cfg.f_contact)
    force = ForceCalibration(force.offsets, force.gains, k, n, {cfg.probe_arm: c},
                             {**force.stats, "stiffness_rms_N": rms, "n_press_samples": len(f_all),
                              "compliance_samples": len(fv), "compliance_warning": comp_warn,
                              "press_warnings": press_warn})
    indent = force.indentation(cfg.f_contact)
    plane, sstats = solve_surface(pts_W, contacts, contact_indent=indent)
    return plane, sstats, force


def calibrate(rig: RigIO, cfg: ProcedureConfig, arms: list[str] | None = None) -> RigCalibration:
    warnings = []
    T_W_C, cam_stats = step_camera(rig, cfg)
    notify(rig, "camera", None, T_W_C)
    force = step_force(rig, cfg)
    notify(rig, "force", None, force)
    arm_cals = {}
    for name in arms or list(rig.arms):
        cal, _ = step_arm(rig, cfg, name, T_W_C, force)
        arm_cals[name] = cal
        warnings += [f"{name}: {w}" for w in cal.stats.get("warnings", [])]
    if arm_cals[cfg.probe_arm].stats.get("status") == "FAIL":
        raise CalibrationError(f"{cfg.probe_arm} registration failed: {arm_cals[cfg.probe_arm].stats['warnings']}")
    plane, sstats, force = step_surface_and_foam(rig, cfg, arm_cals[cfg.probe_arm], force, T_W_C)
    if force.stats.get("compliance_warning"):
        warnings.append(force.stats["compliance_warning"])
    return RigCalibration(T_W_C, arm_cals, plane, force,
                          stats={"camera": cam_stats, "surface": sstats}, warnings=warnings)
