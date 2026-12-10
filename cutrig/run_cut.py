"""Run one cut on any RigIO (real ROS2 rig or the virtual rig): marks -> controller loop -> log."""
from __future__ import annotations

import threading
from collections import deque

import numpy as np

from .calibration import RigCalibration
from .controller import CutController, CutParams, Measurement, Phase
from .geometry import apply_T, make_T
from .io.base import RigIO, SafetyError
from .procedure import DT, apply_tools, servo_path
from .stereo import StereoCamera
from .vision import HSVRange, locate_blobs

TARE_MAX_N = 0.3          # |Fz| at tare (calibrated offsets) above this = something is loading the sponge
TARE_MAX_STD_N = 0.05
VISION_MAX_AGE = 0.3      # [s] older stereo estimates are dropped



def tare(rig: RigIO, cal: RigCalibration, n: int = 50) -> float:
    """Zero the load cells with the tool clear; refuse if a load or noise is present."""
    vals = []
    for _ in range(n):
        vals.append(cal.force.fz(rig.force.read()))
        rig.step(DT)
    v = np.array(vals)
    if not np.all(np.isfinite(v)):
        raise SafetyError("non-finite load-cell values at tare")
    if abs(v.mean()) > TARE_MAX_N or v.std() > TARE_MAX_STD_N:
        raise SafetyError(f"tare refused: Fz {v.mean():+.3f} N, std {v.std():.3f} N "
                          "(tool touching? sponge loaded? cell offsets drifted -> redo calibrate --step force)")
    return float(v.mean())


class VisionTracker:
    """Latest stereo position of a tool marker in C, with the time its images arrived.

    threaded=True (real rig): a worker thread grabs and processes pairs as they come, so the
    100 Hz control loop never waits for the camera. threaded=False (simulator): processed
    synchronously every `every`-th poll, deterministic.
    """

    def __init__(self, rig: RigIO, cam: StereoCamera, hsv: HSVRange, threaded: bool, every: int = 3):
        self.rig, self.cam, self.hsv, self.every = rig, cam, hsv, every
        self.latest, self.k = None, 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.errors = 0
        self.thread = threading.Thread(target=self._loop, daemon=True) if threaded else None
        if self.thread:
            self.thread.start()

    def _measure(self):
        L, R, t = self.rig.stereo.grab()
        p = locate_blobs(self.cam, L, R, self.hsv, max_count=1)
        return (p[0], t) if len(p) else None

    def _loop(self):
        while not self.stop.is_set():
            try:
                m = self._measure()
            except Exception:          # camera hiccup: count it, the controller just gets no vision
                self.errors += 1
                continue
            if m is not None:
                with self.lock:
                    self.latest = m

    def poll(self):
        """New (p_C, t_image) since the last poll, else None."""
        if self.thread is None:
            self.k += 1
            return self._measure() if self.k % self.every == 0 else None
        with self.lock:
            m, self.latest = self.latest, None
        return m

    def close(self):
        self.stop.set()


def run_cut(rig: RigIO, cal: RigCalibration, cam: StereoCamera, a_xy, b_xy, params: CutParams, marker_hsv: HSVRange,
            arm_name: str = "cutter", vision_every: int = 3, t_max: float = 60.0,
            dry_run: bool = False, threaded_vision: bool = False) -> CutController:
    """Fly to above A, tare, run the controller until DONE/ABORTED (or t_max), return it (with log).

    dry_run: the controller runs with the surface lifted 20 mm, so the whole cut happens in air
    (check directions, speeds and vision before touching the sponge).
    """
    arm = rig.arms[arm_name]
    acal = cal.arms[arm_name]
    if acal.stats.get("status") == "FAIL":
        raise SafetyError(f"{arm_name} registration status FAIL: recalibrate the arm")
    if params.use_vision and acal.stats.get("n_marker", 1) == 0:
        raise SafetyError(f"{arm_name}: no tool-marker offset in the calibration (sticker never seen): "
                          "cut without vision or recalibrate")
    apply_tools(rig, cal, [arm_name])                 # tool point (instrument tip) from the calibration
    surface = cal.surface.shifted(0.020) if dry_run else cal.surface
    if dry_run:
        from dataclasses import replace
        params = replace(params, dry_run=True)
    ctrl = CutController(np.asarray(a_xy, float)[:2], np.asarray(b_xy, float)[:2], surface, cal.force,
                         cal.force.compliance.get(arm_name, 0.0), params)
    R_B_E = arm.measured_cp()[:3, :3]
    above = np.r_[ctrl.a_xy, surface.z(*ctrl.a_xy) + 0.015]
    servo_path(rig, arm, arm.measured_cp(), make_T(R_B_E, acal.world_to_base(above)), speed=0.02)
    rig.step(0.3)
    fz0 = tare(rig, cal)
    tracker = VisionTracker(rig, cam, marker_hsv, threaded_vision, vision_every) if params.use_vision else None
    hist: deque = deque(maxlen=200)          # (t, FK tip in W, R_W_E) for latency compensation
    t0 = t_prev = rig.now()
    try:
        while not ctrl.finished and rig.now() - t0 < t_max:
            now = rig.now()
            dt = float(np.clip(now - t_prev, 1e-3, 0.05)) if now > t_prev else DT
            t_prev = now
            T_B_E = arm.measured_cp()
            fz = cal.force.fz(rig.force.read()) - fz0
            if not np.isfinite(fz) or not np.all(np.isfinite(T_B_E)):
                raise SafetyError("non-finite force or pose")
            tip_fk = acal.tip_W(T_B_E)
            R_W_E = acal.T_W_B[:3, :3] @ T_B_E[:3, :3]
            hist.append((now, tip_fk, R_W_E))
            vis = None
            m = tracker.poll() if tracker else None
            if m is not None:
                p_C, t_img = m
            if m is not None and hist[0][0] <= t_img <= now and now - t_img <= VISION_MAX_AGE:
                # FK state when the images were taken; shift the stereo tip by the motion since then
                t_h, fk_then, R_then = min(hist, key=lambda h: abs(h[0] - t_img))
                vis = apply_T(cal.T_W_C, p_C) - R_then @ acal.marker_offset_E + (tip_fk - fk_then)
            cmd_W = ctrl.step(Measurement(now - t0, tip_fk, fz, vis), dt)
            arm.servo_cp(make_T(R_B_E, acal.world_to_base(cmd_W)))
            rig.step(DT)
    except BaseException as err:
        # any failure (stale topic, safety refusal, Ctrl-C): lift the tool straight up before re-raising
        if not lift_out(rig, arm, acal):
            print(f"!!! could not lift the tool out after {err!r}: take over manually (clutch / e-stop)")
        raise
    finally:
        if tracker:
            tracker.close()
    if not ctrl.finished:
        ctrl.reason = ctrl.reason or "t_max reached"
        ctrl.phase = Phase.ABORTED
        if not lift_out(rig, arm, acal):
            print("!!! could not lift the tool out: take over manually (clutch / e-stop)")
    return ctrl


def lift_out(rig: RigIO, arm, acal, height: float = 0.015, tries: int = 3) -> bool:
    """Slow straight lift along world +z from wherever the tool is. Never raises; True on success."""
    up_B = acal.T_W_B[:3, :3].T @ np.array([0.0, 0.0, height])
    for k in range(tries):
        try:
            T = arm.measured_cp()
            servo_path(rig, arm, T, make_T(T[:3, :3], T[:3, 3] + up_B), speed=0.005)
            return True
        except BaseException as e:          # stale pose, refused step, second Ctrl-C: retry
            print(f"lift_out attempt {k + 1}/{tries} failed: {e!r}")
            try:
                rig.step(0.05)
            except BaseException:
                pass
    return False
