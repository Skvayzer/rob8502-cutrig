"""Cut controller: from marked start A to end B at a controlled depth below the sponge surface.

Pure and tick-based: ``step(meas) -> target tip position in W``. The caller turns the target
into an arm command (``ArmCalibration.world_to_base``) and supplies measurements. The same
object runs against SOFA (scripts/sim/cut_sofa.py) and the real rig (scripts/real/cut.py).

Phases
  APPROACH  fly to clearance above A
  SEARCH    descend slowly until the load cells read f_contact      -> local surface height
  PLUNGE    descend to `depth` below the (re-anchored) surface at A
  CUT       advance A -> B while sawing: the knife reciprocates vertically (stroke saw_stroke at
            saw_hz) with the bottom of every stroke at `depth`, so the kerf floor is at the
            set depth; the advance backs off when the force rises
  RETRACT   lift out at B (also the abort path)            -> DONE / ABORTED

Feedback (all in W)
  force   contact detection; the fitted foam law F = k (d+d0)^n gives the indentation already
          present at the threshold (identified in calibration presses); speed scheduling;
          abort above f_abort; compliance pre-deflection  cmd_z -= c · F  (instrument sag).
  vision  stereo-tracked tool marker -> tip estimate; a slow bias observer b = LPF(tip_vis -
          tip_model) corrects residual registration/FK error in xy (cross-track to line AB)
          and z (depth), cmd -= b.

Purely algorithmic: fixed feedback laws plus least-squares model fits (calibration and the
online surface estimate). Nothing is learned across cuts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.optimize import least_squares

from .calibration import ForceCalibration
from .geometry import Plane, project_to_segment


class Phase(str, Enum):
    APPROACH = "APPROACH"
    SEARCH = "SEARCH"
    PLUNGE = "PLUNGE"
    CUT = "CUT"
    RETRACT = "RETRACT"
    DONE = "DONE"
    ABORTED = "ABORTED"


@dataclass(frozen=True)
class CutParams:
    depth: float = 0.006                 # cut depth below the free surface [m]
    clearance: float = 0.006             # approach height above the surface [m]
    v_approach: float = 0.015            # [m/s]
    v_search: float = 0.002
    v_plunge: float = 0.002
    v_cut: float = 0.004
    v_retract: float = 0.006
    saw_stroke: float = 0.0015           # vertical sawing stroke during CUT (0 = straight slice) [m]
    saw_hz: float = 1.5                  # strokes per second
    f_contact: float = 0.06              # [N] summed load cells
    f_slow: float = 2.0                  # cut speed starts dropping above this force [N]
    f_stop: float = 3.5                  # ...and is at its minimum (20 %) here
    f_abort: float = 6.0                 # retract immediately above this [N]
    surface_fit: bool = True             # refit the surface height online from the plunge F-z data
    fit_f_max: float = 0.6               # use plunge samples up to this force (before cutting starts) [N]
    fit_min_span: float = 0.0006         # ...spanning at least this much depth [m]
    max_contact_indent: float = 0.0015   # cap on the foam-law indentation added at contact [m]
    search_limit: float = 0.008          # give up if no contact this far below the expected surface
    vision_alpha: float = 0.05           # bias observer gain per vision sample
    vision_max_bias: float = 0.004       # clamp on the vision correction [m]
    use_vision: bool = True
    dry_run: bool = False                # no sponge expected: SEARCH ends at the (lifted) surface, no force needed
    use_compliance: bool = True
    workspace_lo: tuple = (-0.06, -0.05, -0.002)   # W bounds for the commanded tip [m]
    workspace_hi: tuple = (0.06, 0.05, 0.08)


@dataclass(frozen=True)
class Measurement:
    t: float
    tip_fk_W: np.ndarray                 # tip from FK through the arm calibration (no deflection)
    fz: float                            # calibrated vertical force on the sponge [N] (+ = pressing)
    tip_vis_W: np.ndarray | None = None  # stereo tip estimate, when the marker was seen this tick


@dataclass
class CutController:
    a_xy: np.ndarray
    b_xy: np.ndarray
    surface: Plane
    force_cal: ForceCalibration
    compliance: float = 0.0              # [m/N]
    params: CutParams = field(default_factory=CutParams)

    def __post_init__(self):
        self.a_xy, self.b_xy = np.asarray(self.a_xy, float), np.asarray(self.b_xy, float)
        d = self.b_xy - self.a_xy
        self.length = float(np.linalg.norm(d))
        if self.length < 0.003:
            raise ValueError("A and B are closer than 3 mm")
        self.u = d / self.length
        self.phase = Phase.APPROACH
        self.surface_dz = 0.0            # contact re-anchoring of the calibrated plane
        self.bias = np.zeros(3)          # vision bias observer
        self.s = 0.0
        self.ref = None                  # current reference tip position in W (before compensation)
        self.t_phase = None
        self.reason = ""
        self.aborting = False
        self.fit_z, self.fit_f = [], []
        self.surface_fit_result: dict | None = None
        self.log: list[dict] = []

    # ---------------------------------------------------------------- helpers
    def surf(self, xy) -> float:
        return float(self.surface.z(xy[0], xy[1])) + self.surface_dz

    def yaw(self) -> float:
        """Blade heading: cutting edge along A->B."""
        return float(np.arctan2(self.u[1], self.u[0]))

    def _toward(self, goal: np.ndarray, v: float, dt: float) -> bool:
        d = goal - self.ref
        n = np.linalg.norm(d)
        if n <= v * dt:
            self.ref = goal.copy()
            return True
        self.ref = self.ref + d / n * v * dt
        return False

    def _set(self, phase: Phase, t: float, reason: str = ""):
        self.phase, self.t_phase = phase, t
        if reason:
            self.reason = reason

    # ---------------------------------------------------------------- tick
    def step(self, m: Measurement, dt: float) -> np.ndarray:
        p = self.params
        if not (np.isfinite(m.fz) and np.all(np.isfinite(m.tip_fk_W))):
            # bad sensor data: never use it; go straight to retract from the last good reference
            if self.ref is None:
                raise ValueError("first measurement is not finite")
            if self.phase not in (Phase.RETRACT, Phase.DONE, Phase.ABORTED):
                self._set(Phase.RETRACT, m.t, "non-finite measurement")
                self.aborting = True
            m = Measurement(m.t, self.log[-1]["tip_est"] - self.bias if self.log else self.ref, 0.0, None)
        fz = float(m.fz)
        defl = np.array([0.0, 0.0, self.compliance * fz]) if p.use_compliance else np.zeros(3)
        tip_model = m.tip_fk_W + defl                     # where we believe the tip is
        if p.use_vision and m.tip_vis_W is not None and np.all(np.isfinite(m.tip_vis_W)):
            self.bias += p.vision_alpha * (m.tip_vis_W - (tip_model + self.bias))
            self.bias = np.clip(self.bias, -p.vision_max_bias, p.vision_max_bias)
        tip_est = tip_model + self.bias
        if self.ref is None:
            self.ref = tip_est.copy()
            self.t_phase = m.t
        if fz > p.f_abort and self.phase not in (Phase.RETRACT, Phase.DONE, Phase.ABORTED):
            self._set(Phase.RETRACT, m.t, f"force {fz:.2f} N > f_abort")
            self.aborting = True
            self.ref = self.ref.copy()

        above_a = np.r_[self.a_xy, self.surf(self.a_xy) + p.clearance]
        if self.phase == Phase.APPROACH:
            if self._toward(above_a, p.v_approach, dt):
                self._set(Phase.SEARCH, m.t)
        elif self.phase == Phase.SEARCH:
            at_surface = p.dry_run and self.ref[2] <= self.surf(self.a_xy)
            if fz > p.f_contact or at_surface:
                # free surface = contact tip height + indentation the foam law predicts at f_contact
                z_c = tip_est[2] + (0.0 if at_surface else min(self.force_cal.indentation(fz), p.max_contact_indent))
                self.surface_dz = z_c - float(self.surface.z(*self.a_xy))
                self.ref = np.r_[self.ref[:2], tip_est[2]]
                self._set(Phase.PLUNGE, m.t)
            else:
                self.ref = self.ref + np.array([0, 0, -p.v_search * dt])
                if self.ref[2] < self.surface.z(*self.a_xy) - p.search_limit:
                    self._set(Phase.RETRACT, m.t, "no contact found")
                    self.aborting = True
        elif self.phase == Phase.PLUNGE:
            if p.surface_fit and self.surface_fit_result is None:
                self._collect_fit(tip_est[2], fz)
            goal = np.r_[self.a_xy, self.surf(self.a_xy) - p.depth]
            if self._toward(goal, p.v_plunge, dt):
                self._set(Phase.CUT, m.t)
        elif self.phase == Phase.CUT:
            scale = np.clip((p.f_stop - fz) / (p.f_stop - p.f_slow), 0.2, 1.0)
            self.s = min(self.length, self.s + p.v_cut * scale * dt)
            xy = self.a_xy + self.s * self.u
            self.ref = np.r_[xy, self.surf(xy) - p.depth + self.saw_offset(m.t)]
            if self.s >= self.length:
                self._set(Phase.RETRACT, m.t)
        elif self.phase == Phase.RETRACT:
            goal = np.r_[self.ref[:2], self.surf(self.ref[:2]) + p.clearance]
            if self._toward(goal, p.v_retract, dt):
                self._set(Phase.ABORTED if self.aborting else Phase.DONE, m.t)

        # compensation: put the model tip on the reference
        cmd = self.ref - self.bias - defl
        lo, hi = np.array(p.workspace_lo), np.array(p.workspace_hi)
        if np.any(cmd < lo) or np.any(cmd > hi):
            cmd = np.clip(cmd, lo, hi)
            if self.phase not in (Phase.RETRACT, Phase.DONE, Phase.ABORTED):
                self._set(Phase.RETRACT, m.t, "workspace limit")
                self.aborting = True
        s_proj, lat = project_to_segment(tip_est, np.r_[self.a_xy, 0], np.r_[self.b_xy, 0])
        self.log.append({"t": m.t, "phase": self.phase.value, "fz": fz, "ref": self.ref.copy(), "cmd": cmd,
                         "tip_est": tip_est, "bias": self.bias.copy(), "s": self.s,
                         "depth_est": self.surf(tip_est[:2]) - tip_est[2], "lateral_est": lat,
                         "vis": m.tip_vis_W is not None})
        return cmd

    def saw_offset(self, t: float) -> float:
        """Height of the knife above the cut depth during CUT: 0 at the bottom of each stroke."""
        p = self.params
        if p.saw_stroke <= 0 or self.phase != Phase.CUT:
            return 0.0
        return 0.5 * p.saw_stroke * (1.0 - np.cos(2 * np.pi * p.saw_hz * (t - self.t_phase)))

    def _collect_fit(self, z: float, fz: float) -> None:
        """Online surface estimate: fit F = k (z0 - z)^n to the plunge samples, re-anchor at z0."""
        p = self.params
        if fz <= p.fit_f_max:
            self.fit_z.append(z)
            self.fit_f.append(fz)
            return
        z_arr, f_arr = np.array(self.fit_z), np.array(self.fit_f)
        res = {"n_samples": len(z_arr), "used": False}
        if len(z_arr) >= 10 and np.ptp(z_arr) >= p.fit_min_span:
            z_c = self.surf(self.a_xy)
            n0 = float(self.force_cal.stiffness_n)
            k0 = max(f_arr.max(), 1e-3) / max(z_c - z_arr.min(), 1e-4) ** n0

            def r(x):
                z0, logk, n = x
                return np.exp(logk) * np.clip(z0 - z_arr, 0, None) ** n - f_arr

            n0 = float(np.clip(n0, 0.6, 2.9))
            try:
                sol = least_squares(r, [z_c, np.log(k0), n0], bounds=([z_c - 0.003, -10, 0.5], [z_c + 0.003, 20, 3.0]))
            except (ValueError, np.linalg.LinAlgError) as e:     # a failed fit must never stop the cut
                res["error"] = str(e)
                self.surface_fit_result = res
                return
            z0, logk, n = sol.x
            rms = float(np.sqrt(np.mean(sol.fun ** 2)))
            res.update({"z0": float(z0), "k": float(np.exp(logk)), "n": float(n), "rms_N": rms,
                        "shift_mm": (z0 - z_c) * 1e3})
            if rms < 0.05 and abs(z0 - z_c) < 0.002:
                self.surface_dz += z0 - z_c
                res["used"] = True
        self.surface_fit_result = res

    @property
    def finished(self) -> bool:
        return self.phase in (Phase.DONE, Phase.ABORTED)
