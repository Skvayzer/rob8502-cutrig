"""Safety layer for the real arms: every arm command of every script passes through here.

``SafeRig`` wraps any RigIO (ROS2 testbed or simulator) and replaces each arm with a ``SafeArm``
that checks each ``servo_cp`` before sending it. A refused command raises ``SafetyError`` and is
not sent; the cut (``run_cut``) and the procedures then lift the tool out slowly, which these
same checks allow.

Checks (limits: ``SafetyLimits``, config section "safety")
  always     finite rotation + position; step from the last command (or from the measured pose
             after a pause) <= step_max and <= rot_max_deg; speed <= v_max, turn rate <= w_max_deg
             (with loop-jitter tolerance); tracking: while commands stream, the measured pose
             must stay within track_max of the last command, else the arm is blocked, disabled,
             in another frame or in other units -> latched fault, every later command refused
  before     tip inside a box of +-prereg_box around the pose the arm had at start (base frame)
  arm registration
  after      tip inside the work box (sponge footprint + box_margin, up to z_above over the top)
             or near its start pose; never below the floor: top - floor_below_top over the
             sponge, top + side_clearance beside it (the knife cannot reach the plate); tips of
             two registered arms at least min_tip_distance apart
  force      summed load cells > f_max (after force calibration): only upward moves pass
  tool       the registration holds exactly at the touch orientation; turned by R, an uncertain
             tool length moves the real tip by (R - R_ref) eps. Orientations whose 3-sigma tip
             error exceeds tool_err_max are refused (turning back and straight-up moves pass):
             with tilted corner touches this allows any turn the cut needs, without them almost
             none. set_tool() changes the tool point (the arm driver's software TCP).
Region checks (box, floor, distance) let through any move that does not make the violation
worse, so an arm that starts outside can always be brought back.

shadow=True: nothing is sent to the arms; ``measured_cp`` returns the last commanded pose (a
perfect virtual arm), so a procedure runs on the real cameras and load cells without motion.

console=True: operator tasks are answered on the terminal; while one is open the operator can
type ``s`` (status: force, tip position, sticker seen) or ``j <x|y|z> <mm>`` (jog the arm of the
task, in W once the arm is registered or its axes are known from the jog test).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, fields

import numpy as np

from .calibration import ArmCalibration, ForceCalibration, RigCalibration
from .geometry import apply_T, make_T
from .io.base import SafetyError, tool_frame
from .sponge_pose import SpongeModel

DT = 0.01
PROMPT = ">>> [ENTER] done | s status | j <x|y|z> <mm> jog | q abort"


class OperatorAbort(KeyboardInterrupt):
    """The operator typed q at a prompt (handled like Ctrl-C: tool lifted out, script stops)."""


@dataclass(frozen=True)
class SafetyLimits:
    v_max: float = 0.02                 # tool-tip speed [m/s]
    w_max_deg: float = 30.0             # tool turn rate [deg/s]
    step_max: float = 0.002             # largest single command step [m]
    rot_max_deg: float = 3.0            # largest single command rotation [deg]
    track_max: float = 0.004            # measured vs last command while streaming [m]
    f_max: float = 4.0                  # summed load cells [N]: above, only upward moves
    prereg_box: float = 0.10            # box half-size around the start pose before registration [m]
    box_margin: float = 0.04            # work box: sponge footprint + this in x and y [m]
    z_above: float = 0.08               # work box top above the sponge top [m]
    floor_below_top: float = 0.012      # lowest commanded tip over the sponge, below its top [m]
    side_clearance: float = 0.002       # beside the sponge the tip stays this far above the top [m]
    home_radius: float = 0.015          # always allowed around the start pose [m]
    min_tip_distance: float = 0.02      # between the tips of two registered arms [m]
    stream_window: float = 0.25         # commands closer in time than this form one stream [s]
    jog_max: float = 0.005              # largest operator jog [m]
    tool_err_max: float = 0.004         # 3-sigma tip error allowed from the tool-length uncertainty [m]
                                        # (the floor leaves 9 mm above the plate under a 21 mm sponge)

    @staticmethod
    def from_json(d: dict | None) -> SafetyLimits:
        names = {f.name for f in fields(SafetyLimits)}
        d = {k: v for k, v in (d or {}).items() if not k.startswith("_")}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown keys in the safety config: {sorted(unknown)}")
        lim = SafetyLimits(**{k: float(v) for k, v in d.items()})
        bad = [f.name for f in fields(lim) if not getattr(lim, f.name) > 0]
        if bad:
            raise ValueError(f"safety limits must be > 0: {bad}")
        return lim


def rotation_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0)))


def _box_dist(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - p, p - hi))))


class SafeArm:
    """ArmIO with the checks of the module docstring. Same interface as the wrapped arm."""

    def __init__(self, rig: SafeRig, name: str, arm):
        self.rig, self.name, self.arm = rig, name, arm
        lim = rig.limits
        self.v_max, self.w_max = lim.v_max, np.radians(lim.w_max_deg)      # read by servo_path
        self.T_start = arm.measured_cp()
        self.acal: ArmCalibration | None = None
        self.last_cmd: np.ndarray | None = None
        self.t_last = -np.inf
        self.fault = ""
        self.virtual: np.ndarray | None = None
        self.n_sent = 0
        self.min_z_W = np.inf

    # ------------------------------------------------------------ interface
    def measured_cp(self) -> np.ndarray:
        if self.rig.shadow and self.virtual is not None:
            return self.virtual.copy()
        return self.arm.measured_cp()

    def servo_cp(self, T_B_E: np.ndarray) -> None:
        T = np.array(T_B_E, float)
        try:
            self._check(T)
        except SafetyError as e:
            self.rig.refusals.append({"t": self.rig.now(), "arm": self.name, "reason": str(e)})
            raise
        if self.rig.shadow:
            self.virtual = T.copy()
        else:
            self.arm.servo_cp(T)
        self.last_cmd, self.t_last = T, self.rig.now()
        self.n_sent += 1
        if self.acal is not None:
            self.min_z_W = min(self.min_z_W, float(self.to_W(T[:3, 3])[2]))

    def reset_fault(self) -> None:
        self.fault, self.last_cmd = "", None

    def command_origin(self) -> np.ndarray | None:
        """The last commanded pose while commands stream (a new path should continue from it)."""
        if self.last_cmd is not None and self.rig.now() - self.t_last <= self.rig.limits.stream_window:
            return self.last_cmd.copy()
        return None

    @property
    def tool_E(self) -> np.ndarray:
        return np.array(getattr(self.arm, "tool_E", np.zeros(3)), float)

    def set_tool(self, d_E) -> None:
        """Move the tool point of the arm driver (software TCP); poses are re-expressed with it."""
        fn = getattr(self.arm, "set_tool", None)
        if fn is None:
            raise SafetyError(f"{self.name}: the arm driver has no tool setting (set_tool)")
        shift = np.asarray(d_E, float) - self.tool_E
        fn(d_E)
        self.T_start = tool_frame(self.T_start, shift)
        if self.virtual is not None:
            self.virtual = tool_frame(self.virtual, shift)
        self.last_cmd = None                  # next command is checked against the measured pose

    # ------------------------------------------------------------ frames
    def to_W(self, p_B: np.ndarray) -> np.ndarray:
        p = apply_T(self.acal.T_W_B, p_B)
        return p + self.acal.correct(p)

    # ------------------------------------------------------------ checks
    def _check(self, T: np.ndarray) -> None:
        lim, name = self.rig.limits, self.name
        if self.fault:
            raise SafetyError(f"{name}: faulted ({self.fault}); commands refused until the fault is reset")
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise SafetyError(f"{name}: malformed or non-finite pose refused")
        R = T[:3, :3]
        if np.abs(R.T @ R - np.eye(3)).max() > 1e-4 or np.linalg.det(R) < 0:
            raise SafetyError(f"{name}: orientation is not a rotation matrix")
        now = self.rig.now()
        meas = self.measured_cp()
        streaming = self.last_cmd is not None and now - self.t_last <= lim.stream_window
        if streaming and not self.rig.shadow:
            lag = float(np.linalg.norm(meas[:3, 3] - self.last_cmd[:3, 3]))
            if lag > lim.track_max:
                self.fault = (f"arm not following: measured {lag * 1e3:.1f} mm from the last command "
                              "(blocked? disabled? wrong frame or units?)")
                raise SafetyError(f"{name}: {self.fault}")
        ref = self.last_cmd if streaming else meas
        step = float(np.linalg.norm(T[:3, 3] - ref[:3, 3]))
        ang = rotation_angle(ref[:3, :3], R)
        if step > lim.step_max:
            raise SafetyError(f"{name}: step {step * 1e3:.2f} mm > {lim.step_max * 1e3:.1f} mm")
        if np.degrees(ang) > lim.rot_max_deg:
            raise SafetyError(f"{name}: rotation {np.degrees(ang):.1f} deg > {lim.rot_max_deg} deg in one command")
        if streaming:
            dt = max(now - self.t_last, DT)
            if step > 1.5 * self.v_max * dt + 5e-5:
                raise SafetyError(f"{name}: speed {step / dt * 1e3:.0f} mm/s > {self.v_max * 1e3:.0f} mm/s")
            if ang > 1.5 * self.w_max * dt + 1e-3:
                raise SafetyError(f"{name}: turn rate {np.degrees(ang / dt):.0f} deg/s > {lim.w_max_deg:.0f} deg/s")
        if self.acal is not None and self.acal.R_ref_B is not None:
            e_new, e_ref = self.acal.tool_tip_error(R), self.acal.tool_tip_error(ref[:3, :3])
            dp_W = self.acal.T_W_B[:3, :3] @ (T[:3, 3] - ref[:3, 3])
            up = ang < np.radians(0.1) and dp_W[2] > 0.7 * float(np.linalg.norm(dp_W))     # mostly upward, no turn
            if e_new > lim.tool_err_max and not (e_new < e_ref - 1e-9 or up):
                raise SafetyError(f"{name}: instrument turned {np.degrees(rotation_angle(self.acal.R_ref_B, R)):.0f} deg "
                                  f"from its touch orientation: tip uncertain by {e_new * 1e3:.1f} mm (tool length "
                                  f"+-{self.acal.tool_sigma * 1e3:.1f} mm); turn back or calibrate with tilted touches")
        for label, viol in self.rig.regions(self):
            before, after = viol(ref[:3, 3]), viol(T[:3, 3])
            if after > 1e-6 and after > before + 1e-6:
                raise SafetyError(f"{name}: {label} ({after * 1e3:.1f} mm outside)")
        fz = self.rig.fz()
        if fz is not None and fz > lim.f_max:
            if self.acal is None:
                raise SafetyError(f"{name}: load cells {fz:.2f} N > {lim.f_max} N and the arm is not "
                                  "registered: no move allowed, take over by hand")
            dz = float((self.acal.T_W_B[:3, :3] @ (T[:3, 3] - ref[:3, 3]))[2])
            if dz < -1e-7:
                raise SafetyError(f"{name}: load cells {fz:.2f} N > {lim.f_max} N: only upward moves allowed")


class SafeRig:
    """RigIO whose arms are SafeArms (see the module docstring)."""

    def __init__(self, rig, limits: SafetyLimits | None = None, sponge: SpongeModel | None = None,
                 cal: RigCalibration | None = None, shadow: bool = False, console: bool = False,
                 jog_R_W_B: dict[str, np.ndarray] | None = None):
        self.rig = rig
        self.limits = limits or SafetyLimits()
        self.sponge = sponge or SpongeModel()
        if self.limits.floor_below_top > self.sponge.size[2] - 0.003:
            raise ValueError(f"safety.floor_below_top {self.limits.floor_below_top * 1e3:.0f} mm leaves less than "
                             f"3 mm above the plate under a {self.sponge.size[2] * 1e3:.0f} mm sponge")
        self.shadow, self.console = shadow, console
        self.stereo, self.force = rig.stereo, rig.force
        self.refusals: list[dict] = []
        self.force_cal: ForceCalibration | None = None
        self.f0 = 0.0
        self.notes: list[str] = []
        self.jog_R_W_B = dict(jog_R_W_B or {})
        self.T_W_C = None if cal is None else cal.T_W_C
        self.arms = {k: SafeArm(self, k, a) for k, a in rig.arms.items()}
        if cal is not None:
            if cal.force is not None and cal.force.gains is not None:
                self.on_calibration("force", None, cal.force)
            for k, a in cal.arms.items():
                if k in self.arms and a.stats.get("status") != "FAIL":
                    self.arms[k].set_tool(a.tool_offset_E)
                    self.on_calibration("arm", k, a)

    # ------------------------------------------------------------ RigIO
    def now(self) -> float:
        return self.rig.now()

    def step(self, dt: float) -> None:
        self.rig.step(dt)

    def operator(self, task: dict) -> None:
        announce = getattr(self.rig, "announce", None)
        if announce is not None:
            announce(task)
        if not self.console:
            self.rig.operator(task)
            return
        print(f"\n>>> {task.get('text', task)}", flush=True)
        while True:
            print(PROMPT, flush=True)
            line = input().strip()
            if line == "":
                return
            if line.lower() == "q":
                raise OperatorAbort("operator abort")
            try:
                if line.lower() == "s":
                    print(self.status_text(task.get("arm")), flush=True)
                elif line.lower().startswith("j"):
                    self.jog_command(task.get("arm"), line)
                else:
                    print("    ? unknown input", flush=True)
            except SafetyError as e:
                print(f"    REFUSED: {e}", flush=True)

    # ------------------------------------------------------------ calibration hook
    def on_calibration(self, kind: str, name: str | None, value) -> None:
        """Called by the procedure (duck-typed) as soon as a step has a result."""
        if kind == "camera":
            self.T_W_C = value
        elif kind == "force":
            self.force_cal = value
            vals = [value.fz(self.rig.force.read()) for _ in range(10)]
            f0 = float(np.mean(vals))
            if abs(f0) > 0.5:
                self.notes.append(f"load cells read {f0:+.2f} N at the force check baseline: something on the sponge? "
                                  "baseline not applied")
                f0 = 0.0
            self.f0 = f0
        elif kind == "arm" and name in self.arms:
            self.arms[name].acal = value

    def fz(self) -> float | None:
        if self.force_cal is None:
            return None
        return float(self.force_cal.fz(self.rig.force.read())) - self.f0

    # ------------------------------------------------------------ regions
    def top(self) -> float:
        return float(self.sponge.size[2])

    def regions(self, arm: SafeArm):
        lim = self.limits
        p0 = arm.T_start[:3, 3]
        if arm.acal is None:
            lo, hi = p0 - lim.prereg_box, p0 + lim.prereg_box
            return [("outside the box around the start pose (arm not registered yet)",
                     lambda p: _box_dist(p, lo, hi))]
        lx, ly = self.sponge.size[0] / 2, self.sponge.size[1] / 2
        top = self.top()
        lo = np.array([-lx - lim.box_margin, -ly - lim.box_margin, top - lim.floor_below_top])
        hi = np.array([lx + lim.box_margin, ly + lim.box_margin, top + lim.z_above])
        home = lambda p: max(0.0, float(np.linalg.norm(p - p0)) - lim.home_radius)

        def work(p):
            return min(_box_dist(arm.to_W(p), lo, hi), home(p))

        def floor(p):
            q = arm.to_W(p)
            over = abs(q[0]) <= lx + 1e-3 and abs(q[1]) <= ly + 1e-3
            z_min = top - lim.floor_below_top if over else top + lim.side_clearance
            return min(max(0.0, z_min - q[2]), home(p))

        out = [("below the floor", floor), ("outside the work box over the sponge", work)]
        for other in self.arms.values():
            if other is arm or other.acal is None:
                continue
            q = other.acal.tip_W(other.measured_cp())
            out.append((f"closer than {lim.min_tip_distance * 1e3:.0f} mm to the {other.name} tip",
                        lambda p, q=q: max(0.0, lim.min_tip_distance - float(np.linalg.norm(arm.to_W(p) - q)))))
        return out

    # ------------------------------------------------------------ operator helpers
    def jog_frame(self, name: str) -> tuple[str, np.ndarray]:
        """(frame name, R_B_frame): jog axes. W once registered or known from the jog test."""
        arm = self.arms[name]
        if arm.acal is not None:
            return "W", arm.acal.T_W_B[:3, :3].T
        if name in self.jog_R_W_B:
            return "W (axes from the jog test)", np.asarray(self.jog_R_W_B[name]).T
        return "base", np.eye(3)

    def jog_command(self, name: str | None, line: str) -> None:
        if name is None or name not in self.arms:
            print("    no arm for this task", flush=True)
            return
        parts = line.split()
        if len(parts) != 3 or parts[1].lower() not in ("x", "y", "z"):
            print("    usage: j <x|y|z> <mm>   e.g. j z -0.5", flush=True)
            return
        mm = float(parts[2])
        if not np.isfinite(mm) or abs(mm) * 1e-3 > self.limits.jog_max:
            print(f"    jog limited to {self.limits.jog_max * 1e3:.0f} mm", flush=True)
            return
        frame, R_B_F = self.jog_frame(name)
        self.jog(name, R_B_F @ (np.eye(3)["xyz".index(parts[1].lower())] * mm * 1e-3))
        print(f"    jogged {mm:+.2f} mm along {parts[1]} ({frame})", flush=True)

    def jog(self, name: str, d_B: np.ndarray, speed: float = 0.003) -> None:
        from .procedure import servo_path
        arm = self.arms[name]
        T = arm.measured_cp()
        servo_path(self, arm, T, make_T(T[:3, :3], T[:3, 3] + d_B), speed=speed)
        self.step(0.2)

    def status_text(self, name: str | None) -> str:
        out = []
        fz = self.fz()
        out.append("    Fz " + ("n/a (no force calibration)" if fz is None else f"{fz:+.3f} N"))
        if name in self.arms:
            arm = self.arms[name]
            T = arm.measured_cp()
            out.append(f"    {name} FK tip (base) {np.round(T[:3, 3] * 1e3, 1)} mm")
            if arm.acal is not None:
                out.append(f"    {name} tip (W) {np.round(arm.acal.tip_W(T) * 1e3, 1)} mm")
        return "\n".join(out)

    def report(self) -> dict:
        return {"shadow": self.shadow, "refusals": self.refusals, "notes": self.notes,
                "arms": {k: {"commands": a.n_sent, "fault": a.fault,
                             "min_tip_z_W_mm": None if not np.isfinite(a.min_z_W) else a.min_z_W * 1e3}
                         for k, a in self.arms.items()}}


def save_report(rig: SafeRig, path) -> None:
    from pathlib import Path
    Path(path).write_text(json.dumps(rig.report() | {"time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1,
                                     default=float))
