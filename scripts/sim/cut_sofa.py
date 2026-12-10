"""Closed-loop cut A -> B in the SOFA sponge twin (sofa-force-twin rig physics, kerf cutting).

The loop, every 10 ms SOFA step:
  SOFA blade wrench + load cells  ->  simulated raw channels  ->  calibrated Fz
  virtual cutter arm (FK error, compliance)  ->  measured_cp  ->  calibrated FK tip in W
  rendered stereo pair (every 3rd step)  ->  yellow marker  ->  stereo tip estimate in W
  CutController.step  ->  tip target in W  ->  world_to_base  ->  servo_cp
  virtual arm true pose (+ deflection under the SOFA force)  ->  SOFA knife target

Cutting removes material (sofa_kerf.py): the knife saws through a kerf column of the FEM mesh
and the slot stays open. The column is fixed at x = const, so A and B must share x.

Needs the `sofa-twin` conda env (see README) and a calibration from calibrate_sim.py.

    python scripts/sim/cut_sofa.py --calib outputs/sim_calib/rig_calibration.json --out outputs/cut_sofa
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOFA_TWIN = Path(os.environ.get("SOFA_TWIN", ROOT.parent / "sofa-force-twin"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOFA_TWIN / "scenes"))

import rig_tools
import Sofa
import Sofa.Core
import Sofa.Simulation
import tools
from sofa_kerf import KerfCutRecorder, refine_mesh_z

from cutrig.calibration import RigCalibration
from cutrig.config import DEFAULT_HSV
from cutrig.controller import CutController, CutParams, Measurement, Phase
from cutrig.geometry import apply_T, make_T
from cutrig.sim.truth import default_truth
from cutrig.sim.virtual_rig import (
    TOOL_MARKER_BGR,
    LoadCells,
    StereoRenderer,
    VirtualArm,
    tool_pose_W,
)
from cutrig.vision import HSVRange, locate_blobs

DT = rig_tools.DT
TOP = rig_tools.TOP
VISION_EVERY = 3


class Loop:
    """Glue between SOFA, the virtual hardware and the controller."""

    def __init__(self, cal: RigCalibration, truth, ctrl: CutController, use_vision: bool, seed: int):
        self.cal, self.truth, self.ctrl = cal, truth, ctrl
        rng = np.random.default_rng(seed)
        self.arm = VirtualArm(truth.arms["cutter"], rng)
        self.cells = LoadCells(truth, rng)
        self.renderer = StereoRenderer(truth, seed=seed) if use_vision else None
        self.hsv = HSVRange.from_json(DEFAULT_HSV["marker_cutter"])
        self.acal = cal.arms["cutter"]
        self.arm.set_tool(self.acal.tool_offset_E)
        start = np.r_[ctrl.a_xy, TOP + 0.015]
        self.arm.place_true(tool_pose_W(start, truth.arms["cutter"].rcm_W))
        self.R_B_E = self.arm.measured_cp()[:3, :3]
        self.target_true = self.arm.true_pose_W()[:3, 3]
        self.tare, self.k = [], 0
        self.fz_offset = 0.0
        self.settle_steps = 30
        self.log = {"t": [], "tip_true": [], "target_true": [], "fz": [], "fz_true": [], "vis_err": []}
        self.record_dir, self.record_every = None, 4      # video recording (--record)
        self.rec = {"t": [], "pos": [], "blade_pose": [], "logstep": [], "phase": [], "fz": [], "tip_true": [],
                    "tip_est": [], "vis": [], "depth_est": [], "s": []}
        self.last_vis = np.full(3, np.nan)

    def record(self, recorder, tip_true, fz):
        import cv2
        e = self.ctrl.log[-1] if self.ctrl.log else None
        r = self.rec
        r["t"].append(recorder.getContext().getTime())
        r["pos"].append(np.array(recorder.sponge.position.value, np.float32))
        r["blade_pose"].append(np.asarray(recorder.log["blade_pose"][-1]))
        r["logstep"].append(len(recorder.log["t"]))
        r["phase"].append(e["phase"] if e else "SETTLE")
        r["fz"].append(fz)
        r["tip_true"].append(tip_true)
        r["tip_est"].append(e["tip_est"] if e else np.full(3, np.nan))
        r["vis"].append(self.last_vis.copy())
        r["depth_est"].append(e["depth_est"] if e else np.nan)
        r["s"].append(e["s"] if e else 0.0)
        if self.renderer is not None:
            T_true = self.arm.true_pose_W()
            T_true[:3, 3] = tip_true
            L, R = self.renderer.render([(T_true, self.arm.t.marker_E, TOOL_MARKER_BGR["cutter"])])
            n = len(r["t"]) - 1
            for side, img in (("L", L), ("R", R)):
                cv2.imwrite(str(Path(self.record_dir) / f"cam{side}_{n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    def tip_fn(self, t):
        return self.target_true

    def after_step(self, recorder):
        self.k += 1
        lg = recorder.log
        blade_force = np.asarray(lg["blade_force"][-1])           # force the knife applies to the sponge
        pose = np.asarray(lg["blade_pose"][-1])
        tip_true = pose[:3] + tools.matrix_from_quat(pose[3:]) @ tools.KNIFE_TIP
        cells_true = np.asarray(lg["cells"][-1])
        self.arm.force_on_tool_W = -blade_force
        fz_raw = self.cal.force.fz(self.cells.raw_from_cells(cells_true))
        if self.k <= self.settle_steps:                           # re-tare with the tool clear
            self.tare.append(fz_raw)
            self.fz_offset = float(np.mean(self.tare))
            if self.record_dir and self.k % self.record_every == 0:
                self.record(recorder, tip_true, 0.0)
            return
        fz = fz_raw - self.fz_offset
        T_B_E = self.arm.measured_cp()
        tip_fk = self.acal.tip_W(T_B_E)
        vis, vis_err = None, np.full(3, np.nan)
        if self.renderer is not None and self.k % VISION_EVERY == 0:
            T_true = self.arm.true_pose_W()
            T_true[:3, 3] = tip_true                               # SOFA decides where the tip really is
            L, R = self.renderer.render([(T_true, self.arm.t.marker_E, TOOL_MARKER_BGR["cutter"])])
            p = locate_blobs(self.truth.cam, L, R, self.hsv, max_count=1)
            if len(p):
                R_W_E = self.acal.T_W_B[:3, :3] @ T_B_E[:3, :3]
                vis = apply_T(self.cal.T_W_C, p[0]) - R_W_E @ self.acal.marker_offset_E
                vis_err = vis - tip_true
                self.last_vis = vis
        cmd_W = self.ctrl.step(Measurement(recorder.getContext().getTime(), tip_fk, fz, vis), DT)
        self.arm.servo_cp(make_T(self.R_B_E, self.acal.world_to_base(cmd_W)))
        self.target_true = self.arm.true_pose_W()[:3, 3]
        for key, val in (("t", recorder.getContext().getTime()), ("tip_true", tip_true),
                         ("target_true", self.target_true), ("fz", fz), ("fz_true", cells_true.sum()),
                         ("vis_err", vis_err)):
            self.log[key].append(val)
        if self.record_dir and self.k % self.record_every == 0:
            self.record(recorder, tip_true, fz)


def make_recorder(loop: Loop):
    class ClosedLoopRecorder(KerfCutRecorder):
        def onAnimateEndEvent(self, event):
            super().onAnimateEndEvent(event)
            loop.after_step(self)
    return ClosedLoopRecorder


def build(loop: Loop, cut_x: float, yaw: float, f_cut: float | None = None):
    rig_tools.T_GRASP = rig_tools.T_RELEASE = 1e9                 # no grasper in this run
    refine_mesh_z()
    blade = rig_tools.Part("blade", "scalpel", rig_tools.knife_pose(loop.tip_fn, tools.rot_z(yaw)))
    root = Sofa.Core.Node("root")
    rig_tools.createScene(root, [blade], cut_x=cut_x, split=None, recorder=make_recorder(loop), kerf_x=cut_x)
    if f_cut is not None:
        root.controller.f_cut = f_cut
    return root, blade


def kerf_floor_tip(tip: np.ndarray, a_xy: np.ndarray, u: np.ndarray, length: float, bin_len: float = 0.003) -> np.ndarray:
    """Deepest true tip depth per `bin_len` of cut (the floor the sawing knife leaves) [m]."""
    s = (tip[:, :2] - a_xy) @ u
    keep = (s > 0.003) & (s < length - 0.003)
    b = np.floor(s[keep] / bin_len)
    d = TOP - tip[keep, 2]
    return np.array([d[b == k].max() for k in np.unique(b)])


def summarize(loop: Loop, ctrl: CutController, rec, depth: float) -> dict:
    L = {k: np.array(v) for k, v in loop.log.items()}
    phases = np.array([e["phase"] for e in ctrl.log])
    cut = phases == Phase.CUT.value
    tip = L["tip_true"]
    out = {"final_phase": ctrl.phase.value, "reason": ctrl.reason, "surface_dz_mm": ctrl.surface_dz * 1e3,
           "depth_target_mm": depth * 1e3}
    if cut.any():
        d = (TOP - tip[cut, 2]) * 1e3
        lat = np.array([(p[:2] - ctrl.a_xy) @ np.array([-ctrl.u[1], ctrl.u[0]]) for p in tip[cut]]) * 1e3
        s_cut = (tip[cut, :2] - ctrl.a_xy) @ ctrl.u
        steady = (s_cut > 0.003) & (s_cut < ctrl.length - 0.003)
        out.update({
            "tip_depth_mm": {"mean": float(d[steady].mean()), "std": float(d[steady].std()),
                             "min": float(d[steady].min()), "max": float(d[steady].max())},
            "lateral_mm": {"rms": float(np.sqrt(np.mean(lat ** 2))), "max": float(np.abs(lat).max())},
            "start_err_mm": float(np.linalg.norm(tip[cut][0, :2] - ctrl.a_xy) * 1e3),
            "end_err_mm": float(np.linalg.norm(tip[cut][-1, :2] - ctrl.b_xy) * 1e3),
            "fz_cut_N": {"mean": float(L["fz"][cut].mean()), "max": float(L["fz"][cut].max())},
        })
    if cut.any():
        fl = kerf_floor_tip(tip[cut], ctrl.a_xy, ctrl.u, ctrl.length) * 1e3
        out["kerf_floor_tip_mm"] = {"mean": float(fl.mean()), "std": float(fl.std()), "min": float(fl.min()),
                                    "max": float(fl.max())}
    out["kerf"] = rec.kerf_profile(TOP, float(ctrl.a_xy[1]), float(np.sign(ctrl.u[1]) or 1.0))
    ve = L["vis_err"]
    ok = ~np.isnan(ve[:, 0])
    if ok.any():
        out["vision_tip_err_mm"] = {"rms": float(np.sqrt(np.mean(np.sum(ve[ok] ** 2, axis=1))) * 1e3), "n": int(ok.sum())}
    return out


root_rest = None


def main() -> int:
    global root_rest
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=str(ROOT / "outputs/sim_calib/rig_calibration.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/cut_sofa"))
    ap.add_argument("--depth", type=float, default=0.006)
    ap.add_argument("--a", type=float, nargs=2, default=None, help="start xy in W [m] (default: marks of the sim truth)")
    ap.add_argument("--b", type=float, nargs=2, default=None)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-compliance", action="store_true")
    ap.add_argument("--t-max", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--base-shift", type=float, nargs=3, default=None,
                    help="move the cutter arm base by dx dy dz [m] AFTER calibration (bumped arm / drift)")
    ap.add_argument("--no-surface-fit", action="store_true")
    ap.add_argument("--record", action="store_true", help="save frames for scripts/sim/make_video.py")
    ap.add_argument("--f-cut", type=float, default=None, help="knife force that cuts foam [N] (sofa_kerf.py default)")
    ap.add_argument("--saw-stroke", type=float, default=0.0015, help="vertical sawing stroke during CUT [m] (0 = slice)")
    ap.add_argument("--saw-hz", type=float, default=1.5)
    args = ap.parse_args()

    truth = default_truth(args.seed)
    if args.base_shift:
        truth.arms["cutter"].T_W_B = truth.arms["cutter"].T_W_B.copy()
        truth.arms["cutter"].T_W_B[:3, 3] += np.array(args.base_shift)
    cal = RigCalibration.load(args.calib)
    a = np.array(args.a) if args.a else truth.mark_a
    b = np.array(args.b) if args.b else truth.mark_b
    if abs(a[0] - b[0]) > 1e-6:
        raise SystemExit("SOFA twin cuts only along a split plane x = const: A and B need the same x")
    params = CutParams(depth=args.depth, v_search=0.004, v_plunge=0.003, v_cut=0.005, v_retract=0.01,
                       use_vision=not args.no_vision, use_compliance=not args.no_compliance,
                       surface_fit=not args.no_surface_fit, saw_stroke=args.saw_stroke, saw_hz=args.saw_hz)
    ctrl = CutController(a, b, cal.surface, cal.force, cal.force.compliance.get("cutter", 0.0), params)
    loop = Loop(cal, truth, ctrl, use_vision=not args.no_vision, seed=args.seed)
    if args.record:
        loop.record_dir = Path(args.out) / "frames"
        loop.record_dir.mkdir(parents=True, exist_ok=True)
    root, blade = build(loop, float(a[0]), ctrl.yaw(), f_cut=args.f_cut)
    Sofa.Simulation.init(root)
    root.controller.setup(root.Sponge)
    root_rest = np.array(root.Sponge.dofs.rest_position.value)
    rec = root.controller
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    n = int(args.t_max / DT)
    for k in range(n):
        Sofa.Simulation.animate(root, DT)
        if k % 50 == 0 and ctrl.log:
            e = ctrl.log[-1]
            print(f"t={k * DT:5.2f}s {e['phase']:8s} fz={e['fz']:+.2f}N s={e['s'] * 1e3:5.1f}mm "
                  f"depth_est={e['depth_est'] * 1e3:5.2f}mm cells_cut={rec.log['cells_cut'][-1] if rec.log['cells_cut'] else 0} "
                  f"[{time.time() - t0:.0f}s wall]", flush=True)
        if ctrl.finished:
            break
    res = summarize(loop, ctrl, rec, args.depth)
    res["wall_s"] = time.time() - t0
    res["flags"] = {"vision": not args.no_vision, "compliance": not args.no_compliance,
                    "surface_fit": not args.no_surface_fit, "base_shift": args.base_shift,
                    "f_cut": rec.f_cut, "saw_stroke": args.saw_stroke, "saw_hz": args.saw_hz}
    res["surface_fit"] = ctrl.surface_fit_result
    print(json.dumps(res, indent=1))
    Path(args.out, "result.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(Path(args.out, "run.npz"), **{k: np.array(v) for k, v in loop.log.items()},
                        ctrl_t=np.array([e["t"] for e in ctrl.log]), ctrl_phase=np.array([e["phase"] for e in ctrl.log]),
                        ctrl_ref=np.array([e["ref"] for e in ctrl.log]), ctrl_cmd=np.array([e["cmd"] for e in ctrl.log]),
                        ctrl_bias=np.array([e["bias"] for e in ctrl.log]), ctrl_s=np.array([e["s"] for e in ctrl.log]),
                        tets0=rec.tets0, tet_step=rec.tet_step, rest=root_rest, a=a, b=b, top=TOP, depth=args.depth,
                        pos_final=np.array(root.Sponge.dofs.position.value))
    if args.record:
        np.savez_compressed(Path(args.out, "record.npz"), **{k: np.array(v) for k, v in loop.rec.items()},
                            tets=rec.tets0, tet_step=rec.tet_step, rest=root_rest, kerf_x=float(a[0]),
                            cell_y=np.array([c["y"] for c in rec.cells]), cell_z=np.array([c["z"] for c in rec.cells]),
                            cell_step=rec.cell_step, a=a, b=b,
                            top=TOP, depth=args.depth, knife_tip=tools.KNIFE_TIP,
                            scalpel_pts=tools.mesh("scalpel", "vis")[0], scalpel_tris=tools.mesh("scalpel", "vis")[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
