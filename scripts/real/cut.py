"""Cut the sponge on the real testbed from mark A (green) to mark B (blue) at a set depth.

    python scripts/real/cut.py --dry-run              # whole cut 20 mm above the sponge first
    python scripts/real/cut.py --depth 0.005
    python scripts/real/cut.py --a 0.01 -0.02 --b 0.01 0.02     # manual A/B in W [m], no mark detection

Steps: detect marks with stereo (median of 5 pairs) -> save an overlay image -> operator
confirms -> fly above A, tare, run the controller (contact search, plunge, cut, retract).
Log: outputs/cuts/<time>/{marks.json, overlay.png, log.npz, result.json}.
Stop: Ctrl-C lifts the tool out (or use the arm's e-stop / the console clutch).
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
signal.signal(signal.SIGINT, signal.default_int_handler)

from cutrig.calibration import RigCalibration
from cutrig.config import load_rig_config
from cutrig.controller import CutParams
from cutrig.geometry import apply_T, inv_T
from cutrig.marks import find_marks
from cutrig.run_cut import run_cut
from cutrig.vision import HSVRange


def overlay(img, cam, T_W_C, a_W, b_W):
    T_C_W = inv_T(T_W_C)
    uv = cam.project(apply_T(T_C_W, np.array([a_W, b_W])))
    out = img.copy()
    pa, pb = (tuple(np.round(p).astype(int)) for p in uv)
    cv2.line(out, pa, pb, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(out, pa, 8, (0, 255, 0), 2)
    cv2.circle(out, pb, 8, (255, 0, 0), 2)
    cv2.putText(out, "A", (pa[0] + 10, pa[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(out, "B", (pb[0] + 10, pb[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/rig_real.json"))
    ap.add_argument("--calib", default=str(ROOT / "config/rig_calibration.json"))
    ap.add_argument("--depth", type=float, default=None, help="cut depth [m] (default: config cut.depth)")
    ap.add_argument("--a", type=float, nargs=2)
    ap.add_argument("--b", type=float, nargs=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()

    from cutrig.io.ros2_io import RosRig

    raw, cfg = load_rig_config(args.config)
    cal = RigCalibration.load(args.calib)
    if cal.status() == "FAIL":
        print("calibration status FAIL: recalibrate first")
        return 2
    params = replace(CutParams(), **raw.get("cut", {}), use_vision=not args.no_vision)
    if args.depth is not None:
        params = replace(params, depth=args.depth)
    hsv = raw["hsv"]
    sess = ROOT / "outputs" / "cuts" / time.strftime("%Y%m%d_%H%M%S")
    sess.mkdir(parents=True, exist_ok=True)
    with RosRig(raw["ros"]) as rig:
        frames = [rig.stereo.grab()[:2] for _ in range(5)]
        if args.a and args.b:
            a_W = np.r_[args.a, cal.surface.z(*args.a)]
            b_W = np.r_[args.b, cal.surface.z(*args.b)]
        else:
            m = find_marks(cfg.cam, frames, cal.T_W_C, HSVRange.from_json(hsv["mark_A"]),
                           HSVRange.from_json(hsv["mark_B"]), cal.surface)
            a_W, b_W = m.a_W, m.b_W
            (sess / "marks.json").write_text(json.dumps(m.to_json(), indent=1))
        cv2.imwrite(str(sess / "overlay.png"), overlay(frames[-1][0], cfg.cam, cal.T_W_C, a_W, b_W))
        print(f"A = {np.round(a_W * 1e3, 1)} mm, B = {np.round(b_W * 1e3, 1)} mm, "
              f"length {np.linalg.norm(b_W[:2] - a_W[:2]) * 1e3:.1f} mm, depth {params.depth * 1e3:.1f} mm"
              f"{'  [DRY RUN]' if args.dry_run else ''}; overlay: {sess / 'overlay.png'}")
        if not args.yes and input("Cut? [y/N] ").strip().lower() != "y":
            return 1
        ctrl = run_cut(rig, cal, cfg.cam, a_W[:2], b_W[:2], params, HSVRange.from_json(hsv["marker_cutter"]),
                       dry_run=args.dry_run, threaded_vision=True, t_max=120.0)
    res = {"phase": ctrl.phase.value, "reason": ctrl.reason, "surface_dz_mm": ctrl.surface_dz * 1e3,
           "A_W": a_W.tolist(), "B_W": b_W.tolist(), "params": {k: v for k, v in vars(params).items()}}
    (sess / "result.json").write_text(json.dumps(res, indent=1, default=str))
    keys = ("t", "fz", "ref", "cmd", "tip_est", "bias", "s", "depth_est", "lateral_est")
    np.savez_compressed(sess / "log.npz", phase=np.array([e["phase"] for e in ctrl.log]),
                        **{k: np.array([e[k] for e in ctrl.log]) for k in keys})
    print(json.dumps(res, indent=1, default=str))
    return 0 if ctrl.phase.value == "DONE" else 3


if __name__ == "__main__":
    sys.exit(main())
