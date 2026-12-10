"""Calibrate the real testbed over ROS2 (stereo camera, both arms, load cells, sponge, foam).

Before: source ROS2, start the arm drivers (CRTK topics), the stereo driver and the load-cell
publisher; fill config/rig_real.json (incl. sponge size) and the given stereo file. No fiducials needed.
Jog each arm by teleoperation to ~4 cm above the sponge centre before its sweep step.

    python scripts/real/calibrate.py                       # all steps, operator prompts
    python scripts/real/calibrate.py --step camera         # redo one step, merge into the map
    python scripts/real/calibrate.py --step arm --arm cutter
    python scripts/real/calibrate.py --step force | surface

Result: config/rig_calibration.json (+ timestamped copy and the raw observations under
outputs/calib/<time>/). Accept: camera < 1 mm, arms < 1.5 mm, surface < 1 mm RMS (report).
"""
from __future__ import annotations

import argparse
import json
import pickle
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
signal.signal(signal.SIGINT, signal.default_int_handler)

from cutrig.calibration import ForceCalibration, RigCalibration
from cutrig.config import load_rig_config
from cutrig.procedure import (
    apply_tools,
    calibrate,
    step_arm,
    step_camera,
    step_force,
    step_surface_and_foam,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/rig_real.json"))
    ap.add_argument("--out", default=str(ROOT / "config/rig_calibration.json"))
    ap.add_argument("--step", choices=["all", "camera", "arm", "force", "surface"], default="all")
    ap.add_argument("--arm", default=None, help="arm for --step arm (default: all arms)")
    args = ap.parse_args()

    from cutrig.io.ros2_io import RosRig  # needs a sourced ROS2 environment

    raw, cfg = load_rig_config(args.config)
    sess = ROOT / "outputs" / "calib" / time.strftime("%Y%m%d_%H%M%S")
    sess.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    with RosRig(raw["ros"]) as rig:
        if args.step == "all":
            cal = calibrate(rig, cfg)
        else:
            if not out.exists():
                print(f"{out} missing: run all steps first")
                return 1
            cal = RigCalibration.load(out)
            apply_tools(rig, cal)                      # tool points (instrument tips) from the calibration
            if args.step == "camera":
                cal.T_W_C, cal.stats["camera"] = step_camera(rig, cfg)
            elif args.step == "arm":
                for name in [args.arm] if args.arm else list(rig.arms):
                    cal.arms[name], obs = step_arm(rig, cfg, name, cal.T_W_C)
                    pickle.dump(obs, open(sess / f"arm_{name}_obs.pkl", "wb"))
            elif args.step == "force":
                f = step_force(rig, cfg)
                cal.force = ForceCalibration(f.offsets, f.gains, cal.force.stiffness_k, cal.force.stiffness_n,
                                             cal.force.compliance, f.stats)
            elif args.step == "surface":
                cal.surface, cal.stats["surface"], cal.force = step_surface_and_foam(
                    rig, cfg, cal.arms[cfg.probe_arm], cal.force, cal.T_W_C)
    if args.step in ("arm", "force"):
        msg = (f"--step {args.step} changed the {'arm registration' if args.step == 'arm' else 'cell gains'}; "
               "surface, foam law and compliance were fitted with the old values: run --step surface again")
        cal.warnings.append(msg)
        print("WARNING:", msg)
    cal.sources = {"config": str(args.config), "session": str(sess), "step": args.step}
    cal.save(out)
    cal.save(sess / "rig_calibration.json")
    print(json.dumps({"status": cal.status(), "stats": cal.stats,
                      "arms": {k: v.stats for k, v in cal.arms.items()}, "warnings": cal.warnings}, indent=1))
    print(f"saved {out}")
    return 0 if cal.status() != "FAIL" else 2


if __name__ == "__main__":
    sys.exit(main())
