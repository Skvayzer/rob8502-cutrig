"""Run the full calibration procedure on the virtual rig and score it against ground truth.

Writes config/sim/stereo.json + config/rig_sim.json (rig config for the simulated rig),
outputs/sim_calib/rig_calibration.json (the result) and outputs/sim_calib/report.json.

No fiducials: the camera is located from the sponge (known size). W is then anchored at the
nominal thickness; the virtual sponge is TOP_OFFSET thicker, so the calibrated W sits
TOP_OFFSET above the truth frame and every error is scored in that calibrated frame.

    python scripts/sim/calibrate_sim.py [--seed 7] [--out outputs/sim_calib]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cutrig.config import load_rig_config
from cutrig.geometry import (
    T_error,
    apply_T,
    inv_T,
    make_T,
)
from cutrig.procedure import calibrate
from cutrig.sim.sim_io import VirtualRigIO
from cutrig.sim.truth import SPONGE_SIZE, TOP_OFFSET, default_truth

# truth W -> calibrated W (anchored at the nominal sponge thickness)
T_WCAL_W = make_T(np.eye(3), [0.0, 0.0, -TOP_OFFSET])
from cutrig.sim.virtual_rig import tool_pose_W


def write_sim_config(truth, cfg_dir: Path) -> Path:
    (cfg_dir / "sim").mkdir(parents=True, exist_ok=True)
    truth.cam.save(cfg_dir / "sim" / "stereo.json")
    rig = {"stereo": "sim/stereo.json", "arms": ["cutter", "grasper"],
           "sponge": {"size_m": list(SPONGE_SIZE), "camera_dir_W": [0.0, -1.0]},
           "procedure": {"probe_arm": "cutter"}}
    path = cfg_dir / "rig_sim.json"
    path.write_text(json.dumps(rig, indent=1))
    return path


def score(truth, rig: VirtualRigIO, cal, rng) -> dict:
    out = {}
    T_true = T_WCAL_W @ truth.T_W_C
    out["camera_err"] = dict(zip(("mm", "deg"), (lambda e: (e[0] * 1e3, e[1]))(T_error(cal.T_W_C, T_true))))
    g = np.array([[x, y, z] for x in (-0.04, 0, 0.04) for y in (-0.035, 0, 0.035) for z in (0.0, 0.022, 0.06)])
    e = np.linalg.norm(apply_T(cal.T_W_C, apply_T(inv_T(T_true), g)) - g, axis=1)
    out["camera_workspace_err_mm"] = {"rms": float(np.sqrt(np.mean(e ** 2)) * 1e3), "max": float(e.max() * 1e3)}
    out["W_offset_vs_truth_mm"] = TOP_OFFSET * 1e3
    for name, arm in rig.arms.items():
        errs = []
        for _ in range(200):     # validation: random tip poses over the sponge, not used in the fit
            p = np.r_[rng.uniform(-0.04, 0.04), rng.uniform(-0.03, 0.03), truth.top + rng.uniform(-0.008, 0.03)]
            arm.place_true(tool_pose_W(p, arm.t.rcm_W, roll=rng.uniform(-0.4, 0.4), tilt=rng.uniform(-0.15, 0.15, 2)))
            errs.append(cal.arms[name].tip_W(arm.measured_cp()) - apply_T(T_WCAL_W, p))
        e = np.linalg.norm(errs, axis=1)
        out[f"{name}_tip_err_mm"] = {"rms": float(np.sqrt(np.mean(e ** 2)) * 1e3), "max": float(e.max() * 1e3),
                                     "z_rms": float(np.sqrt(np.mean(np.array(errs)[:, 2] ** 2)) * 1e3)}
    out["surface_err_mm"] = float((cal.surface.z(0, 0) - (truth.top - TOP_OFFSET)) * 1e3)
    out["gain_err_pct"] = float(np.abs(cal.force.gains / truth.cell_gain - 1).max() * 100)
    errs = []
    for _ in range(50):
        f, xy = rng.uniform(0.2, 4.0), rng.uniform(-0.03, 0.03, 2)
        errs.append(cal.force.fz(rig.cells.read([(f, xy)])) - f)
    out["fz_err_N"] = {"rms": float(np.sqrt(np.mean(np.square(errs)))), "max": float(np.abs(errs).max())}
    d = np.linspace(0.001, 0.004, 4)
    out["foam_force_err_pct"] = [float((cal.force.force_at(x) / (truth.foam_k * x ** truth.foam_n) - 1) * 100) for x in d]
    out["compliance"] = {"est_mm_per_N": cal.force.compliance.get("cutter", 0) * 1e3,
                         "true_mm_per_N": truth.arms["cutter"].compliance * 1e3}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "sim_calib"))
    args = ap.parse_args()
    truth = default_truth(args.seed)
    cfg_path = write_sim_config(truth, ROOT / "config")
    _, cfg = load_rig_config(cfg_path)
    rig = VirtualRigIO(truth, seed=args.seed)
    cal = calibrate(rig, cfg)
    os.makedirs(args.out, exist_ok=True)
    cal.save(Path(args.out) / "rig_calibration.json")
    rep = {"status": cal.status(), "stats": cal.stats, "arms": {k: v.stats for k, v in cal.arms.items()},
           "force": cal.force.stats | {"k": cal.force.stiffness_k, "n": cal.force.stiffness_n},
           "warnings": cal.warnings, "vs_truth": score(truth, rig, cal, np.random.default_rng(args.seed + 100))}
    (Path(args.out) / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
