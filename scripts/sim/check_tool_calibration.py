"""Calibrate the virtual rig through the safety layer and compare the fitted tool offsets with the truth.

    python scripts/sim/check_tool_calibration.py            # tip a few mm off the reported tool point
    python scripts/sim/check_tool_calibration.py --flange   # arms report their flange: tip 0.43 m away
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cutrig.config import load_rig_config
from cutrig.procedure import calibrate
from cutrig.safety import SafeRig
from cutrig.sim.sim_io import VirtualRigIO
from cutrig.sim.truth import default_truth

big = "--flange" in sys.argv
truth = default_truth(7)
if big:   # the arm reports its flange: tip 0.43 m down the shaft, no FK scale error
    truth.arms["cutter"].tool_E = np.array([0.011, -0.006, 0.43])
    truth.arms["grasper"].tool_E = np.array([-0.008, 0.009, 0.425])
    for a in truth.arms.values():
        a.fk_scale, a.sag = 1.0, 0.0002
spec = importlib.util.spec_from_file_location("calibrate_sim", ROOT / "scripts/sim/calibrate_sim.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cfg = load_rig_config(mod.write_sim_config(truth, ROOT / "outputs" / "tool_check"))[1]
cfg.frames, cfg.probe_xy = 2, cfg.probe_xy[:3]
rig = SafeRig(VirtualRigIO(truth, seed=3))
cal = calibrate(rig, cfg)
print("status", cal.status(), "refusals", len(rig.refusals), rig.refusals[:2])
for k, a in cal.arms.items():
    st = a.stats
    print(f"{k}: status {st['status']} rms {st['rms_mm']:.2f} mm, tool {np.round(1e3 * a.tool_offset_E, 2)} mm "
          f"(truth {np.round(1e3 * truth.arms[k].tool_E, 2)}), err {1e3 * np.linalg.norm(a.tool_offset_E - truth.arms[k].tool_E):.2f} mm, "
          f"sigma {st['tool_sigma_mm']} mm, tilts {st['tilt_deg']}")
    print("   warnings", st["warnings"], "notes", st["notes"])
