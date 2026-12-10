"""Tool length + arm registration from tilted corner touches (calibration.solve_arm_touch)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cutrig.calibration import (
    ArmCalibration,
    ArmObservation,
    CalibrationError,
    solve_arm_touch,
)
from cutrig.geometry import T_error, inv_T, make_T
from cutrig.io.base import ToolOffset, tool_frame
from cutrig.sponge_pose import SpongeModel, corners_W

C = corners_W(SpongeModel())
T_W_B = make_T(Rotation.from_euler("xyz", [2, -1, 160], degrees=True).as_matrix(), [0.35, 0.2, -0.05])
D_FLANGE = np.array([0.012, -0.007, 0.43])          # Nova 2 flange -> instrument tip (E = flange)


def _touches(leans, d=D_FLANGE, noise=5e-4, seed=0, points=C, unknown=False):
    """Touches of `points` (W), each with the given (tilt about x, tilt about y) [deg] leans."""
    rng = np.random.default_rng(seed)
    obs, labels = [], []
    for k, c in enumerate(points):
        base = Rotation.from_euler("xyz", [140, 0, 20 + 5 * k], degrees=True)    # shaft ~40 deg off vertical
        for ax, ay in leans:
            R = (Rotation.from_euler("xy", [ax, ay], degrees=True) * base).as_matrix()
            tip = c + noise * rng.standard_normal(3)
            T_W_E = make_T(R, tip - R @ d)
            obs.append(ArmObservation(inv_T(T_W_B) @ T_W_E, np.full(3, np.nan) if unknown else c, "touch", 7e-4))
            labels.append(f"{'pivot' if unknown else 'corner'} {k + 1}")
    return obs, labels


LEANS = [(0, 0), (20, 0), (0, 20)]


def _ws_err(T_est, T_true):
    """Largest disagreement of two registrations over the workspace (corners and 3 cm above) [m]."""
    pts = np.r_[C, C + [0.0, 0.0, 0.03]]
    M = T_est @ inv_T(T_true)
    return float(np.linalg.norm(pts @ M[:3, :3].T + M[:3, 3] - pts, axis=1).max())


def test_flange_tool_length_from_tilted_corners():
    obs, labels = _touches(LEANS)
    cal = solve_arm_touch(obs, labels=labels, corners_W=C)
    assert np.linalg.norm(cal.tool_offset_E - D_FLANGE) < 2.5e-3
    assert _ws_err(cal.T_W_B, T_W_B) < 1.5e-3 and T_error(cal.T_W_B, T_W_B)[1] < 0.5
    st = cal.stats
    assert st["tool_calibrated"] and st["tool_sigma_mm"] < 2.5 and st["rms_mm"] < 1.0
    assert st["status"] == "WARN"                    # no stickers in this synthetic data
    # the stated uncertainty is honest: the error is within ~3 sigma
    assert np.linalg.norm(cal.tool_offset_E - D_FLANGE) < 3 * cal.tool_sigma


def test_no_tilts_leaves_tool_uncalibrated_and_registration_absorbs_it():
    obs, labels = _touches([(0, 0)])
    cal = solve_arm_touch(obs, labels=labels, corners_W=C)
    assert not cal.stats["tool_calibrated"] and cal.tool_sigma > 0.02
    assert any("no tilted touches" in n for n in cal.stats["notes"])
    # at the touch orientation the tip is still right ...
    T = obs[0].T_B_E
    assert np.linalg.norm(cal.tip_W(tool_frame(T, cal.tool_offset_E)) - C[0]) < 2e-3
    # ... but turned 10 deg it is not, and the predicted tip error says so
    R10 = Rotation.from_euler("x", 10, degrees=True).as_matrix() @ cal.R_ref_B
    assert cal.tool_tip_error(cal.R_ref_B) < 1e-9 and cal.tool_tip_error(R10) > 0.01


def test_tilts_about_one_axis_only_are_flagged():
    obs, labels = _touches([(0, 0), (20, 0)])
    cal = solve_arm_touch(obs, labels=labels, corners_W=C)
    assert cal.stats["tool_sigma_mm"] > 2.0
    assert any("tilt more" in w for w in cal.stats["warnings"])


def test_pivot_on_unknown_rigid_point_plus_single_corner_touches():
    piv, piv_labels = _touches([(0, 0), (20, 0), (0, 20), (-20, 0), (0, -20)], noise=1e-4, seed=3,
                               points=[np.array([0.07, 0.06, -0.01])], unknown=True)
    cor, cor_labels = _touches([(0, 0)], seed=4)
    cal = solve_arm_touch(piv + cor, labels=piv_labels + cor_labels, corners_W=C)
    assert np.linalg.norm(cal.tool_offset_E - D_FLANGE) < 1.0e-3     # rigid point: better than foam corners
    assert _ws_err(cal.T_W_B, T_W_B) < 1.5e-3


def test_prior_tool_offset_is_added():
    d0 = np.array([0.0, 0.0, 0.42])                  # the arm already applies a rough tool point
    obs, labels = _touches(LEANS, d=D_FLANGE - d0, seed=5)
    cal = solve_arm_touch(obs, labels=labels, corners_W=C, tool_E0=d0)
    assert np.linalg.norm(cal.tool_offset_E - D_FLANGE) < 2.5e-3
    assert np.allclose(cal.stats["tool_delta_mm"], 1e3 * (cal.tool_offset_E - d0), atol=0.01)


def test_wrong_corner_order_fails_with_tilts():
    obs, labels = _touches(LEANS, seed=6)
    swap = {"corner 1": "corner 2", "corner 2": "corner 1"}
    obs = [ArmObservation(o.T_B_E, C[int(swap.get(lab, lab)[-1]) - 1], "touch", 7e-4) for o, lab in zip(obs, labels)]
    labels = [swap.get(lab, lab) for lab in labels]
    cal = solve_arm_touch(obs, labels=labels, corners_W=C)
    assert cal.stats["status"] == "FAIL" and "order" in " ".join(cal.stats["warnings"])


def test_needs_three_known_points():
    obs, labels = _touches(LEANS, points=C[:2])
    with pytest.raises(CalibrationError):
        solve_arm_touch(obs, labels=labels, corners_W=C)


def test_tool_fields_roundtrip_json():
    obs, labels = _touches(LEANS)
    cal = solve_arm_touch(obs, labels=labels, corners_W=C)
    back = ArmCalibration.from_json(cal.to_json())
    assert np.allclose(back.tool_offset_E, cal.tool_offset_E) and np.allclose(back.R_ref_B, cal.R_ref_B)
    assert np.isclose(back.tool_sigma, cal.tool_sigma)
    old = cal.to_json()
    for k in ("tool_offset_E", "R_ref_B", "tool_cov"):
        old.pop(k)
    legacy = ArmCalibration.from_json(old)                # calibration files written before the tool fields
    assert np.allclose(legacy.tool_offset_E, 0) and legacy.R_ref_B is None and legacy.tool_tip_error(np.eye(3)) == 0


def test_tool_offset_mixin():
    class Arm(ToolOffset):
        def __init__(self):
            self.raw = make_T(Rotation.from_euler("y", 30, degrees=True).as_matrix(), [0.1, 0.2, 0.3])

        def measured_cp(self):
            return self.to_tool(self.raw)

        def servo_cp(self, T):
            self.raw = self.from_tool(T)
    a = Arm()
    a.set_tool([0.0, 0.0, 0.4])
    T = a.measured_cp()
    assert np.allclose(T[:3, 3], a.raw[:3, 3] + a.raw[:3, :3] @ [0, 0, 0.4])
    a.servo_cp(T)
    assert np.allclose(a.measured_cp(), T)
    with pytest.raises(ValueError):
        a.set_tool([0.0, 0.0, 2.0])
    with pytest.raises(ValueError):
        a.set_tool([np.nan, 0.0, 0.0])


@pytest.mark.slow
def test_flange_reporting_arms_calibrate_end_to_end(tmp_path):
    """Virtual rig whose arms report their flange (tip 0.43 m away): the whole procedure through the
    safety layer finds both tool lengths and passes."""
    import importlib.util
    from pathlib import Path

    from cutrig.config import load_rig_config
    from cutrig.procedure import calibrate
    from cutrig.safety import SafeRig
    from cutrig.sim.sim_io import VirtualRigIO
    from cutrig.sim.truth import default_truth
    truth = default_truth(7)
    truth.arms["cutter"].tool_E = np.array([0.011, -0.006, 0.43])
    truth.arms["grasper"].tool_E = np.array([-0.008, 0.009, 0.425])
    for a in truth.arms.values():                     # a cobot's FK: no 1 % scale error
        a.fk_scale, a.sag = 1.0, 0.0002
    spec = importlib.util.spec_from_file_location(
        "calibrate_sim", Path(__file__).resolve().parents[1] / "scripts/sim/calibrate_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = load_rig_config(mod.write_sim_config(truth, tmp_path))[1]
    cfg.frames, cfg.probe_xy = 2, cfg.probe_xy[:3]
    rig = SafeRig(VirtualRigIO(truth, seed=3))
    cal = calibrate(rig, cfg)
    assert cal.status() in ("OK", "WARN") and rig.refusals == []
    for name, a in cal.arms.items():
        assert np.linalg.norm(a.tool_offset_E - truth.arms[name].tool_E) < 1.5e-3, name
        assert a.stats["rms_mm"] < 1.0, name
