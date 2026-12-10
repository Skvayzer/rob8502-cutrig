"""Safety layer (cutrig.safety) on the virtual rig: legitimate runs pass, unsafe commands are refused."""
import numpy as np
import pytest

from cutrig.config import DEFAULT_HSV
from cutrig.controller import CutParams, Phase
from cutrig.geometry import make_T
from cutrig.io.base import SafetyError
from cutrig.procedure import calibrate
from cutrig.run_cut import run_cut
from cutrig.safety import SafeRig, SafetyLimits
from cutrig.sim.sim_io import VirtualRigIO
from cutrig.sim.truth import default_truth
from cutrig.vision import HSVRange

HSV = {k: HSVRange.from_json(v) for k, v in DEFAULT_HSV.items()}


@pytest.fixture(scope="module")
def truth():
    return default_truth(7)


@pytest.fixture(scope="module")
def rig_cfg(truth, tmp_path_factory):
    import importlib.util
    from pathlib import Path

    from cutrig.config import load_rig_config
    spec = importlib.util.spec_from_file_location(
        "calibrate_sim", Path(__file__).resolve().parents[1] / "scripts/sim/calibrate_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = load_rig_config(mod.write_sim_config(truth, tmp_path_factory.mktemp("cfg")))[1]
    cfg.frames, cfg.probe_xy = 2, cfg.probe_xy[:3]
    return cfg


@pytest.fixture(scope="module")
def safe_calibration(truth, rig_cfg):
    rig = SafeRig(VirtualRigIO(truth, seed=3))
    cal = calibrate(rig, rig_cfg)
    return rig, cal


@pytest.mark.slow
def test_calibration_through_safe_rig_has_no_refusals(safe_calibration):
    rig, cal = safe_calibration
    assert cal.status() in ("OK", "WARN")
    assert rig.refusals == [], rig.refusals[:3]
    assert all(a.n_sent > 0 for a in rig.arms.values())


@pytest.mark.slow
def test_cut_through_safe_rig(safe_calibration, truth):
    _, cal = safe_calibration
    rig = SafeRig(VirtualRigIO(truth, seed=5), cal=cal)
    ctrl = run_cut(rig, cal, truth.cam, truth.mark_a, truth.mark_b, CutParams(depth=0.004, use_vision=False),
                   HSV["marker_cutter"], t_max=30)
    assert ctrl.phase == Phase.DONE, ctrl.reason
    assert rig.refusals == [], rig.refusals[:3]


def test_refuses_large_step_and_does_not_send(truth):
    rig = SafeRig(VirtualRigIO(truth, seed=1))
    arm = rig.arms["cutter"]
    T = arm.measured_cp()
    before = rig.rig.arms["cutter"].T_B_E_cmd.copy()
    with pytest.raises(SafetyError):
        arm.servo_cp(make_T(T[:3, :3], T[:3, 3] + [0.01, 0.0, 0.0]))       # 10 mm in one command
    assert np.allclose(rig.rig.arms["cutter"].T_B_E_cmd, before)
    assert len(rig.refusals) == 1 and "step" in rig.refusals[0]["reason"]


def test_refuses_non_finite_and_bad_rotation(truth):
    rig = SafeRig(VirtualRigIO(truth, seed=1))
    arm = rig.arms["cutter"]
    T = arm.measured_cp()
    bad = T.copy()
    bad[0, 3] = np.nan
    with pytest.raises(SafetyError):
        arm.servo_cp(bad)
    skew = T.copy()
    skew[:3, :3] *= 1.1                                                   # not a rotation
    with pytest.raises(SafetyError):
        arm.servo_cp(skew)


@pytest.mark.slow
def test_refuses_below_floor_after_registration(safe_calibration, truth):
    _, cal = safe_calibration
    rig = SafeRig(VirtualRigIO(truth, seed=6), cal=cal)
    arm, acal = rig.arms["cutter"], cal.arms["cutter"]
    T = arm.measured_cp()
    floor = rig.top() - rig.limits.floor_below_top
    target = acal.world_to_base(np.array([0.01, 0.0, floor - 0.002]))   # 2 mm under the floor
    path = np.linspace(T[:3, 3], target, 400)
    with pytest.raises(SafetyError):
        for p in path:
            arm.servo_cp(make_T(T[:3, :3], p))
            rig.step(0.01)
    assert "floor" in rig.refusals[-1]["reason"], rig.refusals[-1]
    inner = rig.rig.arms["cutter"]
    tip_z = acal.tip_W(inner.to_tool(inner.T_B_E_cmd))[2]               # last pose sent, at the tool point
    assert floor - 5e-4 < tip_z < floor + 5e-4                         # stopped at the floor, not before


def test_shadow_mode_never_moves_the_arm(truth):
    rig = SafeRig(VirtualRigIO(truth, seed=2), shadow=True)
    arm = rig.arms["cutter"]
    before = rig.rig.arms["cutter"].T_B_E_cmd.copy()
    T = arm.measured_cp()
    for k in range(1, 50):
        arm.servo_cp(make_T(T[:3, :3], T[:3, 3] + [0.0, 0.0, 1e-4 * k]))
        rig.step(0.01)
    assert np.allclose(rig.rig.arms["cutter"].T_B_E_cmd, before)
    assert np.isclose(arm.measured_cp()[2, 3], T[2, 3] + 49e-4)       # the virtual arm moved instead


def test_limits_reject_unknown_keys_and_bad_values():
    with pytest.raises(ValueError):
        SafetyLimits.from_json({"v_maxx": 0.01})
    with pytest.raises(ValueError):
        SafetyLimits.from_json({"v_max": -0.01})


def test_tool_rule_refuses_turns_that_move_an_uncertain_tip(truth):
    from scipy.spatial.transform import Rotation

    from cutrig.calibration import ArmCalibration
    from cutrig.procedure import servo_path
    rig = SafeRig(VirtualRigIO(truth, seed=9))
    arm = rig.arms["cutter"]
    T0 = arm.measured_cp()
    cov = 1e-10 * np.eye(3) + 0.05 ** 2 * np.diag([0.0, 0.0, 1.0])     # tool length known to +-5 cm (along z_E)
    acal = ArmCalibration(truth.arms["cutter"].T_W_B, np.zeros(3), R_ref_B=T0[:3, :3], tool_cov=cov)
    rig.on_calibration("arm", "cutter", acal)

    def turn(axis_B, deg):
        R = Rotation.from_rotvec(np.radians(deg) * np.asarray(axis_B)).as_matrix() @ T0[:3, :3]
        servo_path(rig, arm, arm.measured_cp(), make_T(R, T0[:3, 3]), speed=0.01)
    turn(T0[:3, 2], 10)                     # roll about the shaft: the unknown length cannot move the tip
    assert rig.refusals == []
    with pytest.raises(SafetyError, match="turned"):
        turn(T0[:3, 0], 10)                 # lean: tip moves by ~ angle x 5 cm -> refused at ~4 mm (3 sigma)
    rig.step(0.3)                           # stream over: the next command is checked from the measured pose
    R_far = Rotation.from_rotvec(np.radians(15) * T0[:3, 0]).as_matrix() @ T0[:3, :3]
    rig.on_calibration("arm", "cutter", ArmCalibration(acal.T_W_B, np.zeros(3), R_ref_B=R_far, tool_cov=cov))
    T = arm.measured_cp()                   # now ~15 deg off the touch orientation: tip uncertain by cm
    side_B, up_B = acal.T_W_B[:3, :3].T @ np.array([0.001, 0.0, 0.0]), acal.T_W_B[:3, :3].T @ np.array([0.0, 0.0, 0.001])
    with pytest.raises(SafetyError, match="turned"):
        arm.servo_cp(make_T(T[:3, :3], T[:3, 3] + side_B))         # sideways with an unknown tip: refused
    arm.servo_cp(make_T(T[:3, :3], T[:3, 3] + up_B))               # straight up is always allowed
