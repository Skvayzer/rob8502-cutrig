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
    tip_z = acal.tip_W(rig.rig.arms["cutter"].T_B_E_cmd)[2]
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
