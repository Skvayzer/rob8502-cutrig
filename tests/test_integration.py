"""End-to-end on the virtual rig: rendered stereo, kinematic arms with FK error, toy foam."""
import json

import numpy as np
import pytest

from cutrig.config import DEFAULT_HSV, load_rig_config
from cutrig.controller import CutParams, Phase
from cutrig.geometry import T_error, make_T
from cutrig.marks import find_marks
from cutrig.procedure import calibrate
from cutrig.run_cut import run_cut
from cutrig.sim.sim_io import VirtualRigIO
from cutrig.sim.truth import TOP_OFFSET, default_truth
from cutrig.sim.virtual_rig import StereoRenderer
from cutrig.vision import HSVRange

HSV = {k: HSVRange.from_json(v) for k, v in DEFAULT_HSV.items()}


@pytest.fixture(scope="module")
def truth():
    return default_truth(7)


@pytest.fixture(scope="module")
def rig_cfg(truth, tmp_path_factory):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "calibrate_sim", Path(__file__).resolve().parents[1] / "scripts/sim/calibrate_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    path = mod.write_sim_config(truth, tmp_path_factory.mktemp("cfg"))
    return load_rig_config(path)[1]


@pytest.fixture(scope="module")
def calibration(truth, rig_cfg):
    rig_cfg.sweep_n, rig_cfg.frames = 16, 2
    rig_cfg.probe_xy = rig_cfg.probe_xy[:3]
    return calibrate(VirtualRigIO(truth, seed=3), rig_cfg)


def test_marks_found(truth):
    r = StereoRenderer(truth, seed=4)
    from cutrig.geometry import Plane
    m = find_marks(truth.cam, [r.render() for _ in range(2)], truth.T_W_C, HSV["mark_A"], HSV["mark_B"],
                   Plane(truth.top, 0, 0))
    assert np.linalg.norm(m.a_W[:2] - truth.mark_a) < 5e-4 and np.linalg.norm(m.b_W[:2] - truth.mark_b) < 5e-4


@pytest.mark.slow
def test_calibration_procedure_meets_thresholds(calibration, truth):
    cal = calibration
    assert cal.status() in ("OK", "WARN"), json.dumps(cal.stats)
    T_true = make_T(np.eye(3), [0, 0, -TOP_OFFSET]) @ truth.T_W_C    # W anchored at the nominal thickness
    assert T_error(cal.T_W_C, T_true)[0] < 2.5e-3
    assert abs(cal.surface.z(0, 0) - (truth.top - TOP_OFFSET)) < 8e-4
    for name, a in cal.arms.items():
        assert a.stats["rms_mm"] < 1.5, name
        assert a.stats["tool_calibrated"], name                          # tilted touches found the tool length
        # default truth has a 1 % FK scale error + 0.8 mm sag (unmodelled): tool length to ~3 mm
        assert np.linalg.norm(a.tool_offset_E - truth.arms[name].tool_E) < 3e-3, name
    c = cal.force.compliance["cutter"]
    assert 0.3 * truth.arms["cutter"].compliance < c < 2.0 * truth.arms["cutter"].compliance


@pytest.mark.slow
def test_cut_on_virtual_rig(calibration, truth):
    rig = VirtualRigIO(truth, seed=5)
    arm = rig.arms["cutter"]
    depths = []
    step = rig.step

    def step_and_record(dt):
        step(dt)
        if ctrl_ref and ctrl_ref[0].phase == Phase.CUT:
            depths.append((truth.top - arm.true_pose_W()[2, 3], ctrl_ref[0].s))
    ctrl_ref = []
    rig.step = step_and_record
    import cutrig.run_cut as rc
    orig = rc.CutController

    def make(*a, **k):
        c = orig(*a, **k)
        ctrl_ref.append(c)
        return c
    rc.CutController = make
    try:
        ctrl = run_cut(rig, calibration, truth.cam, truth.mark_a, truth.mark_b, CutParams(depth=0.004, use_vision=False),
                       HSV["marker_cutter"], t_max=30)
    finally:
        rc.CutController = orig
    assert ctrl.phase == Phase.DONE, ctrl.reason
    d, s = np.array(depths[50:-50]).T
    b = np.floor(s / 0.003)
    floor = np.array([d[b == k].max() for k in np.unique(b)])        # kerf floor: bottom of the saw strokes
    assert abs(floor.mean() - 0.004) < 6e-4 and floor.std() < 3e-4


def test_tare_refuses_loaded_sponge(truth):
    from cutrig.calibration import ForceCalibration, RigCalibration
    from cutrig.run_cut import SafetyError, tare
    rig = VirtualRigIO(truth, seed=9)
    rig.weights = [(1.0, np.zeros(2))]                               # something lying on the sponge
    cal = RigCalibration(np.eye(4), {}, None, ForceCalibration(truth.cell_offset, truth.cell_gain))
    with pytest.raises(SafetyError):
        tare(rig, cal)


def test_lift_out_never_raises():
    from cutrig.run_cut import lift_out

    class Broken:
        def measured_cp(self):
            raise RuntimeError("stale")

    class Rig:
        def step(self, dt):
            pass

    class Cal:
        T_W_B = np.eye(4)
    assert lift_out(Rig(), Broken(), Cal()) is False
