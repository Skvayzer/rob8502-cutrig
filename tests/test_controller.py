"""Controller against a small analytic plant: position-controlled tip with a registration bias,
compliance under load, foam F = k d^n under a surface that sits off the calibrated plane."""
import numpy as np
import pytest

from cutrig.calibration import ForceCalibration
from cutrig.controller import CutController, CutParams, Measurement, Phase
from cutrig.geometry import Plane

TOP = 0.021
DT = 0.01


class Plant:
    def __init__(self, top=TOP + 0.0012, bias=np.array([0.0008, -0.0006, 0.0007]), c=0.0008, k=900.0, n=1.3,
                 cut_drag=0.8):
        self.top, self.bias, self.c, self.k, self.n, self.drag = top, bias, c, k, n, cut_drag
        self.tip = np.array([0.0, 0.0, 0.05])
        self.f = 0.0

    def apply(self, cmd):
        # true tip: command, plus calibration error, plus deflection from the previous reaction;
        # cutting adds a vertical drag only while the blade moves sideways inside the foam
        moving = np.linalg.norm(cmd[:2] + self.bias[:2] - self.tip[:2]) > 3e-5   # > 3 mm/s
        for _ in range(5):
            tip = cmd + self.bias + np.array([0, 0, self.c * self.f])
            d = self.top - tip[2]
            self.f = 0.5 * self.f + 0.5 * ((self.k * d ** self.n + self.drag * moving) if d > 0 else 0.0)
        self.tip = tip

    def measure(self, t, vision=True):
        fk = self.tip - self.bias - np.array([0, 0, self.c * self.f])      # what FK+calibration report
        vis = self.tip + 1e-4 * np.random.default_rng(int(t * 1e3)).standard_normal(3) if vision else None
        return Measurement(t, fk, self.f, vis)


def run(params=CutParams(), plant=None, t_max=40.0, vision=True, **kw):
    plant = plant or Plant()
    fc = ForceCalibration(np.zeros(8), np.ones(8), 900.0, 1.3)
    ctrl = CutController(np.array([0.0, -0.015]), np.array([0.0, 0.015]), Plane(TOP, 0, 0), fc,
                         compliance=0.0008, params=params, **kw)
    t, depths, lats, ss = 0.0, [], [], []
    while not ctrl.finished and t < t_max:
        cmd = ctrl.step(plant.measure(t, vision), DT)
        plant.apply(cmd)
        if ctrl.phase == Phase.CUT and 0.003 < ctrl.s < ctrl.length - 0.003:
            depths.append(plant.top - plant.tip[2])
            lats.append(plant.tip[0])
            ss.append(ctrl.s)
        t += DT
    run.s = np.array(ss)
    return ctrl, np.array(depths), np.array(lats), plant


def kerf_floor(d, s, width=0.003):
    """Deepest tip per `width` of cut length: the kerf floor left by the sawing knife."""
    b = np.floor(s / width).astype(int)
    return np.array([d[b == k].max() for k in np.unique(b)])


def test_full_cut_tracks_depth_and_line():
    ctrl, d, lat, plant = run(CutParams(depth=0.005))
    assert ctrl.phase == Phase.DONE, ctrl.reason
    assert ctrl.surface_dz == pytest.approx(0.0012, abs=4e-4)        # re-anchored on the real surface
    assert np.abs(kerf_floor(d, run.s) - 0.005).max() < 6e-4         # kerf floor within 0.6 mm
    assert np.abs(lat).max() < 4e-4                                  # on the A-B line
    phases = [e["phase"] for e in ctrl.log]
    assert phases.index("SEARCH") < phases.index("PLUNGE") < phases.index("CUT") < phases.index("RETRACT")


def test_without_feedback_errors_are_larger():
    _, d_ol, lat_ol, _ = run(CutParams(depth=0.005, use_vision=False, use_compliance=False, saw_stroke=0), vision=False)
    _, d_cl, lat_cl, _ = run(CutParams(depth=0.005, saw_stroke=0))
    assert np.abs(lat_ol).mean() > 3 * np.abs(lat_cl).mean()
    assert np.abs(d_ol - 0.005).mean() > np.abs(d_cl - 0.005).mean()


def test_sawing_stroke_bottoms_at_depth():
    _, d, _, _ = run(CutParams(depth=0.005, saw_stroke=0.0015, saw_hz=1.5))
    assert 0.0011 < d.max() - d.min() < 0.003                        # knife moves up and down ~ the stroke
    assert np.abs(kerf_floor(d, run.s) - 0.005).max() < 6e-4         # bottom of each stroke at the depth
    _, d0, _, _ = run(CutParams(depth=0.005, saw_stroke=0.0))
    assert d0.std() < 2.5e-4                                         # no sawing: straight slice


def test_abort_on_force():
    ctrl, *_ = run(CutParams(depth=0.012, f_abort=2.0))
    assert ctrl.phase == Phase.ABORTED and "f_abort" in ctrl.reason
    assert ctrl.log[-1]["cmd"][2] > TOP                              # retracted above the sponge


def test_abort_when_no_contact():
    ctrl, *_ = run(plant=Plant(top=0.0))                             # sponge missing
    assert ctrl.phase == Phase.ABORTED and ctrl.reason == "no contact found"


def test_rejects_degenerate_line():
    with pytest.raises(ValueError):
        CutController(np.zeros(2), np.array([0.001, 0]), Plane(TOP, 0, 0), ForceCalibration(np.zeros(8), np.ones(8)))


def test_dry_run_completes_in_air():
    plant = Plant(top=-1.0)                                          # nothing to touch
    ctrl, d, _, _ = run(CutParams(depth=0.005, dry_run=True), plant=plant)
    assert ctrl.phase == Phase.DONE, ctrl.reason
    assert ctrl.surface_fit_result is None


def test_non_finite_force_retracts():
    fc = ForceCalibration(np.zeros(8), np.ones(8))
    ctrl = CutController(np.array([0.0, -0.01]), np.array([0.0, 0.01]), Plane(TOP, 0, 0), fc)
    ctrl.step(Measurement(0.0, np.array([0, -0.01, 0.03]), 0.0), DT)
    cmd = ctrl.step(Measurement(0.01, np.array([0, -0.01, 0.03]), float("nan")), DT)
    assert np.all(np.isfinite(cmd)) and ctrl.phase == Phase.RETRACT and ctrl.aborting
