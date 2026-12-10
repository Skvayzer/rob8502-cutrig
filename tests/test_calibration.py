import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cutrig.calibration import (
    ArmObservation,
    CalibrationError,
    ForceCalibration,
    RigCalibration,
    fit_compliance,
    fit_force_channels,
    fit_stiffness,
    solve_arm,
    solve_surface,
)
from cutrig.geometry import Plane, T_error, apply_T, make_T

RNG = np.random.default_rng(1)


def _poses(n, rng=RNG):
    return np.array([make_T(Rotation.from_rotvec(0.3 * rng.uniform(-1, 1, 3)).as_matrix(),
                            rng.uniform(-0.03, 0.03, 3) + [0.3, 0, 0.1]) for _ in range(n)])


def test_solve_arm_marker_and_touch():
    T_W_B = make_T(Rotation.from_euler("z", 200, degrees=True).as_matrix(), [0.33, 0.2, 0.05])
    o = np.array([0.0015, -0.001, -0.016])
    Ts = _poses(30)
    obs = [ArmObservation(T, apply_T(T_W_B, apply_T(T, o)) + 3e-4 * RNG.standard_normal(3)) for T in Ts]
    obs += [ArmObservation(T, apply_T(T_W_B, T[:3, 3]) + 3e-4 * RNG.standard_normal(3), "touch") for T in _poses(6)]
    cal = solve_arm(obs)
    assert T_error(cal.T_W_B, T_W_B)[0] < 1e-3
    assert np.linalg.norm(cal.marker_offset_E - o) < 1.5e-3
    assert cal.stats["status"] == "OK" and cal.stats["n_touch"] == 6
    # world_to_base inverts tip_W
    p = np.array([0.01, 0.0, 0.02])
    T = make_T(np.eye(3), cal.world_to_base(p))
    assert np.linalg.norm(cal.tip_W(T) - p) < 1e-6


def test_solve_arm_rejects_outlier_and_needs_data():
    T_W_B = make_T(np.eye(3), [0.1, 0, 0])
    Ts = _poses(20)
    obs = [ArmObservation(T, apply_T(T_W_B, T[:3, 3]), "touch") for T in Ts]
    obs[0] = ArmObservation(Ts[0], obs[0].p_W + 0.03, "touch")
    cal = solve_arm(obs, fit_correction=False)
    assert cal.stats["n_outliers"] >= 1 and T_error(cal.T_W_B, T_W_B)[0] < 1e-4
    with pytest.raises(CalibrationError):
        solve_arm(obs[:3])


def test_affine_correction_kept_when_it_helps():
    T_W_B = make_T(np.eye(3), [0.1, 0, 0])
    Ts = _poses(40)
    A = np.eye(3) * 1.03                         # 3 % FK scale error
    obs = [ArmObservation(T, apply_T(T_W_B, A @ T[:3, 3]), "touch", 1e-4) for T in Ts]
    cal = solve_arm(obs)
    assert cal.correction is not None and cal.stats["rms_mm"] < cal.stats["rigid_rms_mm"]


def test_force_channels_recover_gains():
    g_true = 1 + 0.05 * RNG.standard_normal(8)
    off = RNG.standard_normal(8)
    cell_xy = RNG.uniform(-0.04, 0.04, (8, 2))
    pinv = np.linalg.pinv(np.c_[np.ones(8), cell_xy].T)
    def raw(f, xy):
        return pinv @ np.r_[1, xy] * f / g_true + off
    tare = np.array([off + 1e-3 * RNG.standard_normal(8) for _ in range(50)])
    loads = [(raw(w, xy), w) for w, xy in [(1.0, (0, 0)), (2.0, (0.02, 0.01)), (1.0, (-0.02, 0.02)), (1.5, (0.01, -0.02))]]
    fc = fit_force_channels(tare, loads)
    for f, xy in [(3.0, (0.01, 0.01)), (0.5, (-0.03, 0.0))]:
        assert fc.fz(raw(f, xy)) == pytest.approx(f, abs=0.03)
    assert fit_force_channels(tare, []).stats["gains"] == "unit"


def test_stiffness_fit_with_contact_offset():
    k, n, f_c = 900.0, 1.3, 0.06
    d0 = (f_c / k) ** (1 / n)
    d = np.linspace(0, 0.004, 80)
    f = k * (d + d0) ** n + 0.005 * RNG.standard_normal(80)
    k_e, n_e, rms = fit_stiffness(d, f, f_contact=f_c)
    assert abs(k_e * 0.003 ** n_e / (k * 0.003 ** n) - 1) < 0.05 and rms < 0.02
    fc = ForceCalibration(np.zeros(8), np.ones(8), k_e, n_e)
    assert fc.force_at(fc.indentation(1.0)) == pytest.approx(1.0, rel=1e-6)


def test_compliance_with_per_press_bias():
    f = RNG.uniform(0, 2, 60)
    grp = np.repeat(np.arange(3), 20)
    y = 0.0008 * f + np.array([0.0004, -0.0003, 0.0002])[grp] + 2e-5 * RNG.standard_normal(60)
    assert fit_compliance(y, f, grp) == pytest.approx(0.0008, rel=0.05)


def test_surface_from_stereo_and_contacts():
    xy = RNG.uniform(-0.04, 0.03, (300, 2))
    pts = np.c_[xy, 0.022 + 3e-4 * RNG.standard_normal(300)]
    contacts = np.array([[0, 0, 0.0215], [0.02, 0.01, 0.0215], [-0.02, -0.01, 0.0215]])
    plane, st = solve_surface(pts, contacts, contact_indent=0.0005)
    assert abs(plane.z(0, 0) - 0.022) < 2e-4 and st["status"] == "OK"
    with pytest.raises(CalibrationError):
        solve_surface(None, None)


def test_rig_calibration_roundtrip(tmp_path):
    T = make_T(np.eye(3), [0, 0, 0.3])
    pts = RNG.uniform(-0.05, 0.05, (10, 3))
    arm = solve_arm([ArmObservation(make_T(np.eye(3), p), p + [0.1, 0, 0], "touch") for p in pts], fit_correction=False)
    cal = RigCalibration(T, {"cutter": arm}, Plane(0.021, 0, 0), ForceCalibration(np.zeros(8), np.ones(8)))
    cal.save(tmp_path / "c.json")
    cal2 = RigCalibration.load(tmp_path / "c.json")
    assert np.allclose(cal2.arms["cutter"].T_W_B, arm.T_W_B) and cal2.surface == cal.surface
    assert cal2.status() in ("OK", "WARN")


def test_surface_contacts_win_over_biased_stereo():
    xy = RNG.uniform(-0.04, 0.04, (3000, 2))
    stereo = np.c_[xy, 0.0222 - 0.0015 + 3e-4 * RNG.standard_normal(3000)]     # stereo 1.5 mm low
    contacts = np.c_[RNG.uniform(-0.03, 0.03, (5, 2)), np.full(5, 0.0222)]
    plane, st = solve_surface(stereo, contacts)
    assert abs(plane.z(0, 0) - 0.0222) < 2e-4
    assert st["stereo_vs_plane_mm"] == pytest.approx(-1.5, abs=0.2)
