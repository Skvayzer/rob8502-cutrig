import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cutrig.geometry import (
    Plane,
    T_error,
    apply_T,
    fit_hand_eye_points,
    fit_plane,
    inv_T,
    kabsch,
    make_T,
    project_to_segment,
    robust_kabsch,
)
from cutrig.sim.truth import look_at, stereo_camera
from cutrig.stereo import StereoCamera

RNG = np.random.default_rng(0)


def rand_T(rng=RNG, t_scale=0.2):
    return make_T(Rotation.random(random_state=rng.integers(1e6)).as_matrix(), rng.uniform(-t_scale, t_scale, 3))


def test_kabsch_exact():
    T = rand_T()
    src = RNG.uniform(-0.05, 0.05, (10, 3))
    est = kabsch(src, apply_T(T, src))
    assert max(T_error(est, T)) < 1e-9


def test_kabsch_rejects_bad_input():
    with pytest.raises(ValueError):
        kabsch(np.zeros((2, 3)), np.zeros((2, 3)))


def test_robust_kabsch_drops_outliers():
    T = rand_T()
    src = RNG.uniform(-0.05, 0.05, (30, 3))
    dst = apply_T(T, src) + 0.0002 * RNG.standard_normal((30, 3))
    dst[:3] += 0.02
    est, mask, stats = robust_kabsch(src, dst)
    assert stats.n_outliers == 3 and not mask[:3].any()
    assert T_error(est, T)[0] < 5e-4


def test_inverse_roundtrip():
    T = rand_T()
    assert np.allclose(T @ inv_T(T), np.eye(4))


def test_hand_eye_points_recovers_offset():
    T_W_B, o = rand_T(), np.array([0.002, -0.001, -0.015])
    Ts = np.array([rand_T(t_scale=0.05) for _ in range(25)])
    p_W = np.array([apply_T(T_W_B, apply_T(T, o)) for T in Ts]) + 1e-4 * RNG.standard_normal((25, 3))
    est, o_est, res = fit_hand_eye_points(Ts, p_W)
    assert T_error(est, T_W_B)[0] < 1e-3 and np.linalg.norm(o_est - o) < 1e-3


def test_plane_fit_trims_outliers():
    xy = RNG.uniform(-0.04, 0.04, (200, 2))
    z = 0.021 + 0.01 * xy[:, 0] - 0.02 * xy[:, 1] + 1e-4 * RNG.standard_normal(200)
    z[:15] -= 0.01
    plane, mask = fit_plane(np.c_[xy, z])
    assert abs(plane.a - 0.021) < 1e-4 and not mask[:15].any()
    assert abs(plane.height_of(np.array([0, 0, 0.022]))[0] - 0.001) < 1e-4


def test_project_to_segment_signs():
    s, lat = project_to_segment(np.array([0.5, 0.1, 0]), np.zeros(3), np.array([1.0, 0, 0]))
    assert s == pytest.approx(0.5) and lat == pytest.approx(0.1)


def test_stereo_triangulation_roundtrip(tmp_path):
    cam = stereo_camera()
    p = RNG.uniform([-0.05, -0.05, 0.2], [0.05, 0.05, 0.3], (20, 3))
    q, err = cam.triangulate(cam.project(p), cam.project(p, right=True))
    assert np.abs(q - p).max() < 1e-6 and err.max() < 1e-3
    assert cam.epipolar_error(cam.project(p), cam.project(p, right=True)).max() < 1e-3
    cam.save(tmp_path / "s.json")
    cam2 = StereoCamera.load(tmp_path / "s.json")
    assert np.allclose(cam2.T, cam.T) and cam2.size == cam.size


def test_stereo_yaml_mm(tmp_path):
    import cv2
    cam = stereo_camera()
    fs = cv2.FileStorage(str(tmp_path / "s.yaml"), cv2.FILE_STORAGE_WRITE)
    for k in ("K1", "D1", "K2", "D2", "R"):
        fs.write(k, getattr(cam, k))
    fs.write("T", cam.T.reshape(3, 1) * 1000)
    fs.write("size", np.array([cam.size], float))
    fs.release()
    cam2 = StereoCamera.load(tmp_path / "s.yaml", units="mm")
    assert np.allclose(cam2.T, cam.T) and cam2.size == cam.size


def test_look_at_points_camera_at_target():
    T = look_at([0, -0.2, 0.3], [0, 0, 0])
    p_C = apply_T(inv_T(T), np.zeros(3))
    assert abs(p_C[0]) < 1e-12 and abs(p_C[1]) < 1e-12 and p_C[2] > 0


def test_plane_json_roundtrip():
    p = Plane(0.02, 0.1, -0.2)
    assert Plane.from_json(p.to_json()) == p
