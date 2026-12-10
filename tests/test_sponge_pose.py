"""Camera pose from the sponge (no fiducials)."""
import numpy as np
import pytest

from cutrig.config import DEFAULT_HSV
from cutrig.geometry import apply_T, inv_T, make_T
from cutrig.sim.truth import TOP_OFFSET, default_truth
from cutrig.sim.virtual_rig import StereoRenderer
from cutrig.sponge_pose import (
    SpongeModel,
    SpongePoseError,
    estimate,
    fit_plane_ransac,
    sample_polygon,
)
from cutrig.vision import HSVRange

HSV = HSVRange.from_json(DEFAULT_HSV["sponge"])
GRID = np.array([[x, y, z] for x in (-0.04, 0, 0.04) for y in (-0.035, 0, 0.035) for z in (0.0, 0.022, 0.06)])


def _workspace_err(T_est, T_true):
    return np.linalg.norm(apply_T(T_est, apply_T(inv_T(T_true), GRID)) - GRID, axis=1)


def test_plane_ransac_ignores_outliers():
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(-0.04, 0.04, (300, 2)), 0.3 + 1e-4 * rng.standard_normal(300)]
    p = np.r_[p, rng.uniform(-0.05, 0.05, (100, 3)) + [0, 0, 0.32]]
    n, d, inl = fit_plane_ransac(p)
    assert abs(abs(n[2]) - 1) < 1e-3 and abs(abs(d) - 0.3) < 2e-4 and inl[:300].mean() > 0.95


def test_sample_polygon_is_on_perimeter():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    s = sample_polygon(sq, 40)
    assert len(s) == 40 and np.all(np.min(np.c_[s, 10 - s], axis=1) < 1e-9)


@pytest.mark.parametrize("seed", [7, 8])
def test_estimate_from_rendered_sponge(seed):
    t = default_truth(seed)
    L, R = StereoRenderer(t, seed=seed).render()
    T, st = estimate(t.cam, L, R, HSV)
    T_true = make_T(np.eye(3), [0, 0, -TOP_OFFSET]) @ t.T_W_C
    e = _workspace_err(T, T_true)
    assert np.sqrt(np.mean(e ** 2)) < 8e-4 and st["outline_rms_px"] < 1.5      # one frame; the procedure takes a median


def test_hint_resolves_180_deg_symmetry():
    t = default_truth(7)
    L, R = StereoRenderer(t, seed=1).render()
    T_a, _ = estimate(t.cam, L, R, HSV, SpongeModel(camera_dir_W=(0.0, -1.0)))
    T_b, _ = estimate(t.cam, L, R, HSV, SpongeModel(camera_dir_W=(0.0, 1.0)))
    flip = T_a[:3, :3] @ T_b[:3, :3].T                       # same sponge, W turned 180 deg about z
    assert np.allclose(flip, np.diag([-1, -1, 1]), atol=2e-2)


def test_no_sponge_raises():
    t = default_truth(7)
    black = np.zeros((t.cam.size[1], t.cam.size[0], 3), np.uint8)
    with pytest.raises(SpongePoseError):
        estimate(t.cam, black, black, HSV)
