"""Camera pose from the sponge itself (no fiducials): T_W_C from one stereo pair.

The sponge is a box of known size (L x Wd x H). W is attached to it: origin at the centre of
the bottom, x along the long side, z up. Two cues are combined:

1. Top plane: dense stereo (rectify + SGBM) on sponge-coloured pixels, RANSAC + least-squares
   plane. This fixes the camera's height and tilt relative to the top.
2. Outline: the sponge-coloured region in each image is the silhouette of a convex box (the
   top face plus the visible coloured part of the side faces), so its convex hull equals the
   convex hull of the projected box corners. The in-plane pose (centre x, y and yaw on the top
   plane) and the height of the coloured side band are fitted so that the predicted hull
   matches the observed hulls in both images (robust least squares on point-to-polygon
   distances). Convex hulls ignore notches from tools crossing the edge and holes from marks.

The box is symmetric under a 180 deg turn, so a hint picks the solution: the direction, in W,
from the sponge centre toward the camera (``camera_dir_W``, default -y: camera in front).
The top sits at H (the nominal thickness) in W; a thickness error shifts W by that much in z
only, which the force-detected surface step then measures.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .geometry import make_T
from .stereo import StereoCamera
from .vision import HSVRange, surface_points


@dataclass(frozen=True)
class SpongeModel:
    size: tuple[float, float, float] = (0.086, 0.071, 0.021)    # L (x), W (y), H (z) [m]
    camera_dir_W: tuple[float, float] = (0.0, -1.0)             # rough direction sponge -> camera in W (xy)


class SpongePoseError(RuntimeError):
    pass


# ------------------------------------------------------------------ observations
def sponge_hull(img: np.ndarray, hsv: HSVRange, min_area: float = 2000.0) -> np.ndarray:
    """Convex hull (M,2) of the largest sponge-coloured region (pixel coordinates)."""
    m = hsv.mask(img)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise SpongePoseError("no sponge-coloured region in the image")
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        raise SpongePoseError(f"sponge region too small ({cv2.contourArea(c):.0f} px)")
    return cv2.convexHull(c).reshape(-1, 2).astype(float)


def sample_polygon(poly: np.ndarray, n: int = 240) -> np.ndarray:
    """n points spaced evenly along a closed polygon's perimeter."""
    seg = np.roll(poly, -1, axis=0) - poly
    L = np.linalg.norm(seg, axis=1)
    s = np.r_[0, np.cumsum(L)]
    t = np.linspace(0, s[-1], n, endpoint=False)
    i = np.searchsorted(s, t, side="right") - 1
    return poly[i] + seg[i] * ((t - s[i]) / np.maximum(L[i], 1e-9))[:, None]


def fit_plane_ransac(p: np.ndarray, thresh: float = 0.0008, iters: int = 400,
                     rng: np.random.Generator | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """Dominant plane n.p = d (|n| = 1) of a point cloud: (n, d, inlier mask), refined by SVD."""
    rng = rng or np.random.default_rng(0)
    if len(p) < 30:
        raise SpongePoseError(f"too few stereo points on the sponge ({len(p)})")
    best = None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(p @ n - n @ a) < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(2):
        q = p[best]
        c = q.mean(0)
        n = np.linalg.svd(q - c)[2][-1]
        best = np.abs((p - c) @ n) < thresh
    return n, float(n @ c), best


# ------------------------------------------------------------------ model
PX_SIGMA = 0.5          # outline residual scale [px]


def box_corners_C(plane_n: np.ndarray, plane_d: float, x: np.ndarray, size, band: float,
                  basis: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """8 corners in C: the top rectangle on the plane and the bottom of the coloured band.

    x = (u, v, yaw): centre in the 2D basis (e1, e2) (default: plane_basis) and yaw of the long side.
    """
    if basis is None:
        e1, e2 = plane_basis(plane_n)
    else:                                            # reference basis projected onto this plane
        e1 = basis[0] - plane_n * (basis[0] @ plane_n)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(plane_n, e1)
    centre = plane_n * plane_d + x[0] * e1 + x[1] * e2
    c, s = np.cos(x[2]), np.sin(x[2])
    ax, ay = c * e1 + s * e2, -s * e1 + c * e2
    lx, ly = size[0] / 2, size[1] / 2
    top = np.array([centre + i * lx * ax + j * ly * ay for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    down = -plane_n                                  # plane_n points toward the camera (up)
    return np.r_[top, top + band * down]


def plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _hull(uv: np.ndarray) -> np.ndarray:
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(float)


def _poly_dist(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    P = poly.astype(np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(P, (float(u), float(v)), True) for u, v in pts])


def estimate(cam: StereoCamera, img_l: np.ndarray, img_r: np.ndarray, hsv: HSVRange,
             model: SpongeModel = SpongeModel()) -> tuple[np.ndarray, dict]:
    """T_W_C and fit statistics from one stereo pair of the sponge."""
    pts = surface_points(cam, img_l, img_r, hsv, step=4)
    n, d, inl = fit_plane_ransac(pts)
    if d > 0:                                        # orient the normal toward the camera (origin): n.0 - d > 0
        n, d = -n, -d
    hulls = [sponge_hull(img_l, hsv), sponge_hull(img_r, hsv)]
    obs = [sample_polygon(h) for h in hulls]
    e1, e2 = plane_basis(n)

    def corners(x):
        return box_corners_C(n, d, x[:3], model.size, x[3], basis=(e1, e2))

    def resid(x):
        P = corners(x)
        r = []
        for side, h_model in enumerate((_hull(cam.project(P)), _hull(cam.project(P, right=True)))):
            r.append(_poly_dist(h_model, obs[side]))                    # observed outline -> model
            r.append(_poly_dist(hulls[side], sample_polygon(h_model, 60)))  # model outline -> observed
        return np.concatenate(r) / PX_SIGMA

    # initial guess: top-plane points' centre and principal axis
    q = pts[inl] - n * d
    uv0 = np.c_[q @ e1, q @ e2]
    (cu, cv), (w, h), ang = cv2.minAreaRect(uv0.astype(np.float32) * 1e4)   # 0.1 mm units
    yaw0 = np.radians(ang) + (0 if w >= h else np.pi / 2)
    best = None
    for dyaw in (0.0, np.pi / 2):                    # long side along either rectangle axis
        x0 = np.array([cu * 1e-4, cv * 1e-4, yaw0 + dyaw, 0.5 * model.size[2]])
        # the stereo plane stays fixed: freeing its tilt/offset lets them trade off against the
        # side-band height, which made the pose worse in tests
        sol = least_squares(resid, x0, loss="soft_l1",
                            f_scale=3.0, x_scale=[0.005, 0.005, 0.05, 0.005],
                            bounds=([-np.inf] * 3 + [0.0], [np.inf] * 3 + [2 * model.size[2]]))
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    # W axes: z = normal (up), x = long side; pick the 180 deg twin with the camera toward the hint
    P = corners(x)
    centre_top = P[:4].mean(0)
    ax = P[0] - P[1]
    ax -= n * (ax @ n)
    ax /= np.linalg.norm(ax)
    z = n
    hint = np.asarray(model.camera_dir_W, float)
    for _ in range(2):
        y = np.cross(z, ax)
        R_C_W = np.c_[ax, y, z]                      # W axes in C
        o = centre_top - model.size[2] * z
        T_C_W = make_T(R_C_W, o)
        cam_W = R_C_W.T @ (np.zeros(3) - o)
        if cam_W[:2] @ hint > 0:
            break
        ax = -ax
    T_W_C = np.linalg.inv(T_C_W)
    r = np.concatenate([_poly_dist(hh, sample_polygon(h_m, 120)) for hh, h_m in
                        zip(hulls, (_hull(cam.project(P)), _hull(cam.project(P, right=True))))])
    stats = {"n_stereo": len(pts), "plane_inliers": int(inl.sum()),
             "plane_rms_mm": 1e3 * float(np.sqrt(np.mean(((pts[inl] @ n) - d) ** 2))),
             "outline_rms_px": float(np.sqrt(np.mean(r ** 2))), "outline_med_px": float(np.median(np.abs(r))),
             "band_mm": 1e3 * float(x[3]),
             "hulls_px": [h.tolist() for h in hulls]}
    if stats["plane_inliers"] < 50:
        raise SpongePoseError(f"top plane supported by only {stats['plane_inliers']} stereo points")
    return T_W_C, stats


def corners_W(model: SpongeModel = SpongeModel(), top: bool = True) -> np.ndarray:
    lx, ly, H = model.size[0] / 2, model.size[1] / 2, model.size[2]
    z = H if top else 0.0
    return np.array([[lx, ly, z], [-lx, ly, z], [-lx, -ly, z], [lx, -ly, z]])
