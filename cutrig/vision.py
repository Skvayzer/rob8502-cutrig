"""Image measurements: coloured marks (cut start A / end B), tool markers, the sponge surface.

Everything returns pixel coordinates; ``locate_*`` helpers pair left/right detections and
triangulate them with a ``StereoCamera`` into the left-camera frame C. No fiducials are used:
the camera is located from the sponge itself (``sponge_pose.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .stereo import StereoCamera


@dataclass(frozen=True)
class HSVRange:
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]

    def mask(self, img_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lo, hi = np.array(self.lo), np.array(self.hi)
        if lo[0] <= hi[0]:
            return cv2.inRange(hsv, lo, hi)
        # hue wrap-around (red): lo.h > hi.h
        return cv2.inRange(hsv, lo, np.array([179, *hi[1:]])) | cv2.inRange(hsv, np.array([0, *lo[1:]]), hi)

    @staticmethod
    def from_json(d: dict) -> HSVRange:
        return HSVRange(tuple(d["lo"]), tuple(d["hi"]))


def blobs(img_bgr: np.ndarray, hsv: HSVRange, min_area: float = 6.0,
          max_area: float = 5e4) -> list[tuple[np.ndarray, float]]:
    """Centroids (sub-pixel, intensity-weighted on the mask) and areas of colour blobs, largest first."""
    m = hsv.mask(img_bgr)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m)
    out = [(cents[k], float(stats[k, cv2.CC_STAT_AREA])) for k in range(1, n)
           if min_area <= stats[k, cv2.CC_STAT_AREA] <= max_area]
    return sorted(out, key=lambda b: -b[1])


def match_stereo(cam: StereoCamera, uv_l: list[np.ndarray], uv_r: list[np.ndarray],
                 max_epi_px: float = 2.0) -> list[tuple[int, int]]:
    """Greedy left/right pairing of point features by epipolar distance (one-to-one)."""
    if not uv_l or not uv_r:
        return []
    L, R = np.array(uv_l), np.array(uv_r)
    cost = np.array([[cam.epipolar_error(L[i:i + 1], R[j:j + 1])[0] for j in range(len(R))] for i in range(len(L))])
    pairs, used_l, used_r = [], set(), set()
    for i, j in sorted(np.ndindex(cost.shape), key=lambda ij: cost[ij]):
        if cost[i, j] > max_epi_px:
            break
        if i in used_l or j in used_r:
            continue
        # positive depth check: in a rectified-like rig the left x is larger than the right x
        p, err = cam.triangulate(L[i], R[j])
        if p[0, 2] <= 0 or err[0] > max_epi_px * 2:
            continue
        pairs.append((i, j))
        used_l.add(i)
        used_r.add(j)
    return pairs


def locate_blobs(cam: StereoCamera, img_l: np.ndarray, img_r: np.ndarray, hsv: HSVRange,
                 max_count: int = 4, **kw) -> np.ndarray:
    """3D positions in C of up to `max_count` colour blobs seen in both images (largest first)."""
    bl = [c for c, _ in blobs(img_l, hsv, **kw)[:max_count * 2]]
    br = [c for c, _ in blobs(img_r, hsv, **kw)[:max_count * 2]]
    pairs = match_stereo(cam, bl, br)[:max_count]
    if not pairs:
        return np.zeros((0, 3))
    p, _ = cam.triangulate(np.array([bl[i] for i, _ in pairs]), np.array([br[j] for _, j in pairs]))
    return p


def surface_points(cam: StereoCamera, img_l: np.ndarray, img_r: np.ndarray, region: HSVRange,
                   step: int = 6, num_disp: int = 256, block: int = 5) -> np.ndarray:
    """Dense stereo (rectify + SGBM) on pixels of `region` colour (the sponge) -> (N,3) points in C.

    Samples every `step`-th pixel of the rectified left image; points are returned in the
    unrectified left camera frame C.
    """
    w, h = cam.size
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(cam.K1, cam.D1, cam.K2, cam.D2, (w, h), cam.R, cam.T.reshape(3, 1), alpha=0)
    m1 = cv2.initUndistortRectifyMap(cam.K1, cam.D1, R1, P1, (w, h), cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(cam.K2, cam.D2, R2, P2, (w, h), cv2.CV_32FC1)
    rl = cv2.remap(img_l, *m1, cv2.INTER_LINEAR)
    rr = cv2.remap(img_r, *m2, cv2.INTER_LINEAR)
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                 P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(rl, rr).astype(np.float32) / 16.0
    mask = cv2.erode(region.mask(rl), np.ones((9, 9), np.uint8)) > 0
    sel = np.zeros_like(mask)
    sel[::step, ::step] = True
    ok = mask & sel & (disp > 1.0)
    xyz = cv2.reprojectImageTo3D(disp, Q)[ok]          # rectified-left frame
    return xyz @ R1                                     # back to C: p_C = R1^T p_rect
