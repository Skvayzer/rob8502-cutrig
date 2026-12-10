"""Cut start/end marks: find the A (green) and B (blue) dots with the stereo pair, return them in W.

The triangulated dot centre is snapped onto the calibrated sponge plane along the camera ray
(more accurate in height than triangulation; xy is barely affected for a steep view).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Plane, apply_T
from .stereo import StereoCamera
from .vision import HSVRange, locate_blobs


@dataclass(frozen=True)
class Marks:
    a_W: np.ndarray
    b_W: np.ndarray
    n_frames: int
    spread_mm: float               # max frame-to-frame scatter of the dot positions

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.b_W[:2] - self.a_W[:2]))

    def to_json(self) -> dict:
        return {"A_W": self.a_W.tolist(), "B_W": self.b_W.tolist(), "length_mm": self.length * 1e3,
                "n_frames": self.n_frames, "spread_mm": self.spread_mm}


def snap_to_plane(p_W: np.ndarray, cam_W: np.ndarray, plane: Plane) -> np.ndarray:
    """Intersect the ray camera -> p_W with the plane."""
    d = p_W - cam_W
    n = np.array([-plane.b, -plane.c, 1.0])
    denom = n @ d
    if abs(denom) < 1e-9:
        return p_W
    lam = (plane.a - n @ cam_W) / denom        # n·x = a for points on z = a + b x + c y
    return cam_W + lam * d


def find_marks(cam: StereoCamera, frames: list[tuple[np.ndarray, np.ndarray]], T_W_C: np.ndarray,
               hsv_a: HSVRange, hsv_b: HSVRange, plane: Plane | None = None) -> Marks:
    """Median position over several stereo frames. Raises ValueError when a mark is not found."""
    cam_W = T_W_C[:3, 3]
    got = {"A": [], "B": []}
    for L, R in frames:
        for key, hsv in (("A", hsv_a), ("B", hsv_b)):
            p = locate_blobs(cam, L, R, hsv, max_count=1, min_area=8)
            if len(p):
                q = apply_T(T_W_C, p[0])
                got[key].append(snap_to_plane(q, cam_W, plane) if plane is not None else q)
    for key in got:
        if len(got[key]) < max(1, len(frames) // 2):
            raise ValueError(f"mark {key} seen in {len(got[key])}/{len(frames)} frames")
    a, b = (np.median(got[k], axis=0) for k in ("A", "B"))
    spread = max(float(np.ptp(np.array(got[k])[:, :2], axis=0).max()) for k in got) * 1e3
    return Marks(a, b, len(frames), spread)
