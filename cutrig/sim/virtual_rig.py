"""Hardware-free stand-in for the real rig: stereo images, two arms with FK error, load cells.

- ``StereoRenderer`` draws what the stereo pair sees: the bare base plate (no fiducials),
  the sponge (speckled orange top with the A/B marks, darker sides), instrument shafts and
  the yellow tool markers. Planes are homography-warped textures (2x supersampled), so the
  pictures are geometrically exact for an undistorted pinhole camera; noise is added.
- ``VirtualArm`` takes tool-pose commands in its base frame like a CRTK ``servo_cp`` and
  reports ``measured_cp``; the true pose differs by the FK error and the compliance of the
  instrument (ground truth in ``truth.py``).
- ``LoadCells`` turns a vertical point load on the sponge into the 8 raw channels.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import apply_T, inv_T, make_T
from ..io.base import ToolOffset, tool_frame
from .truth import CELL_XY, SPONGE_SIZE, ArmTruth, RigTruth

MARK_COLORS = {"A": (40, 200, 40), "B": (220, 60, 20)}      # BGR: green start, blue end
TOOL_MARKER_BGR = {"cutter": (20, 230, 240), "grasper": (210, 40, 200)}   # yellow, magenta
SPONGE_BGR, SIDE_BGR, PLATE_BGR = (50, 140, 230), (40, 105, 180), (38, 34, 30)
BASE_BGR = (110, 175, 205)          # cream foam base (rig.COLORS["foam"], shaded)
SCRUB_THICKNESS = 0.006             # orange scrub layer on top


# ---------------------------------------------------------------- arms
def tool_pose_W(tip_W: np.ndarray, rcm_W: np.ndarray, roll: float = 0.0, tilt: np.ndarray | None = None) -> np.ndarray:
    """T_W_E of an instrument through its RCM: z_E along the shaft toward the tip."""
    z = np.asarray(tip_W, float) - rcm_W
    if tilt is not None:                       # extra wrist rotation (rad, about x/y of the shaft frame)
        z = z / np.linalg.norm(z) + np.r_[tilt, 0.0]
    z /= np.linalg.norm(z)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    x, y = c * x + s * y, -s * x + c * y
    return make_T(np.c_[x, y, z], tip_W)


class VirtualArm(ToolOffset):
    """Reports and takes poses of its frame E (+ the software tool offset); the real tip is at
    truth.tool_E in E, which only the calibration (tilted touches) can find."""

    def __init__(self, truth: ArmTruth, rng: np.random.Generator, noise: float = 0.0001):
        self.t, self.rng, self.noise = truth, rng, noise
        self.T_B_E_cmd = None
        self.force_on_tool_W = np.zeros(3)

    # FK error model: measured = fk_err · scale+sag(true)
    def _distort(self, T: np.ndarray) -> np.ndarray:
        p = T[:3, 3]
        sag = self.t.sag * np.sin(2 * np.pi * p[0] / 0.12) * np.cos(2 * np.pi * p[1] / 0.12)
        out = T.copy()
        out[:3, 3] = self.t.fk_scale * p + np.array([0.0, 0.0, sag])
        return self.t.fk_err @ out

    def _undistort(self, T_meas: np.ndarray) -> np.ndarray:
        T = inv_T(self.t.fk_err) @ T_meas
        target = T[:3, 3].copy()
        p = target / self.t.fk_scale
        for _ in range(6):   # fixed point for the sag term
            sag = self.t.sag * np.sin(2 * np.pi * p[0] / 0.12) * np.cos(2 * np.pi * p[1] / 0.12)
            p = (target - np.array([0.0, 0.0, sag])) / self.t.fk_scale
        out = T.copy()
        out[:3, 3] = p
        return out

    def true_pose_W(self) -> np.ndarray:
        """Where the instrument tip really is: FK error, tool length, compliance deflection under load."""
        T = tool_frame(self.t.T_W_B @ self._undistort(self.T_B_E_cmd), self.t.tool_E)
        T[:3, 3] += self.t.compliance * self.force_on_tool_W
        return T

    def servo_cp(self, T_B_E: np.ndarray) -> None:
        self.T_B_E_cmd = self.from_tool(np.array(T_B_E, float))

    def measured_cp(self) -> np.ndarray:
        """FK reading (assumes the joint servo tracks the command; encoder noise added)."""
        T = self.to_tool(self.T_B_E_cmd)
        T[:3, 3] += self.noise * self.rng.standard_normal(3)
        return T

    def place_true(self, T_W_tip: np.ndarray) -> None:
        """Put the instrument tip at a TRUE world pose (sim only), as a hand-guided arm would be."""
        self.T_B_E_cmd = self._distort(inv_T(self.t.T_W_B) @ tool_frame(T_W_tip, -self.t.tool_E))


class LoadCells:
    """8 bar cells under the sponge; static split of a vertical load by force + moment balance."""

    def __init__(self, truth: RigTruth, rng: np.random.Generator):
        self.t, self.rng = truth, rng
        A = np.c_[np.ones(8), CELL_XY].T            # (3, 8)
        self._pinv = np.linalg.pinv(A)

    def split(self, fz: float, xy: np.ndarray) -> np.ndarray:
        return self._pinv @ np.r_[1.0, xy] * fz

    def raw_from_cells(self, cell_forces: np.ndarray) -> np.ndarray:
        f = cell_forces + self.t.cell_noise * self.rng.standard_normal(8)
        return f / self.t.cell_gain + self.t.cell_offset

    def read(self, loads: list[tuple[float, np.ndarray]] = ()) -> np.ndarray:
        cells = sum((self.split(fz, xy) for fz, xy in loads), np.zeros(8))
        return self.raw_from_cells(cells)


def foam_force(truth: RigTruth, tip_W: np.ndarray) -> float:
    """Virtual-rig foam: vertical force for a tip pressed below the true top (F = k d^n)."""
    d = truth.top - tip_W[2]
    inside = abs(tip_W[0]) < SPONGE_SIZE[0] / 2 and abs(tip_W[1]) < SPONGE_SIZE[1] / 2
    return float(truth.foam_k * d ** truth.foam_n) if (d > 0 and inside) else 0.0


# ---------------------------------------------------------------- stereo images
class StereoRenderer:
    SS = 2                      # supersampling

    def __init__(self, truth: RigTruth, seed: int = 0, noise: float = 2.0):
        self.t, self.noise = truth, noise
        self.rng = np.random.default_rng(seed)
        self.plate_tex, self.plate_geo = self._plate_texture()
        self.top_tex, self.top_geo = self._sponge_texture()

    # textures: (image, (origin_W, ex_W per px, ey_W per px))
    def _plate_texture(self, res=0.0003):
        w, h = 0.24, 0.18
        tex = np.full((int(h / res), int(w / res), 3), PLATE_BGR, np.uint8)
        tex = cv2.add(tex, self.rng.integers(0, 12, tex.shape, dtype=np.uint8))
        origin = np.array([-w / 2, h / 2, 0.0])
        return tex, (origin, np.array([res, 0, 0]), np.array([0, -res, 0]))

    def _sponge_texture(self, res=0.0001):
        w, h = SPONGE_SIZE[:2]
        H, W = int(h / res), int(w / res)
        tex = np.full((H, W, 3), SPONGE_BGR, np.uint8).astype(np.int16)
        # scrub-foam speckle (pores) at several scales so stereo matching has texture
        for scale, amp in ((7, 60), (19, 40), (45, 25)):
            n = self.rng.standard_normal((H // scale + 2, W // scale + 2))
            tex += (amp * cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC))[..., None].astype(np.int16)
        tex = np.clip(tex, 0, 255).astype(np.uint8)
        for key, xy in (("A", self.t.mark_a), ("B", self.t.mark_b)):
            c = (int((xy[0] + w / 2) / res), int((h / 2 - xy[1]) / res))
            cv2.circle(tex, c, int(0.0022 / res), MARK_COLORS[key], -1, cv2.LINE_AA)
        origin = np.array([-w / 2, h / 2, self.t.top])
        return tex, (origin, np.array([res, 0, 0]), np.array([0, -res, 0]))

    def _views(self):
        T_C_W = inv_T(self.t.T_W_C)
        T_R_W = make_T(self.t.cam.R, self.t.cam.T) @ T_C_W
        return ((self.t.cam.K1, T_C_W), (self.t.cam.K2, T_R_W))

    def _warp(self, canvas, tex, geo, K, T):
        o, ex, ey = geo
        Ks = K.copy()
        Ks[:2] *= self.SS
        H = Ks @ np.c_[T[:3, :3] @ ex, T[:3, :3] @ ey, apply_T(T, o)]
        size = (canvas.shape[1], canvas.shape[0])
        cv2.warpPerspective(tex, H, size, dst=canvas, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)

    def _px(self, K, T, p):
        q = apply_T(T, np.atleast_2d(p))
        uv = (q[:, :2] / q[:, 2:]) @ K[:2, :2].T + K[:2, 2]
        return uv * self.SS, q[:, 2]

    def render(self, tools: list[tuple[np.ndarray, np.ndarray, tuple]] = ()) -> tuple[np.ndarray, np.ndarray]:
        """tools: [(T_W_E true tool pose, marker_E, marker BGR)] -> (left, right) BGR images."""
        out = []
        w, h = self.t.cam.size
        for K, T in self._views():
            img = np.zeros((h * self.SS, w * self.SS, 3), np.uint8)
            self._warp(img, self.plate_tex, self.plate_geo, K, T)
            self._draw_sides(img, K, T)
            self._warp(img, self.top_tex, self.top_geo, K, T)
            for T_W_E, marker_E, bgr in tools:
                self._draw_tool(img, K, T, T_W_E, marker_E, bgr)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            img = np.clip(img + self.noise * self.rng.standard_normal(img.shape), 0, 255).astype(np.uint8)
            out.append(img)
        return out[0], out[1]

    def _draw_sides(self, img, K, T):
        lx, ly = SPONGE_SIZE[0] / 2, SPONGE_SIZE[1] / 2
        cam_W = apply_T(inv_T(T), np.zeros(3))
        for a, b, n in (((-lx, -ly), (lx, -ly), (0, -1)), ((lx, -ly), (lx, ly), (1, 0)),
                        ((lx, ly), (-lx, ly), (0, 1)), ((-lx, ly), (-lx, -ly), (-1, 0))):
            if np.dot(cam_W[:2] - np.array(a), n) <= 0:
                continue                                   # back face
            zs = self.t.top - SCRUB_THICKNESS              # orange scrub layer over the cream foam base
            for z0, z1, col in ((0.0, zs, BASE_BGR), (zs, self.t.top, SIDE_BGR)):
                quad = np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]])
                uv, _ = self._px(K, T, quad)
                cv2.fillConvexPoly(img, np.round(uv).astype(np.int32), col, cv2.LINE_AA)

    def _draw_tool(self, img, K, T, T_W_E, marker_E, bgr):
        tip, z = T_W_E[:3, 3], T_W_E[:3, 2]
        top_end = tip - 0.20 * z
        (uv, d) = self._px(K, T, np.array([tip - 0.004 * z, top_end]))
        width = max(2, int(round(K[0, 0] * self.SS * 0.008 / d.mean())))
        cv2.line(img, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), (25, 25, 25),
                 width, cv2.LINE_AA)
        # jaw/blade: thin bright segment at the very tip
        uv2, _ = self._px(K, T, np.array([tip, tip - 0.006 * z]))
        cv2.line(img, tuple(np.round(uv2[0]).astype(int)), tuple(np.round(uv2[1]).astype(int)), (170, 170, 175),
                 max(2, width // 3), cv2.LINE_AA)
        m_W = apply_T(T_W_E, marker_E)
        uvm, dm = self._px(K, T, m_W)
        r = max(3, int(round(K[0, 0] * self.SS * 0.0025 / dm[0])))
        cv2.circle(img, tuple(np.round(uvm[0]).astype(int)), r, bgr, -1, cv2.LINE_AA)
