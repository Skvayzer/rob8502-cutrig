"""Ground truth of the simulated rig: what calibration must recover.

Geometry follows sofa-force-twin/scenes/rig.py (copied, so this module needs no SOFA):
W = sponge frame, origin at the centre of the sponge bottom, x along the 86 mm side, z up.

Errors deliberately put into the simulated hardware:
- arm FK: a constant base error (what registration absorbs) + 1 % scale + a small
  position-dependent sag (what the affine correction can partly absorb);
- tool marker offset in the tool frame, unknown to the calibration;
- tool length: the frame E the arm reports is not at the instrument tip (tool_E: the tip in E,
  a few mm off like a mis-measured TCP; the Nova 2 flange would be ~0.4 m);
- instrument compliance (tip deflects under load, cable-driven instruments do);
- load cells: per-channel gain and offset;
- sponge: actual top 1.2 mm higher than nominal (real foam thickness is not exact).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry import make_T
from ..stereo import StereoCamera

SPONGE_SIZE = (0.086, 0.071, 0.021)
TOP_NOMINAL = SPONGE_SIZE[2]
TOP_OFFSET = 0.0012            # true top above nominal (only in the virtual rig; SOFA top is exact)

# Load-cell contact patch centres (xy), CH1..CH8 as in rig.CELLS (inset 6 mm under the sponge).
_LX, _LY, _PO, _IN = SPONGE_SIZE[0] / 2, SPONGE_SIZE[1] / 2, 0.014, 0.006
CELL_XY = np.array([(-_PO, _LY - _IN), (_PO, _LY - _IN), (_LX - _IN, _PO), (_LX - _IN, -_PO),
                    (_PO, -_LY + _IN), (-_PO, -_LY + _IN), (-_LX + _IN, -_PO), (-_LX + _IN, _PO)])

# Cut marks on the sponge top. In the SOFA scene the cut can only run on the split plane x=CUT_X.
CUT_X = 0.022
MARK_A = np.array([CUT_X, -0.015])
MARK_B = np.array([CUT_X, 0.015])


def look_at(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """T_W_C of an OpenCV camera (z forward, y down) at `eye` looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.c_[x, y, z], eye)


def stereo_camera(width=1280, height=720, f=950.0, baseline=0.06) -> StereoCamera:
    K = np.array([[f, 0, width / 2 - 3.5], [0, f, height / 2 + 2.0], [0, 0, 1]])
    K2 = K.copy()
    K2[0, 0] *= 1.002
    R = Rotation.from_euler("xyz", [0.2, -0.6, 0.1], degrees=True).as_matrix()   # slight toe-in
    return StereoCamera(K, np.zeros(5), K2, np.zeros(5), R, np.array([-baseline, 0.001, 0.0005]), (width, height))


@dataclass
class ArmTruth:
    name: str
    T_W_B: np.ndarray
    rcm_W: np.ndarray                   # remote centre of motion (shaft pivot) in W
    marker_E: np.ndarray                # tool marker in tool frame E (z_E along shaft toward tip)
    fk_err: np.ndarray                  # constant 4x4 error applied to FK
    fk_scale: float = 1.01
    sag: float = 0.0008                 # amplitude of the position-dependent FK error [m]
    compliance: float = 0.0008          # tip deflection per newton [m/N]
    tool_E: np.ndarray = field(default_factory=lambda: np.zeros(3))   # true tip in the reported frame E


@dataclass
class RigTruth:
    cam: StereoCamera
    T_W_C: np.ndarray
    arms: dict[str, ArmTruth]
    top: float = TOP_NOMINAL + TOP_OFFSET
    cell_gain: np.ndarray = field(default_factory=lambda: np.ones(8))     # raw = f / gain + offset
    cell_offset: np.ndarray = field(default_factory=lambda: np.zeros(8))
    cell_noise: float = 0.004           # [N]
    foam_k: float = 900.0               # virtual-rig foam F = k d^n (SOFA has its own physics)
    foam_n: float = 1.3
    mark_a: np.ndarray = field(default_factory=lambda: MARK_A.copy())
    mark_b: np.ndarray = field(default_factory=lambda: MARK_B.copy())


def default_truth(seed: int = 7, top_offset: float = TOP_OFFSET) -> RigTruth:
    rng = np.random.default_rng(seed)
    T_W_C = look_at([0.01, -0.17, 0.25], [0.0, 0.0, 0.012])
    rot = lambda deg: Rotation.from_euler("xyz", deg, degrees=True).as_matrix()
    arms = {
        # cutter on the right, grasper on the left, both reaching in from behind (+y) like the photo
        "cutter": ArmTruth("cutter", make_T(rot([0, 0, 200]), [0.33, 0.20, 0.05]),
                           rcm_W=np.array([0.11, 0.07, 0.16]), marker_E=np.array([0.0015, -0.001, -0.016]),
                           fk_err=make_T(rot([0.4, -0.3, 0.5]), [0.0025, -0.0015, 0.002]),
                           tool_E=np.array([0.0007, -0.0004, 0.006])),
        "grasper": ArmTruth("grasper", make_T(rot([0, 0, -20]), [-0.33, 0.20, 0.05]),
                            rcm_W=np.array([-0.11, 0.07, 0.16]), marker_E=np.array([-0.001, 0.0015, -0.016]),
                            fk_err=make_T(rot([-0.3, 0.2, -0.4]), [-0.002, 0.002, -0.0015]),
                            tool_E=np.array([-0.0005, 0.0006, -0.005])),
    }
    return RigTruth(stereo_camera(), T_W_C, arms, top=TOP_NOMINAL + top_offset,
                    cell_gain=1.0 + 0.06 * rng.standard_normal(8), cell_offset=0.3 * rng.standard_normal(8))
