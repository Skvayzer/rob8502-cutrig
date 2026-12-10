"""RigIO for the virtual rig (no physics engine): kinematic arms, toy foam, rendered stereo.

Used to exercise the full calibration procedure quickly. The SOFA runner (``sofa_runner.py``)
reuses the same arms, renderer and load-cell model but takes forces from SOFA.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..geometry import make_T
from .truth import SPONGE_SIZE, RigTruth
from .virtual_rig import (
    TOOL_MARKER_BGR,
    LoadCells,
    StereoRenderer,
    VirtualArm,
    foam_force,
    tool_pose_W,
)


class _Stereo:
    def __init__(self, rig: VirtualRigIO):
        self.rig = rig

    def grab(self):
        tools = [(a.true_pose_W(), a.t.marker_E, TOOL_MARKER_BGR[k]) for k, a in self.rig.arms.items() if a.T_B_E_cmd is not None]
        L, R = self.rig.renderer.render(tools)
        return L, R, self.rig.t


class _Force:
    def __init__(self, rig: VirtualRigIO):
        self.rig = rig

    def read(self):
        return self.rig.cells.read(self.rig.loads())


class VirtualRigIO:
    def __init__(self, truth: RigTruth, seed: int = 1, park: bool = True):
        self.truth = truth
        self.rng = np.random.default_rng(seed)
        self.arms = {k: VirtualArm(a, self.rng) for k, a in truth.arms.items()}
        self.renderer = StereoRenderer(truth, seed=seed)
        self.cells = LoadCells(truth, self.rng)
        self.stereo, self.force = _Stereo(self), _Force(self)
        self.t = 0.0
        self.weights: list[tuple[float, np.ndarray]] = []
        if park:
            for a in self.arms.values():      # start parked 6 cm above the sponge, off to the side
                side = np.sign(a.t.rcm_W[0])
                a.place_true(tool_pose_W(np.array([0.03 * side, 0.0, truth.top + 0.06]), a.t.rcm_W))

    def now(self) -> float:
        return self.t

    def _contact(self):
        """Foam reaction on each arm (vertical), solved with the compliance in the loop."""
        for a in self.arms.values():
            a.force_on_tool_W = np.zeros(3)
            for _ in range(8):
                f = foam_force(self.truth, a.true_pose_W()[:3, 3])
                a.force_on_tool_W = 0.5 * a.force_on_tool_W + 0.5 * np.array([0.0, 0.0, f])

    def loads(self):
        out = list(self.weights)
        for a in self.arms.values():
            if a.T_B_E_cmd is not None and a.force_on_tool_W[2] > 0:
                out.append((a.force_on_tool_W[2], a.true_pose_W()[:2, 3]))
        return out

    def step(self, dt: float) -> None:
        self.t += dt
        self._contact()

    def operator(self, task: dict) -> None:
        kind = task["kind"]
        if kind == "touch":
            arm = self.arms[task["arm"]]
            if task.get("corner") is not None:      # the physical top corner (true top, not the nominal one)
                sx, sy = task["corner"]
                p = np.array([sx * SPONGE_SIZE[0] / 2, sy * SPONGE_SIZE[1] / 2, self.truth.top])
            else:
                p = np.asarray(task["point_W"], float)
            p = p + 0.0004 * self.rng.standard_normal(3)
            T = tool_pose_W(p, arm.t.rcm_W, roll=self.rng.uniform(-0.5, 0.5))
            if task.get("tilt"):            # lean the top of the instrument toward toward_W, tip kept on p
                u = np.r_[np.asarray(task["tilt"]["toward_W"], float)[:2], 0.0]
                axis = np.cross([0.0, 0.0, 1.0], u / np.linalg.norm(u))
                deg = task["tilt"]["deg"] * self.rng.uniform(0.8, 1.2)
                T = make_T(Rotation.from_rotvec(np.radians(deg) * axis).as_matrix() @ T[:3, :3], T[:3, 3])
            arm.place_true(T)
        elif kind == "load":
            self.weights.append((float(task["weight_N"]), np.asarray(task["xy"], float)))
        elif kind == "unload":
            self.weights = []
        self._contact()
