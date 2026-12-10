"""Hardware interfaces. Calibration procedures and the cut controller only talk to these.

Implementations: ``cutrig.sim.sim_io`` (virtual rig and SOFA) and ``cutrig.io.ros2_io``
(real testbed over ROS2, CRTK-style arm topics).
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class SafetyError(RuntimeError):
    """A command or a sensor reading was refused for safety; the refused command was not sent."""


MAX_TOOL = 1.0                  # longest accepted tool offset [m] (Nova 2 reach is 0.625 m)


def tool_frame(T: np.ndarray, d_E: np.ndarray) -> np.ndarray:
    """T·Trans(d_E): the frame at point d_E of frame T, same orientation (new array)."""
    out = np.array(T, float)
    out[:3, 3] = out[:3, 3] + out[:3, :3] @ np.asarray(d_E, float)
    return out


class ToolOffset:
    """Software tool point for an arm driver, like the tool (TCP) setting of a robot controller.

    The driver reports and takes poses of the frame E its controller gives (the flange, or the
    controller's own tool). After ``set_tool(d_E)`` it reports and takes E·Trans(d_E) instead,
    so the rest of the code works with the instrument tip. d_E comes from the tilted corner
    touches (calibration.solve_arm_touch) and is stored as ArmCalibration.tool_offset_E.
    """
    tool_E = np.zeros(3)        # replaced, never mutated in place, by set_tool

    def set_tool(self, d_E) -> None:
        d = np.asarray(d_E, float).reshape(3)
        if not np.all(np.isfinite(d)) or np.linalg.norm(d) > MAX_TOOL:
            raise ValueError(f"tool offset {d} m is not finite or longer than {MAX_TOOL} m")
        self.tool_E = d.copy()

    def to_tool(self, T_raw: np.ndarray) -> np.ndarray:
        return tool_frame(T_raw, self.tool_E)

    def from_tool(self, T_tool: np.ndarray) -> np.ndarray:
        return tool_frame(T_tool, -self.tool_E)


class ArmIO(Protocol):
    name: str

    def measured_cp(self) -> np.ndarray:
        """4x4 tool pose T_B_E from forward kinematics (tip frame, z_E along the shaft toward the tip)."""

    def servo_cp(self, T_B_E: np.ndarray) -> None:
        """Stream a Cartesian set-point in the arm base frame (small steps, called every control tick)."""

    # Optional (ToolOffset): tool_E (current software tool offset in E [m]) and set_tool(d_E).


class StereoIO(Protocol):
    def grab(self) -> tuple[np.ndarray, np.ndarray, float]:
        """(left BGR, right BGR, timestamp [s]) of a synchronised pair."""


class ForceIO(Protocol):
    def read(self) -> np.ndarray:
        """Raw load-cell channels (C,), uncalibrated."""


class RigIO(Protocol):
    arms: dict[str, ArmIO]
    stereo: StereoIO
    force: ForceIO

    def now(self) -> float: ...

    def step(self, dt: float) -> None:
        """Let time pass: the simulator integrates, the real rig sleeps / spins ROS callbacks."""

    def operator(self, task: dict) -> None:
        """Ask the operator for a manual action and wait until it is done.

        task["kind"]: "touch" (hold arm task["arm"]'s tip on task["label"] at task["point_W"];
        task["corner"] = (sx, sy) signs when it is a sponge top corner), "load" (put
        task["weight_N"] at task["xy"] on the sponge), "unload", "release" (let go of the arm:
        the program moves it next). task["text"] is the human message. The real rig prints it
        and waits for ENTER; the simulator performs it.
        """
