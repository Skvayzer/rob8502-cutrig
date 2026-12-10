"""Hardware interfaces. Calibration procedures and the cut controller only talk to these.

Implementations: ``cutrig.sim.sim_io`` (virtual rig and SOFA) and ``cutrig.io.ros2_io``
(real testbed over ROS2, CRTK-style arm topics).
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class SafetyError(RuntimeError):
    """A command or a sensor reading was refused for safety; the refused command was not sent."""


class ArmIO(Protocol):
    name: str

    def measured_cp(self) -> np.ndarray:
        """4x4 tool pose T_B_E from forward kinematics (tip frame, z_E along the shaft toward the tip)."""

    def servo_cp(self, T_B_E: np.ndarray) -> None:
        """Stream a Cartesian set-point in the arm base frame (small steps, called every control tick)."""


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
