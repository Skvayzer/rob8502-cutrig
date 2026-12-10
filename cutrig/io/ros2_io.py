"""RigIO for the real testbed over ROS2 (rclpy). Untested against the real rig: check topics first.

Topic layout (all names/types in ``config/rig_real.json`` -> "ros"):
  arms     CRTK-style (dVRK convention):  <ns>/measured_cp  geometry_msgs/PoseStamped  (sub)
                                          <ns>/servo_cp     geometry_msgs/PoseStamped  (pub)
           If the arm driver speaks another interface, bridge it to these two topics.
  stereo   left/right sensor_msgs/Image (bgr8/rgb8/mono8) or CompressedImage, approx. synchronised
  force    std_msgs/Float32MultiArray or Float64MultiArray, one value per load-cell channel
           (or geometry_msgs/WrenchStamped: channels = [fz])

Units: positions in metres unless "position_scale" says otherwise (e.g. 0.001 for mm drivers).
Safety: ``servo_cp`` refuses steps longer than ``max_step`` and raises if measured_cp is stale.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, WrenchStamped
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image
    from std_msgs.msg import Float32MultiArray, Float64MultiArray
except ImportError as e:  # pragma: no cover - only on machines with ROS2
    raise ImportError("ros2_io needs a sourced ROS2 environment (rclpy, geometry_msgs, sensor_msgs)") from e

import cv2

from ..geometry import make_T


class SafetyError(RuntimeError):
    pass


def pose_to_T(msg, scale: float) -> np.ndarray:
    p, q = msg.pose.position, msg.pose.orientation
    return make_T(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), np.array([p.x, p.y, p.z]) * scale)


def T_to_pose(T: np.ndarray, scale: float, frame: str, stamp) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id, msg.header.stamp = frame, stamp
    t = T[:3, 3] / scale
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, t)
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = map(float, q)
    return msg


def image_to_bgr(msg) -> np.ndarray:
    if isinstance(msg, CompressedImage):
        return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    ch = {"bgr8": 3, "rgb8": 3, "mono8": 1, "bgra8": 4, "rgba8": 4}[msg.encoding]
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    conv = {"rgb8": cv2.COLOR_RGB2BGR, "mono8": cv2.COLOR_GRAY2BGR, "bgra8": cv2.COLOR_BGRA2BGR,
            "rgba8": cv2.COLOR_RGBA2BGR}.get(msg.encoding)
    return cv2.cvtColor(img, conv) if conv is not None else img.copy()


class RosArm:
    def __init__(self, node: Node, name: str, cfg: dict):
        self.name, self.node = name, node
        self.scale = float(cfg.get("position_scale", 1.0))
        self.frame = cfg.get("frame_id", "")
        self.max_step = float(cfg.get("max_step", 0.002))       # [m] per servo_cp call
        self.max_rot_deg = float(cfg.get("max_rot_deg", 3.0))  # per servo_cp call
        self.stale = float(cfg.get("stale_s", 0.2))
        self._T, self._t = None, 0.0
        self._lock = threading.Lock()
        node.create_subscription(PoseStamped, cfg["measured_cp"], self._cb, qos_profile_sensor_data)
        self.pub = node.create_publisher(PoseStamped, cfg["servo_cp"], 10)

    def _cb(self, msg):
        with self._lock:
            self._T, self._t = pose_to_T(msg, self.scale), time.monotonic()

    def measured_cp(self) -> np.ndarray:
        with self._lock:
            if self._T is None or time.monotonic() - self._t > self.stale:
                raise SafetyError(f"{self.name}: measured_cp stale or missing")
            return self._T.copy()

    def servo_cp(self, T_B_E: np.ndarray) -> None:
        T_B_E = np.asarray(T_B_E, float)
        if not np.all(np.isfinite(T_B_E)):
            raise SafetyError(f"{self.name}: non-finite servo_cp refused")
        ref = self.measured_cp()          # vs the measured pose: also safe after hand-guiding
        step = np.linalg.norm(T_B_E[:3, 3] - ref[:3, 3])
        if not step <= self.max_step:
            raise SafetyError(f"{self.name}: servo_cp step {step * 1e3:.1f} mm > {self.max_step * 1e3:.1f} mm")
        cos = np.clip((np.trace(ref[:3, :3].T @ T_B_E[:3, :3]) - 1) / 2, -1, 1)
        if not np.degrees(np.arccos(cos)) <= self.max_rot_deg:
            raise SafetyError(f"{self.name}: servo_cp rotation {np.degrees(np.arccos(cos)):.1f} deg "
                              f"> {self.max_rot_deg} deg")
        self.pub.publish(T_to_pose(T_B_E, self.scale, self.frame, self.node.get_clock().now().to_msg()))


class RosStereo:
    def __init__(self, node: Node, cfg: dict):
        typ = CompressedImage if cfg.get("compressed", False) else Image
        self.max_dt = float(cfg.get("max_sync_s", 0.02))
        self.latency = float(cfg.get("latency_s", 0.03))
        self._l, self._r = None, None
        self._lock = threading.Lock()
        node.create_subscription(typ, cfg["left"], lambda m: self._cb("l", m), qos_profile_sensor_data)
        node.create_subscription(typ, cfg["right"], lambda m: self._cb("r", m), qos_profile_sensor_data)

    def _cb(self, side, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        with self._lock:
            setattr(self, "_" + side, (msg, t, time.monotonic()))

    def grab(self, timeout: float = 1.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                left, right = self._l, self._r
            if left is not None and right is not None and abs(left[1] - right[1]) <= self.max_dt:
                with self._lock:
                    self._l = self._r = None                    # consume: next grab gets a new pair
                # time base = arrival on the monotonic clock (what RosRig.now() uses), minus the
                # configured transport/exposure latency
                t_arrival = min(left[2], right[2]) - self.latency
                return image_to_bgr(left[0]), image_to_bgr(right[0]), t_arrival
            time.sleep(0.003)
        raise TimeoutError("no synchronised stereo pair")


class RosForce:
    def __init__(self, node: Node, cfg: dict):
        typ = {"Float32MultiArray": Float32MultiArray, "Float64MultiArray": Float64MultiArray,
               "WrenchStamped": WrenchStamped}[cfg.get("type", "Float32MultiArray")]
        self._x, self._t = None, 0.0
        self.stale = float(cfg.get("stale_s", 0.1))
        node.create_subscription(typ, cfg["topic"], self._cb, qos_profile_sensor_data)

    def _cb(self, msg):
        self._x = np.array([msg.wrench.force.z]) if isinstance(msg, WrenchStamped) else np.array(msg.data, float)
        self._t = time.monotonic()

    def read(self) -> np.ndarray:
        if self._x is None or time.monotonic() - self._t > self.stale:
            raise SafetyError("load cells stale or missing")
        if not np.all(np.isfinite(self._x)):
            raise SafetyError("non-finite load-cell value")
        return self._x.copy()


class RosRig:
    """RigIO over ROS2. Use as a context manager: spins a background executor thread."""

    def __init__(self, ros_cfg: dict):
        rclpy.init()
        self.node = Node("cutrig")
        self.arms = {k: RosArm(self.node, k, v) for k, v in ros_cfg["arms"].items()}
        self.stereo = RosStereo(self.node, ros_cfg["stereo"])
        self.force = RosForce(self.node, ros_cfg["force"])
        self.exe = MultiThreadedExecutor()
        self.exe.add_node(self.node)
        self.thread = threading.Thread(target=self.exe.spin, daemon=True)
        self._next = None

    def __enter__(self):
        self.thread.start()
        deadline = time.monotonic() + 5.0
        while True:                                  # wait for first messages
            try:
                for a in self.arms.values():
                    a.measured_cp()
                self.force.read()
                return self
            except SafetyError as e:
                if time.monotonic() > deadline:
                    self.__exit__(None, None, None)
                    raise TimeoutError(f"no data from the rig after 5 s: {e}") from e
                time.sleep(0.05)

    def __exit__(self, *exc):
        self.exe.shutdown()
        self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def now(self) -> float:
        return time.monotonic()

    def step(self, dt: float) -> None:
        """Fixed-rate tick: sleep until the next multiple of dt."""
        now = time.monotonic()
        self._next = now + dt if self._next is None or self._next < now - dt else self._next + dt
        time.sleep(max(0.0, self._next - time.monotonic()))

    def operator(self, task: dict) -> None:
        input(f"\n>>> {task.get('text', task)}  ")
