"""ROS2 stand-in for the testbed: publishes the virtual rig on the same topics as the real one.

  /PSM1/measured_cp, /PSM2/measured_cp   geometry_msgs/PoseStamped   100 Hz  (cutter, grasper)
  /PSM1/servo_cp,    /PSM2/servo_cp      geometry_msgs/PoseStamped   subscribed
  /stereo/left/image_raw, /stereo/right/image_raw   sensor_msgs/Image bgr8  ~10 Hz
  /loadcells/raw                         std_msgs/Float32MultiArray  100 Hz

Lets scripts/real/*.py run unchanged against simulation (config/rig_sim_ros.json):

    python scripts/sim/ros_fake_rig.py &
    python scripts/real/cut.py --config config/rig_sim_ros.json --calib outputs/sim_calib/rig_calibration.json
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cutrig.io.ros2_io import T_to_pose, pose_to_T
from cutrig.sim.sim_io import VirtualRigIO
from cutrig.sim.truth import default_truth

TOPICS = {"cutter": "/PSM1", "grasper": "/PSM2"}
DT = 0.01


class FakeRig(Node):
    def __init__(self, seed: int = 7):
        super().__init__("fake_rig")
        self.rig = VirtualRigIO(default_truth(seed), seed=seed)
        self.lock = threading.Lock()
        self.pub_cp = {k: self.create_publisher(PoseStamped, v + "/measured_cp", 10) for k, v in TOPICS.items()}
        for k, v in TOPICS.items():
            self.create_subscription(PoseStamped, v + "/servo_cp", lambda m, k=k: self.on_servo(k, m), 10)
        self.pub_f = self.create_publisher(Float32MultiArray, "/loadcells/raw", 10)
        self.pub_l = self.create_publisher(Image, "/stereo/left/image_raw", 2)
        self.pub_r = self.create_publisher(Image, "/stereo/right/image_raw", 2)
        self.create_timer(DT, self.tick)
        self.cam_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.cam_thread.start()
        self.get_logger().info("fake rig up")

    def on_servo(self, arm: str, msg: PoseStamped):
        with self.lock:
            self.rig.arms[arm].servo_cp(pose_to_T(msg, 1.0))

    def tick(self):
        with self.lock:
            self.rig.step(DT)
            stamp = self.get_clock().now().to_msg()
            for k, arm in self.rig.arms.items():
                self.pub_cp[k].publish(T_to_pose(arm.measured_cp(), 1.0, "base", stamp))
            raw = self.rig.force.read()
        self.pub_f.publish(Float32MultiArray(data=[float(x) for x in raw]))

    def camera_loop(self):
        while rclpy.ok():
            with self.lock:
                tools = [(a.true_pose_W(), a.t.marker_E) for a in self.rig.arms.values()]
                cmd = [a.T_B_E_cmd for a in self.rig.arms.values()]
            from cutrig.sim.virtual_rig import TOOL_MARKER_BGR
            L, R = self.rig.renderer.render([(T, m, TOOL_MARKER_BGR[k]) for (T, m), k, c
                                             in zip(tools, self.rig.arms, cmd) if c is not None])
            stamp = self.get_clock().now().to_msg()
            for pub, img in ((self.pub_l, L), (self.pub_r, R)):
                msg = Image(height=img.shape[0], width=img.shape[1], encoding="bgr8", step=img.shape[1] * 3,
                            data=np.ascontiguousarray(img).tobytes())
                msg.header.stamp = stamp
                pub.publish(msg)
            time.sleep(0.08)


def main() -> int:
    rclpy.init()
    node = FakeRig()
    exe = MultiThreadedExecutor()
    exe.add_node(node)
    try:
        exe.spin()
    except KeyboardInterrupt:
        pass
    if rclpy.ok():
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
