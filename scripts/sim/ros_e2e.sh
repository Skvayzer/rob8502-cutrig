#!/usr/bin/env bash
# End-to-end check of the REAL ROS2 code path against the fake rig, inside the osrf/ros:humble image.
#   scripts/sim/ros_e2e.sh            (needs docker + osrf/ros:humble-desktop-full, network for pip)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
docker run --rm -e HOST_ID="$(id -u):$(id -g)" -v "$HERE":/ws -w /ws osrf/ros:humble-desktop-full bash -c '
  set -e
  (apt-get update -qq && apt-get install -y -qq python3-pip) >/dev/null 2>&1
  pip3 install -q "opencv-contrib-python-headless==4.10.0.84" >/dev/null 2>&1
  source /opt/ros/humble/setup.bash
  python3 scripts/sim/ros_fake_rig.py > /tmp/fake.log 2>&1 &
  sleep 3
  rc=0
  python3 scripts/real/cut.py --config config/rig_sim_ros.json --calib outputs/sim_calib/rig_calibration.json --yes "$@" || rc=$?
  kill %1 || true
  tail -3 /tmp/fake.log
  chown -R "$HOST_ID" outputs || true
  exit $rc
' bash "$@"
