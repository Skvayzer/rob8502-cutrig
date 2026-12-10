# Simulation results (2026-12-10)

## Calibration on the virtual rig (no fiducials)

Command: `python scripts/sim/calibrate_sim.py` (seed 7, about 50 s). Status: OK.

The camera is located from the sponge itself (stereo top plane + known 86 × 71 mm outline), and the
arms from a coarse-to-fine sweep of a coloured tool sticker; nobody touches anything.

W is anchored at the nominal sponge thickness (21 mm). The virtual sponge is 1.2 mm thicker, so
the calibrated W sits 1.2 mm above the truth frame, and errors are scored in the calibrated frame.

| quantity | error vs ground truth |
|---|---|
| camera pose, at the sponge (27 points over the work volume) | 0.24 mm RMS, max 0.37 mm |
| camera pose, at the camera centre | 0.67 mm, 0.16° |
| cutter tip in W, 200 validation poses | 0.65 mm RMS (z 0.48) |
| grasper tip in W | 0.62 mm RMS |
| summed Fz, random loads 0.2–4 N | 13 mN RMS |
| foam law F(d), 1–4 mm | +1 … +18 % |
| instrument compliance | 0.77 vs 0.80 mm/N |

The ArUco-board version gave 0.42 mm (camera) and 0.59 / 0.67 mm (tips), so dropping the markers
costs nothing measurable here.

## ROS2 path

`scripts/sim/ros_e2e.sh` runs `scripts/real/cut.py` unchanged in `osrf/ros:humble` against
`ros_fake_rig.py`: DONE, 99.5 Hz loop, target 4 mm with a 1.5 mm sawing stroke (estimated depth
swings 2.3–4.2 mm), lateral error under 0.40 mm.

## Closed-loop sawing cut in the SOFA twin

Pending: the runs with the final cutting rule (`scripts/sim/sofa_kerf.py`: material removal, 0.8 N to
pierce the top layer, sharp below) are being regenerated; this section is filled in from
`outputs/*/result.json` when they finish.

Earlier runs with a force-gated removal rule (the kerf stalled after ~8 mm, see the README limits)
already gave, for the knife-tip kerf floor against a 6 mm target:

| run | kerf floor [mm] | off the A–B line, RMS [mm] |
|---|---|---|
| arm bumped 2/0/1 mm after calibration, full feedback | 6.02 ± 0.10 | 0.02 |
| open loop (no vision, no sag compensation, no surface fit) | 5.51 ± 0.26 | 0.06 |
| arm bumped, no vision | 5.71 ± 0.15 | 2.19 (knife beside the kerf column: no foam removed) |
