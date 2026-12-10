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

Cut A=(22, −15) to B=(22, +15) mm, target depth 6 mm, sawing stroke 1.5 mm at 1.5 Hz. The SOFA
sponge top is 1.2 mm off the calibrated surface. Cutting removes FEM cells from a 3 mm kerf column
(`scripts/sim/sofa_kerf.py`): 0.8 N to pierce the top layer, a sharp knife below and ahead.

Depth is scored on the true knife tip: the **kerf floor** is the deepest tip per 3 mm of cut (the
bottom of the saw strokes), from 3 mm after A to 3 mm before B.

| run | kerf floor [mm] | off the A–B line, RMS [mm] | start / end error [mm] | kerf opened |
|---|---|---|---|---|
| `video_cut`: full feedback (vision + sag compensation + online surface fit) | 6.03 ± 0.09 | 0.02 | 0.09 / 0.22 | 33 mm long, 6 mm deep |
| `kerf_shift_cl`: arm bumped 2/0/1 mm after calibration, full feedback | 6.01 ± 0.09 | 0.02 | 0.10 / 0.21 | 33 mm, 6 mm |
| `kerf_open`: no vision, no sag compensation, no surface fit | 5.49 ± 0.13 | 0.07 | 0.16 / 0.26 | 33 mm, 6 mm (1.5 mm layers) |
| `kerf_shift_novis`: arm bumped, no vision | 5.71 ± 0.15 | **2.19** | 2.16 / 5.44 | none: knife 2 mm beside the kerf column |

What each feedback buys:
- **Contact search + online F–z surface fit + sag compensation**: the kerf floor lands on the target
  (6.0 mm) despite the 1.2 mm surface error; without them it is 0.5 mm short.
- **Stereo bias observer**: a 2 mm registration error after calibration stays a 0.02 mm line error
  with vision and becomes a 2.2 mm one without.

The opened-kerf depth from removed cells is quantized to the 1.5 mm layers, so the open-loop run
also shows 6 mm there; the tip floor is the measure. Plot: `outputs/kerf_compare.png`.
