# cutrig — calibration and cut control for the ROB8502 project #2 testbed

Task (ROB8502 Project #2): control of the two-arm testbed that cuts the sponge
on the load-cell fixture from a marked start point **A** to a marked end point **B** at a
controlled depth, using force feedback and image feedback. The image feedback here comes from
a **calibrated stereo camera**, not the monocular camera named in the brief.

This repository contains:

- the **calibration** of the real setup (camera, arms, sponge surface, load cells, foam);
- the **controller** that makes the cut;
- a **simulation** to test both before using the robots:
  - a fast virtual rig that renders stereo images and has arms with FK errors;
  - the SOFA sponge twin [sofa-force-twin](https://github.com/AbdullahSohail15/sofa-force-twin) for the cutting physics.

The calibration follows the Team07 rig calibration
([2026Autumn-Team07/code](https://github.com/asEmbodiedAISyst/2026Autumn-Team07/tree/main/code)):
views, a tool sweep and a surface sweep, solved together into one map, with warnings rather
than refusals. The camera is a known stereo pair, so every fit is 3D, instead of monocular PnP.
**No fiducials:** the camera is located from the sponge itself (its size is known). Each arm is
registered by touching the 4 sponge top corners with the instrument tip, leaning the instrument
two ways at each corner: the same fit gives the arm base pose and the tool length (where the
tip is relative to the frame the arm reports, e.g. the Nova 2 flange), see "Arm and tool".

## Frames

```
W   testbed / sponge frame: origin at the centre of the sponge bottom face, x along the 86 mm side, z up
    (the same frame as the SOFA twin). The sponge itself defines it: top plane + outline, with the
    top at the nominal thickness.
C   left stereo camera (OpenCV optical frame). R, T of the stereo file map C to the right camera.
B   base of each arm (cutter, grasper).
E   tool frame reported by the arm (Nova 2: flange or controller tool), moved to the instrument tip by the
    calibrated tool offset d (software TCP, ToolOffset.set_tool); z_E along the shaft toward the tip.

p_W = T_W_C p_C                       camera    <- sponge: stereo top plane + known-size box outline in both images
p_W = T_W_B T_B_E(q) d                arm+tool  <- tip on the 4 sponge corners, 3 leans each: d (tip in E) + T_W_B
z   = a + b x + c y                   sponge    <- dense stereo (SGBM) + force-detected probe contacts
F   = Σ g_i (raw_i - o_i)             cells     <- tare + known weights
F   = k (d + d0)^n,   δ = c F         foam/tool <- slow presses: F vs indentation, FK vs stereo tip
```

`T_A_B` maps coordinates in B into A (course notation ᴬT_B).

## Layout

| path | what |
|---|---|
| `cutrig/geometry.py` | SE(3), Kabsch with outlier rejection, hand-eye point fit, plane fit |
| `cutrig/stereo.py` | loads the given stereo calibration (JSON or OpenCV YAML, m or mm); triangulation, epipolar check |
| `cutrig/vision.py` | colour blobs (tool markers, A/B marks), stereo matching, dense SGBM surface |
| `cutrig/sponge_pose.py` | camera pose from the sponge (no markers): RANSAC top plane + box-silhouette fit |
| `cutrig/calibration.py` | solvers plus `RigCalibration`, the stored map (`config/rig_calibration.json`), with grades |
| `cutrig/procedure.py` | the calibration procedure on any `RigIO`: camera → force → arms → surface + foam |
| `cutrig/safety.py` | `SafeRig`: checks every arm command before it is sent (limits in config `safety`), shadow mode |
| `cutrig/bringup.py` | staged first tests on real arms: no-motion check, jog test, hover test |
| `cutrig/marks.py` | finds A and B in stereo and snaps them onto the calibrated surface |
| `cutrig/controller.py` | the cut state machine with force and vision feedback (algorithmic, no learning) |
| `cutrig/run_cut.py` | runs one cut on any `RigIO` (real or simulated) |
| `cutrig/io/base.py`, `io/ros2_io.py` | hardware interface; ROS2 implementation (CRTK arm topics, images, load cells) |
| `cutrig/sim/` | ground truth, virtual rig (renderer, arms with FK error and compliance, load cells), `VirtualRigIO` |
| `scripts/sim/` | `calibrate_sim.py`, `cut_sofa.py` (closed loop in SOFA) + `sofa_kerf.py` (material-removal cutting), `plot_cut.py`, `ros_fake_rig.py`, `ros_e2e.sh`, video scripts |
| `scripts/real/` | `calibrate.py`, `cut.py` for the real testbed over ROS2 |
| `config/` | `rig_real.json` (fill in), `real/stereo.yaml` (template), simulated configs |

## Controller

`CutController.step(measurement) -> tip target in W` runs every 10 ms:

1. **APPROACH**: move to 6 mm above A.
2. **SEARCH**: descend at 2–4 mm/s until the summed load cells exceed `f_contact` (0.06 N).
3. **PLUNGE**: descend to `depth` below the surface.
   - The first 0.6 N of plunge data is fitted to `F = k (z0 − z)^n`, and the surface is re-anchored at `z0`. This online least-squares surface estimate is accurate to about 0.2 mm in SOFA (`surface_fit=False` turns it off).
4. **CUT**: saw from A to B. The knife strokes up and down (`saw_stroke` 1.5 mm at `saw_hz` 1.5 Hz) while it advances, and the bottom of every stroke is at `z = surface(x, y) − depth`. So the kerf floor is at the set depth. `saw_stroke=0` gives a straight slice.
   - Advance speed is scaled down between `f_slow` and `f_stop`.
5. **RETRACT**: lift out at B. Above `f_abort`, on a workspace violation or when no contact is found, the controller retracts and ends in ABORTED.

Compensation, applied to the command `cmd = ref − bias − c·Fz·ẑ`:

- **compliance**: `c` is the instrument deflection per newton from calibration, so the tip does not ride up when the foam pushes back.
- **vision bias observer**: `bias ← bias + α (tip_stereo − tip_model − bias)`. It removes registration drift that remains after calibration, such as an arm bumped after it was calibrated, in both xy (cross-track to the line AB) and z.

The dissection is purely algorithmic: fixed feedback laws plus least-squares model fits (calibration and the online surface estimate). Nothing is learned or carried over between cuts.

## Setup

```bash
# SOFA twin and this package (SOFA 25.12 via conda)
git clone https://github.com/AbdullahSohail15/sofa-force-twin ../sofa-force-twin
conda env create -f ../sofa-force-twin/environment.yml          # env "sofa-twin", python 3.12
conda run -n sofa-twin pip install opencv-contrib-python-headless pytest
export SOFA_ROOT=$CONDA_PREFIX                                   # inside the activated env
```

The virtual rig, the calibration and the tests need only numpy, scipy and opencv. SOFA is used only by `cut_sofa.py`. The real rig also needs a sourced ROS2 environment (tested in `osrf/ros:humble-desktop-full`).

## Simulation

```bash
python -m pytest -q                                   # 39 tests, about 25 s (unit, controller, virtual rig end to end)
python scripts/sim/calibrate_sim.py                   # full procedure on the virtual rig, scored against ground truth (~50 s)
python scripts/sim/cut_sofa.py --out outputs/kerf_cl  # closed-loop sawing cut in SOFA (~30 min, ~1.1 s per 10 ms step)
python scripts/sim/cut_sofa.py --no-vision --no-compliance --no-surface-fit --out outputs/kerf_open
python scripts/sim/cut_sofa.py --base-shift 0.002 0 0.001 --out outputs/kerf_shift_cl   # arm bumped after calibration
scripts/sim/ros_e2e.sh                                # REAL ROS2 path (scripts/real/cut.py) against the fake rig, in docker
```

The errors put into the simulated rig are listed in `cutrig/sim/truth.py`:

- arm FK base error of 2–3 mm and 0.5°, 1 % scale error and 0.8 mm position-dependent sag;
- unknown tool-marker offset;
- 0.8 mm/N instrument compliance;
- 6 % load-cell gains plus offsets;
- a sponge 1.2 mm thicker than nominal.

### Results

See `docs/results.md`, which is updated by the runs.

## Arm and tool

The tool length is not known exactly, so it is calibrated together with the arm (multi-point
pivot calibration). At each sponge corner the operator holds the tip on the corner three times:
as it comes, then leaning the top of the instrument ~20° toward the camera, then ~20° to the
left. The tip stays still while the frame E the arm reports moves, so for every touch

    p_corner = T_W_B (R_B_E d + p_B_E)

with the tip offset d (in E) and the base pose T_W_B unknown: linear in d for touches of one
corner, solved jointly with Kabsch + least squares, no initial guess needed. Leaning about two
different axes is what makes d observable (a single axis leaves one component free; rolling about
the shaft gives only the sideways part). The fit reports d's 1-sigma from its covariance:

| simulation (touch noise 0.4 mm, arm FK errors) | tool error | 1-sigma | arm fit RMS |
|---|---|---|---|
| tip 6 mm off the reported tool point | 0.9 / 2.0 mm | 1.0 mm | 0.6 / 0.9 mm |
| arm reports its flange, tip 0.43 m away | 0.3 / 0.5 mm | 1.0 mm | 0.5 mm |

The offset is applied to the arm as a software tool point, so the rest of the code always works
with the tip. A rigid point (screw head) touched in 4-6 leans gives d best; label those touches
with a NaN point (`solve_arm_touch`). Without leans the registration is valid only at the touch
orientation, and the safety layer then refuses turning the instrument (see below).

## Real testbed: procedure

**Arms: Dobot Nova 2.** The Nova 2 driver (Dobot TCP/IP) is not written yet: `scripts/real/` still
uses the ROS2 adapter with CRTK-style arm topics, tested only against a fake rig.

1. **Fill the config.**
   - `config/real/stereo.yaml`: the given stereo calibration (K1, D1, K2, D2, R, T, size). Set `stereo_units` in `rig_real.json`.
   - `rig_real.json` → `sponge`: `size_m` (x = long side) and `camera_dir_W`, the rough direction from the sponge centre to the camera in W. It picks which of the two symmetric box poses is W, so it fixes which long edge is −y.
   - The sponge must be the only sponge-coloured region in view, and fully visible in both images.
   - `rig_real.json` → `ros`: arm topics (CRTK `measured_cp`/`servo_cp`, PoseStamped, metres), stereo image topics, and the load-cell topic (Float32MultiArray with 8 channels).
   - Tool markers: a yellow sticker on the knife shaft and a magenta one on the grasper, about 15 mm behind the tip. Marks: a green dot at A and a blue dot at B. The HSV ranges can be overridden in `rig_real.json` → `hsv`.
2. **Calibrate:** `python scripts/real/calibrate.py`. The script prompts for the weights (100 g and 200 g on the sponge) and, per arm, for 12 corner touches (4 corners × 3 leans, hand-guided; touch lightly: a touch above 0.5 N is repeated). The program moves an arm only after its registration passed.
   - Accept when the sponge outline fit is < 1 px, arm touches < 1 mm RMS, tool length 1-sigma < 2 mm and surface < 1 mm RMS (shown in the printed report).
   - Redo a single step with `--step camera|arm|force|surface`.
3. **Dry run:** `python scripts/real/cut.py --dry-run`. The whole cut runs 20 mm above the sponge. Check the overlay image and the motion.
4. **Cut:** `python scripts/real/cut.py --depth 0.005`. The log goes to `outputs/cuts/<time>/`.

Safety (`cutrig/safety.py`, tested in simulation; the real scripts are wired to it with the Nova 2 driver):
- Every command is checked before it is sent: step ≤ 2 mm, speed ≤ 20 mm/s, turn ≤ 30°/s, the arm must follow its commands (else latched fault).
- Before registration: only a 10 cm box around the start pose. After: the work box over the sponge, a floor 12 mm below the top (9 mm above the plate), 2 cm between the two tips.
- Turning the instrument is refused where the tool-length uncertainty would move the tip by more than 4 mm (3-sigma). Straight-up moves always pass.
- Above 4 N on the load cells only upward moves pass. Shadow mode sends nothing and runs on a virtual arm.
- Any exception lifts the tool straight up. Keep the e-stop within reach.

### Demo video

```bash
python scripts/sim/record_calibration.py --out outputs/video_calib          # ~2 min
python scripts/sim/cut_sofa.py --record --out outputs/video_cut             # ~30 min (SOFA env)
python scripts/sim/make_video.py --out outputs/demo.mp4                     # ~1 min (SOFA env: pyvista)
```

## Known limits

- **SOFA twin:**
  - Cutting removes FEM elements from a 3 mm kerf column at x = const (`scripts/sim/sofa_kerf.py`). So A and B must share x in SOFA, and a knife more than 1.5 mm off that line cannot cut. The controller itself handles any A→B.
  - The kerf is 3 mm wide, wider than a scalpel's, and removed in mesh cells: 4.7 mm along the cut, 1.5 mm deep. Depth is therefore scored from the true tip trajectory: the kerf floor is the deepest tip per 3 mm of cut.
  - Cutting resistance is not modelled: SOFA does not detect contact on kerf walls exposed by removal, so a force-gated cut stalls after ~8 mm. Piercing the top layer needs 0.8 N (the foam indents first); below and ahead the knife is "sharp": cells go when the tip enters them.
- **Instrument orientation:** in SOFA the knife stays upright with its edge along AB. On the real arms the knife roll must be set to align the edge with AB; `ctrl.yaw()` gives the heading. Only the position is servoed, and the orientation is held at the pose found above A.
- **ROS2 adapter:** tested only against the fake rig (`ros_e2e.sh`). Check topic names, message types, units and the arm driver's servo mode on the real system first.
- **Load cells** measure vertical force only. Lateral cutting force is not observed, so speed scheduling uses Fz.
