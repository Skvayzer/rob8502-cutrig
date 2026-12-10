"""Assemble the demo video: title -> calibration (recorded frames) -> closed-loop SOFA cut -> results.

    python scripts/sim/record_calibration.py --out outputs/video_calib
    python scripts/sim/cut_sofa.py --record --out outputs/video_cut
    python scripts/sim/make_video.py --calib outputs/video_calib --cut outputs/video_cut --out outputs/demo.mp4

Needs pyvista + imageio-ffmpeg (the sofa-twin env has both).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cutrig.calibration import RigCalibration
from cutrig.geometry import apply_T, inv_T
from cutrig.sim.truth import default_truth

W, H, FPS = 1920, 1080, 25
FONT = cv2.FONT_HERSHEY_SIMPLEX
PHASE_COL = {"SETTLE": (160, 160, 160), "APPROACH": (255, 200, 0), "SEARCH": (0, 200, 255), "PLUNGE": (0, 140, 255),
             "CUT": (0, 0, 255), "RETRACT": (0, 220, 0), "DONE": (0, 220, 0), "ABORTED": (0, 0, 255)}


def card(lines, sub=None, seconds=3.0):
    img = np.full((H, W, 3), 18, np.uint8)
    y = H // 2 - 40 * len(lines)
    for i, t in enumerate(lines):
        scale, th = (1.6, 3) if i == 0 else (0.95, 2)
        (tw, _), _ = cv2.getTextSize(t, FONT, scale, th)
        cv2.putText(img, t, ((W - tw) // 2, y), FONT, scale, (255, 255, 255) if i == 0 else (200, 220, 255), th, cv2.LINE_AA)
        y += 80 if i == 0 else 52
    if sub:
        cv2.putText(img, sub, (40, H - 40), FONT, 0.7, (150, 150, 150), 1, cv2.LINE_AA)
    return [img] * int(seconds * FPS)


def label(img, text, org=(14, 34), scale=0.85, col=(255, 255, 255)):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, col, 2, cv2.LINE_AA)


# ------------------------------------------------------------------ cut segment
class CutScene:
    def __init__(self, run: Path, cal: RigCalibration):
        self.d = np.load(run / "record.npz", allow_pickle=False)
        self.res = json.loads((run / "result.json").read_text())
        self.run, self.cal = run, cal
        d = self.d
        self.a, self.b, self.top, self.depth = d["a"], d["b"], float(d["top"]), float(d["depth"])
        self.tets, self.rest, self.tet_step = d["tets"], d["rest"], d["tet_step"]
        self.kerf_x = float(d["kerf_x"])
        self._surf_key, self.surf, self.surf_ids = None, None, None
        self.knife_pts, self.knife_tris = d["scalpel_pts"], d["scalpel_tris"]
        self.truth = default_truth(7)
        p = pv.Plotter(off_screen=True, window_size=(1100, 640))
        p.set_background("#1b1f24")
        self.p = p
        p.camera_position = [(0.095, -0.085, 0.09), (0.02, 0.0, 0.014), (0, 0, 1)]
        p.camera.view_angle = 30

    def surface_at(self, i):
        """Outer surface of the elements still present at frame i (rebuilt when the cut grows)."""
        alive = (self.tet_step < 0) | (self.tet_step > self.d["logstep"][i])
        key = int((~alive).sum())
        if key != self._surf_key:
            grid = pv.UnstructuredGrid({pv.CellType.TETRA: self.tets[alive]}, self.rest.copy())
            surf = grid.extract_surface(algorithm="dataset_surface")
            ids = surf["vtkOriginalPointIds"]
            c = surf.cell_centers().points
            scrub = c[:, 2] > 0.0149
            nx = np.abs(surf.compute_normals(cell_normals=True, point_normals=False)["Normals"][:, 0])
            wall = (np.abs(c[:, 0] - self.kerf_x) < 0.0016) & (nx > 0.7)    # slot walls opened by the cut
            col = np.where(scrub[:, None], [230, 140, 58], [220, 192, 122])
            col = np.where(wall[:, None], (col * 0.55).astype(int), col)
            surf.cell_data["col"] = col.astype(np.uint8)
            self._surf_key, self.surf, self.surf_ids = key, surf, ids
        return self.surf, self.surf_ids

    def knife_mesh(self, pose):
        R = Rotation.from_quat(pose[3:]).as_matrix()
        pts = self.knife_pts @ R.T + pose[:3]
        faces = np.column_stack([np.full(len(self.knife_tris), 3), self.knife_tris]).ravel()
        return pv.PolyData(pts, faces)

    def render3d(self, i):
        d, p = self.d, self.p
        p.clear()
        pos = d["pos"][i].astype(float)
        surf, ids = self.surface_at(i)
        s = surf.copy()
        s.points = pos[ids]
        p.add_mesh(s, scalars="col", rgb=True, show_edges=False)
        p.add_mesh(pv.Box(bounds=(-0.07, 0.07, -0.06, 0.06, -0.003, 0.0)), color="#22262b")
        for xy, c in ((self.a, "#28c828"), (self.b, "#1e5adc")):
            p.add_mesh(pv.Sphere(radius=0.0017, center=(*xy, self.top + 0.0004)), color=c)
        p.add_mesh(pv.Line((*self.a, self.top + 0.0003), (*self.b, self.top + 0.0003)), color="white", line_width=2)
        trail = d["tip_true"][: i + 1]
        if len(trail) > 1:
            p.add_mesh(pv.lines_from_points(trail), color="#ffd000", line_width=3)
        p.add_mesh(self.knife_mesh(d["blade_pose"][i]), color="#d8d8de", specular=0.6)
        img = p.screenshot(return_img=True)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        label(img, "SOFA sponge twin (FEM): cut elements removed -> open kerf; tip trail (yellow)", scale=0.7)
        return img

    def camera(self, i):
        f = self.run / "frames" / f"camL_{i:05d}.jpg"
        img = cv2.imread(str(f)) if f.exists() else np.zeros((720, 1280, 3), np.uint8)
        cam = self.truth.cam
        T_C_W = inv_T(self.cal.T_W_C)
        pts = np.array([[*self.a, self.top], [*self.b, self.top]])
        uv = cam.project(apply_T(T_C_W, pts)).astype(int)
        cv2.line(img, tuple(uv[0]), tuple(uv[1]), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(uv[0]), 12, (40, 220, 40), 2)
        cv2.circle(img, tuple(uv[1]), 12, (220, 80, 20), 2)
        vis = self.d["vis"][i]
        if np.all(np.isfinite(vis)):
            u = cam.project(apply_T(T_C_W, vis))[0].astype(int)
            cv2.drawMarker(img, tuple(u), (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
        img = img[150:600, 300:1100]                                     # crop around the sponge
        img = cv2.resize(img, (820, 460))
        label(img, "left stereo camera: marks A/B, stereo tip estimate (+)", scale=0.65)
        return img

    def plots(self, i):
        d = self.d
        t = d["t"]
        fig, ax = plt.subplots(2, 1, figsize=(8.2, 4.4), dpi=100, sharex=True)
        fig.patch.set_facecolor("#1b1f24")
        for a in ax:
            a.set_facecolor("#1b1f24")
            a.tick_params(colors="w")
            for sp in a.spines.values():
                sp.set_color("#888")
            a.grid(alpha=0.2)
            a.set_xlim(t[0], t[-1])
        depth_true = (self.top - d["tip_true"][:, 2]) * 1e3
        ax[0].axhline(self.depth * 1e3, color="w", ls="--", lw=1)
        ax[0].plot(t[: i + 1], depth_true[: i + 1], color="#ffd000", label="true tip depth")
        ax[0].plot(t[: i + 1], d["depth_est"][: i + 1] * 1e3, color="#40c0ff", lw=1, label="controller estimate")
        ax[0].set_ylim(-14, 9)
        ax[0].set_ylabel("depth [mm]", color="w")
        ax[0].legend(loc="lower right", fontsize=8, facecolor="#1b1f24", labelcolor="w")
        ax[1].plot(t[: i + 1], d["fz"][: i + 1], color="#ff6060")
        ax[1].set_ylim(-0.2, 2.0)
        ax[1].set_ylabel("load cells Fz [N]", color="w")
        ax[1].set_xlabel("t [s]", color="w")
        fig.tight_layout()
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        plt.close(fig)
        return cv2.cvtColor(cv2.resize(img, (820, 440)), cv2.COLOR_RGB2BGR)

    def section(self, i):
        """Side view along the cut: undeformed top, target depth, knife tip trail and blade."""
        d = self.d
        img = np.full((360, 1100, 3), (36, 31, 27), np.uint8)
        s0, s1 = -8, 38                                                 # mm along A->B
        z0, z1 = 14, -12                                                # mm relative to top
        u = (self.b - self.a) / np.linalg.norm(self.b - self.a)
        X = lambda s: int(40 + (s - s0) / (s1 - s0) * 1020)
        Z = lambda z: int(30 + (z0 - z) / (z0 - z1) * 300)
        cv2.rectangle(img, (X(-21), Z(0)), (X(56), Z(-21)), (58, 140, 230), -1)
        cv2.rectangle(img, (X(-21), Z(-6)), (X(56), Z(-21)), (122, 192, 220), -1)
        cv2.line(img, (X(s0), Z(-self.depth * 1e3)), (X(s1), Z(-self.depth * 1e3)), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"target {self.depth * 1e3:.0f} mm", (X(s1) - 190, Z(-self.depth * 1e3) - 8), FONT, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cut = (d["cell_step"] >= 0) & (d["cell_step"] <= d["logstep"][i])
        sgn = np.sign(u[1]) or 1.0
        for (y0, y1), (cz0, cz1) in zip(d["cell_y"][cut], d["cell_z"][cut]):
            sa, sb = sorted(((y0 - self.a[1]) * sgn * 1e3, (y1 - self.a[1]) * sgn * 1e3))
            cv2.rectangle(img, (X(sa), Z((cz1 - self.top) * 1e3)), (X(sb), Z((cz0 - self.top) * 1e3)), (30, 30, 40), -1)
        tr = d["tip_true"][: i + 1]
        pts = np.array([[X(((q[:2] - self.a) @ u) * 1e3), Z((q[2] - self.top) * 1e3)] for q in tr], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (0, 210, 255), 2, cv2.LINE_AA)
        tip = pts[-1]
        cv2.line(img, tuple(tip), (tip[0], 0), (200, 200, 205), 5, cv2.LINE_AA)
        for s, c, n in ((0, (40, 220, 40), "A"), (np.linalg.norm(self.b - self.a) * 1e3, (220, 80, 20), "B")):
            cv2.drawMarker(img, (X(s), Z(0)), c, cv2.MARKER_TRIANGLE_DOWN, 18, 3)
            cv2.putText(img, n, (X(s) - 6, Z(0) - 14), FONT, 0.7, c, 2, cv2.LINE_AA)
        label(img, "section along A->B: kerf opened (dark), knife tip trail (yellow)", scale=0.65)
        return img

    def header(self, i):
        d = self.d
        img = np.full((80, W, 3), 12, np.uint8)
        ph = str(d["phase"][i])
        cv2.putText(img, "CLOSED-LOOP CUT  A -> B", (24, 52), FONT, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, ph, (640, 52), FONT, 1.2, PHASE_COL.get(ph, (255, 255, 255)), 3, cv2.LINE_AA)
        depth_true = (self.top - d["tip_true"][i, 2]) * 1e3
        txt = (f"t {d['t'][i]:5.2f}s   Fz {d['fz'][i]:+.2f} N   tip depth {depth_true:+5.2f} mm "
               f"(target {self.depth * 1e3:.0f})   along {d['s'][i] * 1e3:4.1f} mm")
        cv2.putText(img, txt, (930, 50), FONT, 0.8, (220, 220, 220), 2, cv2.LINE_AA)
        return img

    def frame(self, i):
        left = np.vstack([self.render3d(i), self.section(i)])           # 1100 x 1000
        right = np.vstack([self.camera(i), self.plots(i), np.full((100, 820, 3), 18, np.uint8)])
        body = np.hstack([left, right])[: H - 80]
        return np.vstack([self.header(i), body])


COMPARE = [("kerf_open", "open loop (no vision, no sag comp., no surface fit)"),
           ("kerf_shift_cl", "arm bumped 2 mm after calibration, full feedback"),
           ("kerf_shift_novis", "arm bumped 2 mm, no vision")]


def _summary(r: dict) -> str:
    kf, la = r.get("kerf_floor_tip_mm", {}), r.get("lateral_mm", {})
    return (f"kerf floor {kf.get('mean', float('nan')):.2f} +- {kf.get('std', float('nan')):.2f} mm, "
            f"off line {la.get('rms', float('nan')):.2f} mm  [{r['final_phase']}]")


def result_lines(res: dict, outputs: Path) -> list[str]:
    lines = ["Results (SOFA twin, target 6 mm)", "this run: " + _summary(res)]
    for name, label in COMPARE:
        f = outputs / name / "result.json"
        if f.exists():
            lines.append(f"{label}: " + _summary(json.loads(f.read_text())))
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default=str(ROOT / "outputs/video_calib"))
    ap.add_argument("--cut", default=str(ROOT / "outputs/video_cut"))
    ap.add_argument("--calibration", default=str(ROOT / "outputs/sim_calib/rig_calibration.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/demo.mp4"))
    ap.add_argument("--calib-speed", type=int, default=2, help="keep every n-th calibration frame")
    args = ap.parse_args()
    calib_dir, cut_dir = Path(args.calib), Path(args.cut)
    summ = json.loads((calib_dir / "summary.json").read_text())
    vs = summ["vs_truth"]
    res = json.loads((cut_dir / "result.json").read_text())
    w = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=8)

    def put(frames):
        for f in frames:
            w.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))

    put(card(["Sponge cut A -> B at controlled depth",
              "ROB8502 project #2 - simulation demo",
              "markerless stereo calibration  +  force / vision guided sawing cut (algorithmic, no learning)",
              "virtual rig (rendered stereo, arms with FK error)  +  SOFA FEM sponge twin"], seconds=4))
    put(card(["Part 1 - Calibration",
              "camera <- the sponge itself: stereo top plane + known 86 x 71 mm outline (no markers)",
              "arms <- tool-marker sweep seen by stereo: coarse, then over the sponge (hand-eye fit)",
              "load cells <- tare + known weights;  sponge <- dense stereo + probe contacts",
              "foam law + instrument compliance <- slow presses"], seconds=4))
    frames = sorted((calib_dir / "frames").glob("f_*.jpg"))
    for k, f in enumerate(frames):
        if k % args.calib_speed == 0 or k > len(frames) - 50:
            put([cv2.imread(str(f))])
    put(card(["Calibration vs ground truth",
              f"camera: {vs['camera_workspace_err_mm']['rms']:.2f} mm RMS at the sponge ({vs['camera_err']['deg']:.2f} deg)",
              f"cutter tip {vs['cutter_tip_err_mm']['rms']:.2f} mm RMS,  grasper tip {vs['grasper_tip_err_mm']['rms']:.2f} mm RMS",
              f"sponge top {vs['surface_err_mm']:+.2f} mm,  summed force {vs['fz_err_N']['rms'] * 1e3:.0f} mN RMS"],
             seconds=4))
    put(card(["Part 2 - Closed-loop cut in the SOFA twin",
              "approach -> force contact search -> plunge (online surface fit) -> SAW A->B -> retract",
              "sawing: knife strokes 1.5 mm up/down at 1.5 Hz, stroke bottom at the target depth",
              "foam is removed where the knife cuts through it (force > 0.8 N): the kerf stays open",
              "depth: surface re-anchored by contact, sag pre-compensated; line: stereo tip feedback",
              "SOFA sponge 1.2 mm off the calibrated height; target depth 6 mm"], seconds=5))
    sc = CutScene(cut_dir, RigCalibration.load(args.calibration))
    n = len(sc.d["t"])
    last = None
    for i in range(n):
        last = sc.frame(i)
        put([last])
        if i % 50 == 0:
            print(f"cut frame {i}/{n}", flush=True)
    put([last] * (2 * FPS))
    put(card(result_lines(res, cut_dir.parent), sub="cutrig - scripts/sim/make_video.py", seconds=7))
    w.close()
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
