"""Record the calibration procedure on the virtual rig as video frames (1920x1080 JPEGs).

Top: the stereo pair (left | right): the detected sponge outline (cyan) and, once the camera is
solved, the fitted sponge box reprojected (green); tracked tool markers (circles).
Bottom left: steps and results as they come in. Bottom right: top view of W with the data
collected so far (tool-marker sightings, stereo surface points, probe contacts). No fiducials.

    python scripts/sim/record_calibration.py --out outputs/video_calib
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "sim"))

from calibrate_sim import score, write_sim_config

import cutrig.procedure as proc
from cutrig.config import DEFAULT_HSV, load_rig_config
from cutrig.geometry import apply_T, inv_T
from cutrig.sim.sim_io import VirtualRigIO
from cutrig.sim.truth import SPONGE_SIZE, default_truth
from cutrig.sponge_pose import SpongeModel, corners_W
from cutrig.vision import HSVRange, blobs

W, H = 1920, 1080
FONT = cv2.FONT_HERSHEY_SIMPLEX
STEPS = [("camera", "1  Camera pose from the sponge itself: stereo top plane + known-size outline"),
         ("cutter", "2a Cutter arm: tool sweep seen by stereo (coarse, then over the sponge)"),
         ("grasper", "2b Grasper arm: tool sweep seen by stereo (coarse, then over the sponge)"),
         ("force", "3  Load cells: tare + 4 known weights"),
         ("surface", "4  Sponge surface (dense stereo) + probe presses: surface, foam law, compliance")]


class Recorder:
    def __init__(self, rig: VirtualRigIO, truth, out: Path, every: float = 0.12):
        self.rig, self.truth, self.out, self.every = rig, truth, out, every
        self.next_t, self.n = 0.0, 0
        self.step, self.results = None, {}
        self.marker_pts = {"cutter": [], "grasper": []}
        self.contacts, self.surface = [], np.zeros((0, 3))
        self.hulls = None                      # detected sponge outlines (left, right) [px]
        self.T_W_C = None                      # once the camera step is solved
        self.model = SpongeModel()
        self.hsv = {a: HSVRange.from_json(DEFAULT_HSV[f"marker_{a}"]) for a in ("cutter", "grasper")}
        self.banner = ""

    # -------------------------------------------------- drawing
    def stereo_panel(self, L, R):
        out = []
        box = None
        if self.T_W_C is not None:
            T_C_W = inv_T(self.T_W_C)
            box = [apply_T(T_C_W, corners_W(self.model, top)) for top in (True, False)]
        for side, img in enumerate((L, R)):
            img = img.copy()
            if self.hulls is not None:
                cv2.polylines(img, [np.round(self.hulls[side]).astype(np.int32)], True, (255, 255, 0), 2, cv2.LINE_AA)
            if box is not None:
                top, bot = (np.round(self.truth.cam.project(b, right=bool(side))).astype(np.int32) for b in box)
                cv2.polylines(img, [top], True, (0, 255, 0), 2, cv2.LINE_AA)
                for a, b in zip(top, bot):
                    cv2.line(img, tuple(a), tuple(b), (0, 200, 0), 1, cv2.LINE_AA)
                cv2.polylines(img, [bot], True, (0, 200, 0), 1, cv2.LINE_AA)
                for k, c in enumerate(top):
                    cv2.circle(img, tuple(c), 6, (0, 255, 0), 2, cv2.LINE_AA)
            for arm, col in (("cutter", (0, 255, 255)), ("grasper", (255, 0, 255))):
                for c, _ in blobs(img, self.hsv[arm])[:1]:
                    cv2.circle(img, tuple(np.round(c).astype(int)), 16, col, 2, cv2.LINE_AA)
            out.append(cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA))
        top = np.hstack(out)
        for x, lab in ((10, "LEFT camera"), (W // 2 + 10, "RIGHT camera")):
            cv2.putText(top, lab, (x, 30), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if self.hulls is not None:
            cv2.putText(top, "cyan: sponge outline seen   green: fitted 86x71 mm sponge box", (10, H // 2 - 14),
                        FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return top

    def map_panel(self):
        img = np.full((H // 2, W // 2, 3), 32, np.uint8)
        s, cx, cy = 2.4, W // 4 + 40, H // 4 + 10              # px per mm, origin
        P = lambda p: (int(cx + s * p[0] * 1e3), int(cy - s * p[1] * 1e3))
        lx, ly = SPONGE_SIZE[0] / 2, SPONGE_SIZE[1] / 2
        cv2.rectangle(img, P((-lx, ly)), P((lx, -ly)), (60, 130, 220), -1)
        cv2.polylines(img, [np.array([P(p) for p in corners_W(self.model)])], True, (0, 255, 0), 2)
        for xy, col in ((self.truth.mark_a, (40, 200, 40)), (self.truth.mark_b, (220, 60, 20))):
            cv2.circle(img, P(xy), 5, col, -1)
        if len(self.surface):
            z = (self.surface[:, 2] - self.truth.top) * 1e3
            for p, dz in zip(self.surface[::3], z[::3]):
                v = int(np.clip(128 + 60 * dz, 0, 255))
                cv2.circle(img, P(p), 1, (v, v, 255 - v), -1)
        for arm, col in (("cutter", (0, 255, 255)), ("grasper", (255, 0, 255))):
            for p in self.marker_pts[arm]:
                cv2.circle(img, P(p), 4, col, 1, cv2.LINE_AA)
        for p in self.contacts:
            cv2.drawMarker(img, P(p), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        cv2.putText(img, "top view of W (testbed frame)", (12, 28), FONT, 0.7, (255, 255, 255), 2)
        leg = [("tool marker seen (cutter)", (0, 255, 255)), ("tool marker seen (grasper)", (255, 0, 255)),
               ("probe contact", (255, 255, 255)), ("stereo surface pts", (200, 200, 255))]
        for k, (t, c) in enumerate(leg):
            cv2.putText(img, t, (12, H // 2 - 130 + 24 * k), FONT, 0.5, c, 1, cv2.LINE_AA)
        return img

    def text_panel(self):
        img = np.full((H // 2, W // 2, 3), 20, np.uint8)
        cv2.putText(img, "CALIBRATION (virtual rig, stereo)", (20, 40), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        y = 85
        for key, label in STEPS:
            active = key == self.step
            done = key in self.results
            col = (0, 255, 255) if active else ((120, 220, 120) if done else (140, 140, 140))
            cv2.putText(img, ("> " if active else "  ") + label, (20, y), FONT, 0.55, col, 1 + active, cv2.LINE_AA)
            y += 26
            if done:
                cv2.putText(img, "     " + self.results[key], (20, y), FONT, 0.55, (120, 220, 120), 1, cv2.LINE_AA)
                y += 26
        fz = sum(f for f, _ in self.rig.loads())
        cv2.putText(img, f"t = {self.rig.t:6.1f} s   load on sponge = {fz:5.2f} N", (20, H // 2 - 50), FONT, 0.6,
                    (200, 200, 200), 1, cv2.LINE_AA)
        if self.banner:
            cv2.putText(img, self.banner, (20, H // 2 - 20), FONT, 0.6, (0, 200, 255), 2, cv2.LINE_AA)
        return img

    def frame(self, force: bool = False):
        if not force and self.rig.t < self.next_t:
            return
        self.next_t = self.rig.t + self.every
        L, R, _ = self.rig.stereo.grab()
        img = np.vstack([self.stereo_panel(L, R), np.hstack([self.text_panel(), self.map_panel()])])
        cv2.imwrite(str(self.out / f"f_{self.n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        self.n += 1


def install_hooks(rec: Recorder, rig: VirtualRigIO, cal_out: dict):
    step0, op0 = rig.step, rig.operator

    def step(dt):
        step0(dt)
        rec.frame()
    rig.step = step

    def operator(task):
        op0(task)
        rec.banner = task.get("text", "")[:80]
        for _ in range(4):
            rec.frame(force=True)
        rec.banner = ""
    rig.operator = operator

    mw0 = proc.marker_W

    def marker_W(rig_, cfg, arm, T_W_C, frames=None):
        p = mw0(rig_, cfg, arm, T_W_C, frames)
        if p is not None and rec.step in ("cutter", "grasper"):
            rec.marker_pts[arm].append(p)
        return p
    proc.marker_W = marker_W

    sp0 = proc.surface_points

    def surface_points(cam, L, R, hsv, **kw):
        p = sp0(cam, L, R, hsv, **kw)
        T = cal_out.get("T_W_C")
        if T is not None:
            rec.surface = apply_T(T, p)
            rec.surface = rec.surface[(np.abs(rec.surface[:, 0]) < 0.037) & (np.abs(rec.surface[:, 1]) < 0.03)]
        return p
    proc.surface_points = surface_points

    pr0 = proc.press

    def press(*a, **k):
        lg = pr0(*a, **k)
        if lg.contact_W is not None:
            rec.contacts.append(lg.contact_W)
        return lg
    proc.press = press

    sc0, sa0, sf0, ss0 = proc.step_camera, proc.step_arm, proc.step_force, proc.step_surface_and_foam

    est0 = proc.estimate_sponge_pose

    def estimate(cam, L, R, hsv, model):
        T, st = est0(cam, L, R, hsv, model)
        rec.hulls = [np.array(h) for h in st["hulls_px"]]
        rec.frame(force=True)
        return T, st
    proc.estimate_sponge_pose = estimate

    def step_camera(rig_, cfg):
        rec.step = "camera"
        rec.model = cfg.sponge
        T, st = sc0(rig_, cfg)
        cal_out["T_W_C"] = rec.T_W_C = T
        rec.results["camera"] = (f"outline fit {st['outline_rms_px']:.2f} px, top plane {st['plane_rms_mm']:.2f} mm RMS, "
                                 f"{st['frames']} frames  [{st['status']}]")
        for _ in range(25):
            rec.frame(force=True)
        return T, st

    def step_arm(rig_, cfg, name, T_W_C, rng=None):
        rec.step = name
        cal, obs = sa0(rig_, cfg, name, T_W_C, rng)
        s = cal.stats
        rec.results[name] = (f"{s['n_marker']} marker sightings: {s['rms_mm']:.2f} mm RMS, "
                             f"marker offset {np.round(cal.marker_offset_E * 1e3, 1)} mm  [{s['status']}]")
        return cal, obs

    def step_force(rig_, cfg, n=50):
        rec.step = "force"
        f = sf0(rig_, cfg, n)
        rec.results["force"] = f"8 channel gains/offsets, known-load residual {f.stats['load_rms_N'] * 1e3:.1f} mN"
        return f

    def step_surface(rig_, cfg, cal, force, T_W_C):
        rec.step = "surface"
        plane, st, f = ss0(rig_, cfg, cal, force, T_W_C)
        rec.results["surface"] = (f"top z={plane.z(0, 0) * 1e3:.2f} mm, {st['rms_mm']:.2f} mm RMS; foam F={f.stiffness_k:.0f}"
                                  f"(d+d0)^{f.stiffness_n:.2f}; compliance {f.compliance['cutter'] * 1e3:.2f} mm/N")
        return plane, st, f

    proc.step_camera, proc.step_arm, proc.step_force, proc.step_surface_and_foam = (
        step_camera, step_arm, step_force, step_surface)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "outputs/video_calib"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    truth = default_truth(args.seed)
    _, cfg = load_rig_config(write_sim_config(truth, ROOT / "config"))
    rig = VirtualRigIO(truth, seed=args.seed)
    rec = Recorder(rig, truth, out / "frames")
    cal_out: dict = {}
    install_hooks(rec, rig, cal_out)
    rec.frame(force=True)
    cal = proc.calibrate(rig, cfg)
    rec.step = None
    vs = score(truth, VirtualRigIO(truth, seed=args.seed + 1), cal, np.random.default_rng(1))
    rec.banner = (f"vs ground truth: camera {vs['camera_workspace_err_mm']['rms']:.2f} mm at the sponge, "
                  f"cutter tip {vs['cutter_tip_err_mm']['rms']:.2f} mm, surface {vs['surface_err_mm']:+.2f} mm")
    for _ in range(50):
        rec.frame(force=True)
    (out / "summary.json").write_text(json.dumps({"results": rec.results, "vs_truth": vs, "frames": rec.n}, indent=1))
    print(f"{rec.n} frames -> {out / 'frames'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
