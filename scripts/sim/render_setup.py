"""Picture of the setup: two Dobot Nova 2 arms with instrument drive units, the sponge on the
load-cell fixture and the stereo camera (for orientation; not used by any procedure).

Geometry: sponge + fixture as in the SOFA twin (scenes/rig.py); camera pose and each instrument
shaft direction from cutrig/sim/truth.py (the shaft points from the tip toward the arm's
"rcm_W" point, ~43 deg from vertical, as in the testbed photo); Nova 2 links from Dobot's ROS 2
package (MIT licence, github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4, cra_description). Each arm holds
a drive box with a straight shaft; its six joints are solved numerically (elbow up) so the
flange holds the box with the tip on the given point. Box, shaft and base placement are
estimates from the photo: measure the real ones.

    git clone --depth 1 https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4.git ../third_party/DOBOT_6Axis_ROS2_V4
    env -u DISPLAY python scripts/sim/render_setup.py [--out outputs/setup.png]   # pyvista + trimesh
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pyvista as pv  # noqa: E402
import trimesh  # noqa: E402

from cutrig.geometry import make_T  # noqa: E402
from cutrig.sim.truth import CELL_XY, MARK_A, MARK_B, SPONGE_SIZE, default_truth  # noqa: E402
from urdf_fk import URDF  # noqa: E402

TWIN = ROOT.parent / "sofa-force-twin"
COL = dict(scrub="#e68c3a", foam="#dcc07a", fixture="#1e2226", aluminium="#a9acae", table="#cfd8e3",
           drape="#7fc3f4", white="#eef0f3", blue="#8ea3d8", flange="#b9bec6", box="#141618", shaft="#202225",
           camera="#2b2f36")
LINK_COLOR = {"base_link": "white", "Link1": "white", "Link2": "blue", "Link3": "white", "Link4": "white",
              "Link5": "white", "Link6": "flange"}
TABLE_Z = -0.06                # top of the table under the fixture (W z)
SHAFT_LEN = 0.36               # tip -> drive box [m] (estimate)
BOX = (0.17, 0.075, 0.055)     # drive box: along the shaft, across, thickness [m] (estimate)
BRACKET = 0.012                # box side face -> flange [m] (estimate)
BASES = {"cutter": np.array([0.56, 0.12, TABLE_Z]), "grasper": np.array([-0.56, 0.12, TABLE_Z])}
_MESH: dict[str, pv.PolyData] = {}


def load_mesh(path: str, scale) -> pv.PolyData:
    if path not in _MESH:
        m = trimesh.load(path, force="mesh")
        _MESH[path] = pv.PolyData(np.asarray(m.vertices) * np.asarray(scale), np.c_[np.full(len(m.faces), 3), m.faces].ravel())
    return _MESH[path]


def nova2(dobot: Path) -> URDF:
    desc = dobot / "cra_description"
    return URDF(desc / "urdf" / "nova2_robot.xacro", substitutions={"$(find cra_description)": str(desc)})


def instrument_frames(tip: np.ndarray, shaft_dir: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T_W_box, T_W_flange): box centred on the shaft line, flange on the box side facing the arm."""
    u = shaft_dir / np.linalg.norm(shaft_dir)
    c = tip + (SHAFT_LEN + BOX[0] / 2) * u
    n = base - c
    n[2] = 0.0
    n = n - (n @ u) * u
    n /= np.linalg.norm(n)
    T_box = make_T(np.c_[np.cross(n, u), n, u], c)          # box: z along the shaft, y toward the arm
    z6 = -n                                                 # flange normal points into the box
    T_fl = make_T(np.c_[u, np.cross(z6, u), z6], c + (BOX[2] / 2 + BRACKET) * n)
    return T_box, T_fl


def solve_ik(u: URDF, T_W_base: np.ndarray, T_W_target: np.ndarray, rng: np.random.Generator) -> dict:
    """Six joints with Link6 on the target pose; elbow-up solutions preferred."""
    T_t = np.linalg.inv(T_W_base) @ T_W_target
    names = [f"joint{k}" for k in range(1, 7)]
    lim = np.array([u.joints[n].limit for n in names])

    def res(q):
        F = u.fk(dict(zip(names, q)))["Link6"]
        dr = Rotation.from_matrix(T_t[:3, :3] @ F[:3, :3].T).as_rotvec()
        return np.r_[F[:3, 3] - T_t[:3, 3], 0.05 * dr]
    best = None
    for _ in range(40):
        q0 = rng.uniform(np.maximum(lim[:, 0], -np.pi), np.minimum(lim[:, 1], np.pi))
        sol = least_squares(res, q0, bounds=(lim[:, 0], lim[:, 1]))
        if np.linalg.norm(sol.fun) > 1e-5:
            continue
        F = u.fk(dict(zip(names, sol.x)))
        zs = [(T_W_base @ F[k])[2, 3] for k in ("Link2", "Link3", "Link4", "Link5")]
        if min(zs) < TABLE_Z + 0.05:
            continue
        score = (T_W_base @ F["Link3"])[2, 3]               # elbow height: the photo has the elbow up
        if best is None or score > best[0]:
            best = (score, sol.x)
    if best is None:
        raise RuntimeError("no IK solution: move the base or the target")
    return dict(zip(names, best[1]))


def add_rig(pl: pv.Plotter) -> None:
    lx, ly, h = SPONGE_SIZE[0] / 2, SPONGE_SIZE[1] / 2, SPONGE_SIZE[2]
    pl.add_mesh(pv.Box(bounds=(-0.8, 0.8, -0.45, 0.6, TABLE_Z - 0.02, TABLE_Z)), color=COL["drape"])
    pl.add_mesh(pv.Box(bounds=(-0.16, 0.16, -0.14, 0.14, TABLE_Z, TABLE_Z + 0.015)), color=COL["fixture"])
    for cx, cy in CELL_XY:
        side_x = abs(abs(cx) - (lx - 0.006)) < 1e-6
        d = np.array([np.sign(cx), 0.0]) if side_x else np.array([0.0, np.sign(cy)])
        tip, far = np.array([cx, cy]) - 0.006 * d, np.array([cx, cy]) + 0.068 * d
        w = 0.00635 * (1 - np.abs(d))
        lo, hi = np.minimum(tip, far) - w, np.maximum(tip, far) + w
        pl.add_mesh(pv.Box(bounds=(lo[0], hi[0], lo[1], hi[1], -0.0127, 0.0)), color=COL["aluminium"], specular=0.5)
        m = far + 0.008 * d
        pl.add_mesh(pv.Box(bounds=(m[0] - 0.012, m[0] + 0.012, m[1] - 0.012, m[1] + 0.012, TABLE_Z + 0.015, 0.0)),
                    color=COL["fixture"])
    pl.add_mesh(pv.Box(bounds=(-lx, lx, -ly, ly, 0.0, 0.015)), color=COL["foam"])
    pl.add_mesh(pv.Box(bounds=(-lx, lx, -ly, ly, 0.015, h)), color=COL["scrub"])
    for p, c in ((MARK_A, "#28c828"), (MARK_B, "#1e46dc")):
        pl.add_mesh(pv.Cylinder(center=(p[0], p[1], h + 0.0003), direction=(0, 0, 1), radius=0.0025, height=0.0006), color=c)
    pl.add_mesh(pv.Line((MARK_A[0], MARK_A[1], h + 0.0007), (MARK_B[0], MARK_B[1], h + 0.0007)), color="white", line_width=3)


def add_camera(pl: pv.Plotter, truth) -> np.ndarray:
    R, c = truth.T_W_C[:3, :3], truth.T_W_C[:3, 3]
    right = c + R @ np.array([0.06, 0.0, 0.0])
    mid = 0.5 * (c + right)
    pl.add_mesh(pv.Box(bounds=(-0.055, 0.055, -0.016, 0.016, -0.028, 0.0)).transform(make_T(R, mid), inplace=False),
                color=COL["camera"])
    for p in (c, right):
        pl.add_mesh(pv.Cylinder(center=p + R[:, 2] * 0.005, direction=R[:, 2], radius=0.01, height=0.01), color="#0d0f12")
    pl.add_mesh(pv.Cylinder(center=mid + np.array([0.0, 0.0, 0.17]), direction=(0, 0, 1), radius=0.008,
                            height=0.3), color="#555a60")          # overhead mount (real mount not modelled)
    w, hgt = truth.cam.size
    K = truth.cam.K1
    cw = [c + R @ (np.array([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], 1.0]) * 0.3)
          for uu, vv in ((0, 0), (w, 0), (w, hgt), (0, hgt))]
    for q in cw:
        pl.add_mesh(pv.Line(c, q), color="#3c8fd0", line_width=1.5, opacity=0.6)
    for a, b in zip(cw, cw[1:] + cw[:1]):
        pl.add_mesh(pv.Line(a, b), color="#3c8fd0", line_width=1.5, opacity=0.6)
    return mid


def add_tool_tip(pl: pv.Plotter, tip: np.ndarray, u: np.ndarray, knife: bool) -> None:
    """Scalpel (cutter) or needle-driver jaws (grasper) on the shaft end; edge/jaws along A->B."""
    z = u / np.linalg.norm(u)                               # tool body frame: tool along -z (twin convention)
    x = np.array([0.0, 1.0, 0.0]) - z[1] * z                # cutting edge / jaw plane along +y_W (A->B)
    x /= np.linalg.norm(x)
    if knife:
        d = np.load(TWIN / "assets" / "scalpel.npz")
        T = make_T(np.c_[x, np.cross(z, x), z], tip + z * float(-d["scalpel_tip"][2]))   # pivot 31 mm up the shaft
        for part, color in (("scalpel_vis", "#d8dde2"), ("scalpel_cap_vis", "#26292d")):
            pts, tris = d[f"{part}_pts"], d[f"{part}_tris"]
            pl.add_mesh(pv.PolyData(np.asarray(pts, float), np.c_[np.full(len(tris), 3), tris].ravel())
                        .transform(T, inplace=False), color=color, specular=0.6)
    else:
        d = np.load(TWIN / "assets" / "dvrk_tools.npz")
        T = make_T(np.c_[x, np.cross(z, x), z], tip + z * 0.0097)
        for side, sgn in (("left", -1), ("right", 1)):
            a = -sgn * np.radians(20)                       # twin convention: left jaw swings to -x
            Rj = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            pts, tris = d[f"lnd_jaw_{side}_vis_pts"], d[f"lnd_jaw_{side}_vis_tris"]
            pl.add_mesh(pv.PolyData(np.asarray(pts, float) @ Rj.T, np.c_[np.full(len(tris), 3), tris].ravel())
                        .transform(T, inplace=False), color="#9aa0a6", specular=0.6)


def add_axes(pl, T, size, label, lp, lt, offset=(-0.3, -0.3, 0.35)):
    for k, col in enumerate(("#e03030", "#20a020", "#2050e0")):
        pl.add_mesh(pv.Arrow(start=T[:3, 3], direction=T[:3, k], scale=size, tip_length=0.25, tip_radius=0.08,
                             shaft_radius=0.03), color=col)
    lp.append(T[:3, 3] + size * np.array(offset))
    lt.append(label)


def build(pl: pv.Plotter, truth, dobot: Path, close: bool, rng: np.random.Generator) -> list[str]:
    add_rig(pl)
    cam_mid = add_camera(pl, truth)
    top = truth.top
    lp, lt, info = [], [], []
    tips = {"cutter": (np.array([0.022, 0.0, top - 0.004]), True),
            "grasper": (np.array([-0.035, -0.004, top + 0.02]), False)}
    u = nova2(dobot)
    for name, (tip, knife) in tips.items():
        base = BASES[name]
        T_W_base = make_T(Rotation.from_euler("z", np.arctan2(-base[1], -base[0])).as_matrix(), base)
        shaft = truth.arms[name].rcm_W - tip
        T_box, T_fl = instrument_frames(tip, shaft, base)
        q = solve_ik(u, T_W_base, T_fl, rng)
        F = u.fk(q)
        for link, vis in u.links.items():
            for v in vis:
                if v.kind != "mesh":
                    continue
                pl.add_mesh(load_mesh(v.file, v.scale).transform(T_W_base @ F[link] @ v.T, inplace=False),
                            color=COL[LINK_COLOR.get(link, "white")], smooth_shading=True, specular=0.35)
        pl.add_mesh(pv.Box(bounds=(-BOX[1] / 2, BOX[1] / 2, -BOX[2] / 2, BOX[2] / 2, -BOX[0] / 2, BOX[0] / 2))
                    .transform(T_box, inplace=False), color=COL["box"], specular=0.3)
        su = shaft / np.linalg.norm(shaft)
        a, b = tip + su * (0.031 if knife else 0.0097), tip + su * SHAFT_LEN
        pl.add_mesh(pv.Cylinder(center=(a + b) / 2, direction=su, radius=0.0042, height=float(np.linalg.norm(b - a)),
                                resolution=24), color=COL["shaft"], specular=0.5)
        add_tool_tip(pl, tip, su, knife)
        info.append(f"{name}: joints [" + ", ".join(f"{np.degrees(v):.0f}" for v in q.values()) + "] deg")
        if not close:
            lp.append(T_box[:3, 3] + np.array([0.0, 0.0, 0.11]))
            lt.append(f"{name}: Dobot Nova 2 + {'scalpel' if knife else 'needle-driver jaws'}")
            add_axes(pl, T_W_base, 0.09, f"B {name} (arm base)", lp, lt, offset=(0.0, 0.0, 0.25))
    add_axes(pl, np.eye(4), 0.06 if close else 0.08, "W (origin: sponge bottom centre)", lp, lt,
             offset=(-0.9, -0.2, 0.9) if close else (-0.3, -0.3, 0.35))
    add_axes(pl, truth.T_W_C, 0.05 if close else 0.08, "C (left camera)", lp, lt)
    if not close:
        lp += [cam_mid + np.array([0.0, -0.03, 0.07]), np.array([0.0, -0.11, -0.01])]
        lt += ["stereo camera", "sponge on 8 load cells"]
    else:
        lp += [np.r_[MARK_A, top + 0.006], np.r_[MARK_B, top + 0.006]]
        lt += ["A", "B"]
    pl.add_point_labels(np.array(lp), lt, font_size=20 if not close else 18, point_size=1, shape_opacity=0.8,
                        shape_color="white", text_color="black", always_visible=True, show_points=False)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dobot", default=str(ROOT.parent / "third_party" / "DOBOT_6Axis_ROS2_V4"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "setup.png"))
    args = ap.parse_args()
    truth = default_truth(7)
    shots = []
    for close in (False, True):
        pl = pv.Plotter(off_screen=True, window_size=(1600, 1100) if not close else (1100, 1100))
        pl.set_background("#f4f5f7", top="#c9d3df")
        info = build(pl, truth, Path(args.dobot), close, np.random.default_rng(0))
        pl.camera_position = ([(0.2, -0.21, 0.19), (0.0, 0.0, 0.022), (0, 0, 1)] if close else
                              [(0.35, -1.75, 0.8), (0.0, 0.08, 0.2), (0, 0, 1)])
        pl.enable_anti_aliasing("ssaa")
        shots.append(pl.screenshot(return_img=True))
        pl.close()
    print("\n".join(info))
    import cv2
    a, b = shots
    img = cv2.cvtColor(np.concatenate([a, np.full((a.shape[0], 12, 3), 255, np.uint8), b], axis=1), cv2.COLOR_RGB2BGR)
    img = np.concatenate([np.full((70, img.shape[1], 3), 255, np.uint8), img], axis=0)
    cv2.putText(img, "setup: two Dobot Nova 2 arms with instrument drive units, sponge on the load-cell fixture, stereo camera",
                (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(img, "workspace (cutter mid-cut A->B)", (a.shape[1] + 36, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (30, 30, 30), 2, cv2.LINE_AA)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, img)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
