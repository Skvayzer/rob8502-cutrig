"""Rig configuration file (``config/rig_*.json``): stereo file, sponge size, colours, cut defaults.

Paths inside the file are relative to the file's own directory.
"""
from __future__ import annotations

import json
from pathlib import Path

from .procedure import ProcedureConfig
from .safety import SafetyLimits
from .sponge_pose import SpongeModel
from .stereo import StereoCamera
from .vision import HSVRange

DEFAULT_HSV = {
    "marker_cutter": {"lo": [24, 150, 120], "hi": [36, 255, 255]},     # yellow sticker on the knife shaft
    "marker_grasper": {"lo": [140, 120, 100], "hi": [168, 255, 255]},  # magenta sticker on the grasper
    "mark_A": {"lo": [50, 120, 80], "hi": [72, 255, 255]},             # green dot: cut start
    "mark_B": {"lo": [100, 150, 80], "hi": [122, 255, 255]},           # blue dot: cut end
    "sponge": {"lo": [3, 90, 40], "hi": [22, 255, 255]},               # orange scrub layer
}


def load_rig_config(path: str | Path) -> tuple[dict, ProcedureConfig]:
    path = Path(path)
    d = json.loads(path.read_text())
    base = path.parent
    cam = StereoCamera.load(base / d["stereo"], units=d.get("stereo_units"))
    sp = d.get("sponge", {})
    sponge = SpongeModel(size=tuple(sp.get("size_m", SpongeModel.size)),
                         camera_dir_W=tuple(sp.get("camera_dir_W", SpongeModel.camera_dir_W)))
    hsv = {**DEFAULT_HSV, **d.get("hsv", {})}
    cfg = ProcedureConfig(
        cam=cam, sponge=sponge,
        marker_hsv={a: HSVRange.from_json(hsv[f"marker_{a}"]) for a in d.get("arms", ["cutter", "grasper"])},
        sponge_hsv=HSVRange.from_json(hsv["sponge"]),
        **{k: ([(w, tuple(xy)) for w, xy in v] if k == "weights_N" else v) for k, v in d.get("procedure", {}).items()},
    )
    if "touch_points_W" in d:
        cfg.touch_points_W = {a: [tuple(x) for x in v] for a, v in d["touch_points_W"].items()}
    d["hsv"] = hsv
    SafetyLimits.from_json(d.get("safety"))          # fail early on a typo in the safety section
    return d, cfg


def safety_limits(raw: dict) -> SafetyLimits:
    return SafetyLimits.from_json(raw.get("safety"))
