"""Plot SOFA cut runs side by side: true tip depth and lateral error along the cut, force, kerf depth.

    python scripts/sim/plot_cut.py outputs/cut_fit outputs/cut_open --out outputs/cut_compare.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(run: Path):
    d = np.load(run / "run.npz")
    res = json.loads((run / "result.json").read_text())
    return d, res


def label(run: Path, res: dict) -> str:
    f = res["flags"]
    parts = ["vision" if f["vision"] else "no vision", "compl." if f["compliance"] else "no compl."]
    if not f.get("surface_fit", True):
        parts.append("no fit")
    if f.get("base_shift"):
        parts.append("base shifted " + "/".join(f"{x * 1e3:g}" for x in f["base_shift"]) + " mm")
    return f"{run.name}: " + ", ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="outputs/cut_compare.png")
    args = ap.parse_args()
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for run in map(Path, args.runs):
        d, res = load(run)
        a, b, top = d["a"], d["b"], float(d["top"])
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        ph = d["ctrl_phase"]
        cut = ph == "CUT"
        tip = d["tip_true"]
        s = (tip[:, :2] - a) @ u * 1e3
        lab = label(run, res)
        ax[0, 0].plot(s[cut], (top - tip[cut, 2]) * 1e3, label=lab)
        ax[0, 1].plot(s[cut], ((tip[cut, :2] - a) @ n) * 1e3, label=lab)
        ax[1, 0].plot(d["t"], d["fz"], label=lab, lw=0.8)
        k = res.get("kerf", {})
        if k.get("along_mm"):
            ax[1, 1].step(k["along_mm"], k["depth_mm"], where="mid", label=lab, lw=2, alpha=0.8)
    depth = float(d["depth"]) * 1e3
    L = float(np.linalg.norm(b - a)) * 1e3
    ax[0, 0].axhline(depth, color="k", ls="--", lw=0.8)
    ax[0, 0].set(xlabel="along cut A→B [mm]", ylabel="true tip depth [mm]", title=f"depth (target {depth:g} mm)")
    ax[0, 1].axhline(0, color="k", ls="--", lw=0.8)
    ax[0, 1].set(xlabel="along cut [mm]", ylabel="lateral error [mm]", title="tip off the A–B line")
    ax[1, 0].set(xlabel="t [s]", ylabel="Fz load cells [N]", title="calibrated vertical force")
    ax[1, 1].axvspan(0, L, color="0.9", zorder=0)
    ax[1, 1].invert_yaxis()
    ax[1, 1].axhline(depth, color="k", ls="--", lw=0.8)
    ax[1, 1].set(xlabel="along cut [mm] (grey: A→B)", ylabel="kerf depth below top [mm]",
                 title="opened kerf (removed mesh cells, 1.5 mm layers)")
    for x in ax.ravel():
        x.grid(alpha=0.3)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
