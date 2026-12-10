"""Material-removal cutting for the SOFA sponge twin: the knife opens a real kerf.

The twin's own cutting (scenes/cutting.py) releases ties across a pre-split plane: nothing is
removed, the faces close again behind the blade, and once the blade sits in its own slit it
slides with ~0 force. Here instead the sponge mesh carries a one-cell-wide kerf column at
x = cut_x (rig.make_sponge(cut_x, kerf)), and column cells are DELETED from the FEM mesh as the
knife cuts through them (SOFA TopologicalChangeProcessor; TetrahedralCorotationalFEMForceField
keeps per-element stiffness through removals). So the slot stays open, the kerf walls become
collision surface, and the knife has to keep cutting fresh foam ahead of it to advance.

Mesh: rig.RES's z planes are remapped so the top 9 mm (the cut zone) has 1.5 mm layers and the
foam below 3 x 4 mm layers (10 node planes, ~1 s per step); the scrub/foam interface (15 mm)
stays a node plane.

Cutting rule, every step: a column cell (one mesh cell: along-cut span x layer) is removed when
  - the knife pushes on the sponge with more than f_cut: foam deforms until the cutting
    resistance is reached, then separates,
  - the true knife tip is inside the cell's along-cut span (+- REACH: the edge cuts slightly
    ahead of the point),
  - the tip is at least BITE of the layer thickness below the layer's top (rest coordinates),
  - and the tip is inside the kerf column laterally (a knife beside it only presses the foam).
The kerf width (3 mm) is the column's, wider than a real scalpel's slit.

Force gate (f_cut > 0): with a gate (e.g. the twin's 0.8 N guess) the cut stalls after ~8 mm:
SOFA's contact does not pick up the kerf walls exposed by removal, so the knife then passes
through the remaining foam with ~0 force and never reaches the gate. The default is therefore
a sharp knife inside the foam: the top layer still needs f_skin (0.8 N) to pierce, so the foam
indents under the knife before it gives way (the plunge force data the controller fits), but
below and ahead of that the geometry of the cut is simulated and the cutting resistance is not.
"""
from __future__ import annotations

import numpy as np
import rig  # sofa-force-twin/scenes (on sys.path)
import rig_tools
import tools

KERF = 0.003
Z_PLANES = np.array([0.0, 4.0, 8.0, 12.0, 13.5, 15.0, 16.5, 18.0, 19.5, 21.0]) * 1e-3


def refine_mesh_z() -> None:
    """Remap rig's regular z node planes onto Z_PLANES (call before building the scene)."""
    if getattr(rig, "_kerf_refined", False):
        return
    rig.RES = (rig.RES[0], rig.RES[1], len(Z_PLANES))
    base = rig.make_mesh

    def make_mesh(res, size, xs=None):
        pts, tets = base(res, size, xs)
        i = np.rint(pts[:, 2] / (size[2] / (res[2] - 1))).astype(int)
        pts = pts.copy()
        pts[:, 2] = Z_PLANES[i]
        return pts, tets
    rig.make_mesh = make_mesh
    rig._kerf_refined = True


class KerfCutRecorder(rig_tools.Recorder):
    """Twin Recorder (moves the knife, logs forces) plus the removal cutting rule."""

    f_cut = 0.0             # force gate inside the foam [N]; 0 = sharp (see the module note on contact)
    f_skin = 0.8            # force to pierce the top layer (the twin's F_CUT guess) [N]
    reach = 0.001           # cut this far ahead/behind of the tip along the cut [m]
    bite = 0.3              # fraction of a layer the tip must be inside it

    def __init__(self, *args, **kwargs):
        cut_x = kwargs.pop("kerf_x")
        super().__init__(*args, **kwargs)  # must run before any attribute is set (SOFA controller)
        self.cut_x = cut_x
        self.log.update({"cells_cut": [], "knife_push": []})
        self.processor = None
        self.cells = None

    # ---------------------------------------------------------------- setup (after init)
    def setup(self, sponge_node) -> None:
        self.node = sponge_node
        self.processor = sponge_node.cutter
        self.tets0 = np.array(sponge_node.topo.tetrahedra.value)
        rest = np.array(sponge_node.dofs.rest_position.value)
        self.n_nodes = len(rest)
        c = rest[self.tets0].mean(axis=1)
        col = np.flatnonzero(np.abs(c[:, 0] - self.cut_x) < KERF / 2)
        ys = np.unique(np.round(rest[:, 1], 7))
        zs = np.unique(np.round(rest[:, 2], 7))
        iy = np.searchsorted(ys, c[col, 1]) - 1
        iz = np.searchsorted(zs, c[col, 2]) - 1
        keys = sorted(set(zip(iy.tolist(), iz.tolist())))
        self.cells = [{"y": (ys[a], ys[a + 1]), "z": (zs[b], zs[b + 1]),
                       "tets": col[(iy == a) & (iz == b)]} for a, b in keys]
        self.cell_step = np.full(len(self.cells), -1)
        self.z_top = float(zs[-1])
        self.tet_step = np.full(len(self.tets0), -1)
        self._index = None
        self.missed_lateral = 0

    def _current_index(self) -> dict:
        if self._index is None:
            cur = np.sort(np.array(self.node.topo.tetrahedra.value), axis=1)
            self._index = {tuple(t): i for i, t in enumerate(cur.tolist())}
        return self._index

    # ---------------------------------------------------------------- per step
    def onAnimateBeginEvent(self, event):
        super().onAnimateBeginEvent(event)
        if self.cells is not None and self.log["t"]:
            self.cut()

    def tip(self) -> np.ndarray:
        pose = np.asarray(self.log["blade_pose"][-1])
        return pose[:3] + tools.matrix_from_quat(pose[3:]) @ tools.KNIFE_TIP

    def cut(self) -> None:
        f = float(np.linalg.norm(self.log["blade_force"][-1]))
        tip = self.tip()
        if abs(tip[0] - self.cut_x) > KERF / 2:
            self.missed_lateral += 1
            return
        step = len(self.log["t"])
        sel = []
        for k, cell in enumerate(self.cells):
            if self.cell_step[k] >= 0:
                continue
            (y0, y1), (z0, z1) = cell["y"], cell["z"]
            gate = self.f_skin if z1 >= self.z_top - 1e-6 else self.f_cut
            if (y0 - self.reach <= tip[1] <= y1 + self.reach and tip[2] <= z1 - self.bite * (z1 - z0)
                    and f >= gate):
                sel.append(k)
        if not sel:
            return
        idx = self._current_index()
        orig = np.concatenate([self.cells[k]["tets"] for k in sel])
        cur = [idx[tuple(t)] for t in np.sort(self.tets0[orig], axis=1).tolist() if tuple(t) in idx]
        self.cell_step[sel] = step
        self.tet_step[orig] = step
        if cur:
            self.processor.tetrahedraToRemove.value = sorted(cur)
            self.processor.timeToRemove.value = self.getContext().getTime() + 0.5 * rig_tools.DT
            self._index = None                       # SOFA reorders tetrahedra on removal

    def onAnimateEndEvent(self, event):
        super().onAnimateEndEvent(event)
        n = len(self.node.dofs.position.value) if self.cells is not None else 0
        if self.cells is not None and n != self.n_nodes:
            raise RuntimeError(f"node count changed on removal ({self.n_nodes} -> {n}): positions no longer align")
        self.log["cells_cut"].append(int((self.cell_step >= 0).sum()) if self.cells is not None else 0)
        self.log["knife_push"].append(float(np.linalg.norm(self.log["blade_force"][-1])))

    # ---------------------------------------------------------------- results
    def kerf_profile(self, top: float, a_y: float, direction: float, bin_len: float = 0.003) -> dict:
        """Depth of the opened kerf along the cut (deepest removed cell per column of cells)."""
        cut = self.cell_step >= 0
        if not cut.any():
            return {"cells_cut": 0}
        cols = {}
        for k in np.flatnonzero(cut):
            y = self.cells[k]["y"]
            cols.setdefault(y, []).append(self.cells[k]["z"][0])
        s = np.array([((y[0] + y[1]) / 2 - a_y) * direction for y in cols])
        depth = np.array([top - min(z) for z in cols.values()])
        order = np.argsort(s)
        return {"cells_cut": int(cut.sum()), "of": len(self.cells),
                "along_mm": (1e3 * s[order]).tolist(), "depth_mm": (1e3 * depth[order]).tolist(),
                "extent_mm": [float(1e3 * min(y[0] - a_y if direction > 0 else a_y - y[1] for y in cols)),
                              float(1e3 * max(y[1] - a_y if direction > 0 else a_y - y[0] for y in cols))],
                "missed_lateral_steps": int(self.missed_lateral)}


def make_sponge_kerf(cut_x: float):
    """rig.make_sponge with the kerf column (for reference/tests; the scene builds it itself)."""
    refine_mesh_z()
    return rig.make_sponge(cut_x, kerf=KERF)
