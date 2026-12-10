"""Minimal URDF reader + forward kinematics (visual geometry only), for picturing the dVRK PSMs.

Handles fixed / revolute / continuous / prismatic joints and mimic joints; visuals with mesh
(STL / OBJ / DAE via trimesh, ``package://`` paths), cylinder, box and sphere geometry.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def origin_T(el) -> np.ndarray:
    T = np.eye(4)
    if el is None:
        return T
    xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in el.get("rpy", "0 0 0").split()]
    T[:3, :3], T[:3, 3] = rpy_matrix(*rpy), xyz
    return T


def axis_angle(axis: np.ndarray, a: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    T: np.ndarray
    axis: np.ndarray
    mimic: tuple[str, float, float] | None = None
    limit: tuple[float, float] | None = None


@dataclass
class Visual:
    T: np.ndarray
    kind: str                       # mesh | cylinder | box | sphere
    file: str = ""
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    size: tuple = ()
    rgba: tuple | None = None
    name: str = ""


class URDF:
    def __init__(self, path: str | Path, package_dirs: dict[str, Path] | None = None,
                 substitutions: dict[str, str] | None = None):
        text = Path(path).read_text()
        for k, v in (substitutions or {}).items():       # e.g. {"$(find cra_description)": "/abs/path"}
            text = text.replace(k, v)
        root = ET.fromstring(text)
        package_dirs = package_dirs or {}
        self.package_dirs = package_dirs
        mats = {m.get("name"): self._rgba(m) for m in root.findall("material")}
        self.links: dict[str, list[Visual]] = {}
        for ln in root.findall("link"):
            vis = []
            for v in ln.findall("visual"):
                g = v.find("geometry")
                m = v.find("material")
                rgba = self._rgba(m) if m is not None else None
                if rgba is None and m is not None:
                    rgba = mats.get(m.get("name"))
                T = origin_T(v.find("origin"))
                if g.find("mesh") is not None:
                    me = g.find("mesh")
                    sc = np.array([float(s) for s in me.get("scale", "1 1 1").split()])
                    vis.append(Visual(T, "mesh", self.resolve(me.get("filename")), sc, rgba=rgba, name=v.get("name", "")))
                elif g.find("cylinder") is not None:
                    c = g.find("cylinder")
                    vis.append(Visual(T, "cylinder", size=(float(c.get("radius")), float(c.get("length"))), rgba=rgba))
                elif g.find("box") is not None:
                    vis.append(Visual(T, "box", size=tuple(float(s) for s in g.find("box").get("size").split()), rgba=rgba))
                elif g.find("sphere") is not None:
                    vis.append(Visual(T, "sphere", size=(float(g.find("sphere").get("radius")),), rgba=rgba))
            self.links[ln.get("name")] = vis
        self.joints: dict[str, Joint] = {}
        for j in root.findall("joint"):
            ax = j.find("axis")
            mi = j.find("mimic")
            li = j.find("limit")
            self.joints[j.get("name")] = Joint(
                j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                origin_T(j.find("origin")),
                np.array([float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()]),
                None if mi is None else (mi.get("joint"), float(mi.get("multiplier", 1)), float(mi.get("offset", 0))),
                None if li is None or li.get("lower") is None else (float(li.get("lower")), float(li.get("upper"))))
        children = {j.child for j in self.joints.values()}
        roots = [k for k in self.links if k not in children]
        self.root = roots[0]

    @staticmethod
    def _rgba(m):
        if m is None or m.find("color") is None:
            return None
        return tuple(float(v) for v in m.find("color").get("rgba").split())

    def resolve(self, uri: str) -> str:
        if uri.startswith("package://"):
            pkg, rest = uri[len("package://"):].split("/", 1)
            return str(self.package_dirs[pkg] / rest)
        return uri[len("file://"):] if uri.startswith("file://") else uri

    def joint_value(self, name: str, q: dict[str, float]) -> float:
        j = self.joints[name]
        if j.mimic is not None:
            src, mult, off = j.mimic
            return mult * self.joint_value(src, q) + off
        return float(q.get(name, 0.0))

    def fk(self, q: dict[str, float]) -> dict[str, np.ndarray]:
        """World (root) pose of every link."""
        out = {self.root: np.eye(4)}
        by_parent: dict[str, list[Joint]] = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        stack = [self.root]
        while stack:
            p = stack.pop()
            for j in by_parent.get(p, []):
                M = np.eye(4)
                if j.type in ("revolute", "continuous"):
                    M[:3, :3] = axis_angle(j.axis, self.joint_value(j.name, q))
                elif j.type == "prismatic":
                    M[:3, 3] = j.axis / np.linalg.norm(j.axis) * self.joint_value(j.name, q)
                out[j.child] = out[p] @ j.T @ M
                stack.append(j.child)
        return out
