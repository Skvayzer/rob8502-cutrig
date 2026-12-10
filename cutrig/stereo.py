"""Calibrated stereo pair: load the known intrinsics/extrinsics, triangulate, reproject.

The camera calibration (K, dist of both cameras and the right-from-left transform R, T) is
GIVEN for this project; we only read it. Accepted file formats (see ``StereoCamera.load``):

- JSON written by ``StereoCamera.save`` (keys K1, D1, K2, D2, R, T, size), lengths in metres;
- OpenCV FileStorage YAML/XML with the same names (``cv2.stereoCalibrate`` output). If T is
  in millimetres pass ``units="mm"``.

Frame C is the LEFT camera optical frame (x right, y down, z forward). R, T map left-camera
coordinates into the right camera: ``p_R = R p_L + T`` (OpenCV convention).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class StereoCamera:
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray
    T: np.ndarray            # (3,) metres
    size: tuple[int, int]    # (width, height)
    P1: np.ndarray = field(init=False, repr=False)
    P2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        for name in ("K1", "D1", "K2", "D2", "R", "T"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), float))
        object.__setattr__(self, "T", self.T.reshape(3))
        object.__setattr__(self, "P1", np.c_[np.eye(3), np.zeros(3)])   # normalised projections
        object.__setattr__(self, "P2", np.c_[self.R, self.T])

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T))

    # ------------------------------------------------------------ io
    def to_json(self) -> dict:
        return {"K1": self.K1.tolist(), "D1": self.D1.ravel().tolist(), "K2": self.K2.tolist(),
                "D2": self.D2.ravel().tolist(), "R": self.R.tolist(), "T": self.T.tolist(),
                "size": list(self.size), "units": "m"}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def from_json(d: dict) -> StereoCamera:
        scale = 1e-3 if d.get("units", "m") == "mm" else 1.0
        return StereoCamera(np.array(d["K1"]), np.array(d["D1"]), np.array(d["K2"]), np.array(d["D2"]),
                            np.array(d["R"]), np.array(d["T"]) * scale, tuple(d["size"]))

    @staticmethod
    def load(path: str | Path, units: str | None = None) -> StereoCamera:
        path = Path(path)
        if path.suffix == ".json":
            d = json.loads(path.read_text())
            if units:
                d["units"] = units
            return StereoCamera.from_json(d)
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise FileNotFoundError(path)
        get = lambda *names: next(fs.getNode(n).mat() for n in names if not fs.getNode(n).empty())
        size_node = fs.getNode("size") if not fs.getNode("size").empty() else fs.getNode("image_size")
        size = tuple(int(v) for v in size_node.mat().ravel()) if not size_node.empty() else (0, 0)
        cam = StereoCamera(get("K1", "M1", "cameraMatrix1"), get("D1", "distCoeffs1"),
                           get("K2", "M2", "cameraMatrix2"), get("D2", "distCoeffs2"),
                           get("R"), get("T").ravel() * (1e-3 if units == "mm" else 1.0), size)
        fs.release()
        return cam

    # ------------------------------------------------------------ geometry
    def project(self, p_C: np.ndarray, right: bool = False) -> np.ndarray:
        """Project (N,3) left-camera points into pixels of the left (or right) image."""
        p_C = np.atleast_2d(np.asarray(p_C, float))
        if right:
            rvec = cv2.Rodrigues(self.R)[0]
            uv, _ = cv2.projectPoints(p_C, rvec, self.T, self.K2, self.D2)
        else:
            uv, _ = cv2.projectPoints(p_C, np.zeros(3), np.zeros(3), self.K1, self.D1)
        return uv.reshape(-1, 2)

    def undistort(self, uv: np.ndarray, right: bool = False) -> np.ndarray:
        """Pixels -> normalised image coordinates (x/z, y/z)."""
        K, D = (self.K2, self.D2) if right else (self.K1, self.D1)
        return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)

    def triangulate(self, uv_l: np.ndarray, uv_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Matched pixels (N,2) in both images -> (points (N,3) in C, reprojection error (N,) px).

        Linear (DLT) triangulation on undistorted normalised coordinates; the error is the
        larger of the left/right reprojection errors, use it to reject bad matches.
        """
        uv_l, uv_r = np.atleast_2d(uv_l), np.atleast_2d(uv_r)
        xl, xr = self.undistort(uv_l), self.undistort(uv_r, right=True)
        X = cv2.triangulatePoints(self.P1, self.P2, xl.T, xr.T)
        p = (X[:3] / X[3]).T
        err = np.maximum(np.linalg.norm(self.project(p) - uv_l, axis=1),
                         np.linalg.norm(self.project(p, right=True) - uv_r, axis=1))
        return p, err

    def epipolar_error(self, uv_l: np.ndarray, uv_r: np.ndarray) -> np.ndarray:
        """Distance [px, right image] of each right point from the epipolar line of its left match."""
        xl, xr = self.undistort(uv_l), self.undistort(uv_r, right=True)
        tx = np.array([[0, -self.T[2], self.T[1]], [self.T[2], 0, -self.T[0]], [-self.T[1], self.T[0], 0]])
        E = tx @ self.R
        hl, hr = np.c_[xl, np.ones(len(xl))], np.c_[xr, np.ones(len(xr))]
        lines = hl @ E.T
        d = np.abs(np.sum(lines * hr, axis=1)) / np.linalg.norm(lines[:, :2], axis=1)
        return d * self.K2[0, 0]

    def depth_sigma(self, z: float, px_sigma: float = 0.3) -> float:
        """Rough depth std [m] at range z for a disparity noise of px_sigma pixels."""
        return z * z * px_sigma / (self.K1[0, 0] * self.baseline)
