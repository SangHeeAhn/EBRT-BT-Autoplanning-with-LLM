"""RTSTRUCT contour → 3D binary mask (rasterize).

Key point: the contour planes **may not be patient-axial.**
In cervical brachytherapy it is common, following the GEC-ESTRO recommendations, to draw contours on
para-transverse MR perpendicular to the applicator axis. The plane normal is then tilted a few
degrees from the z axis, and rasterizing on an axial grid gets the volume badly wrong.

Therefore this module
  1) estimates the normal w of the contour planes by SVD over all RTSTRUCT points,
  2) builds an orthonormal basis (u, v, w), and
  3) rasterizes onto a grid defined in that coordinate system.
If the normal is the z axis, it automatically reduces to the previous axial behavior.

The only dependency is numpy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pydicom


# ---------------------------------------------------------------------------
# ROI name normalization
# ---------------------------------------------------------------------------
# ROIName in RTSTRUCT differs by institution/planner (CTV_HR, HRCTV, HR-CTV, sigmoid ...).
# The whole pipeline uses the standard names below, so map once when building the masks.
# Keys are lowercased with only alphanumerics kept.
ROI_ALIASES: dict[str, str] = {
    # targets
    "hrctv": "HR_CTV", "ctvhr": "HR_CTV", "hrctvfinal": "HR_CTV",
    "ctvhrt": "HR_CTV", "hrctv1": "HR_CTV",
    "irctv": "IR_CTV", "ctvir": "IR_CTV", "ctvir1": "IR_CTV",
    "gtv": "GTV", "gtvres": "GTV", "gtvt": "GTV",
    # OAR
    "bladder": "Bladder", "vesica": "Bladder",
    "rectum": "Rectum",
    "sigmoid": "Sigmoid", "colonsigmoid": "Sigmoid", "sigmoidcolon": "Sigmoid",
    "bowel": "Bowel", "bowelloops": "Bowel", "smallbowel": "Bowel",
    "urethra": "Urethra",
    "anus": "Anus", "analcanal": "Anus",
    # others
    "body": "BODY", "external": "BODY",
}


def canonical_roi_name(name: str) -> str:
    """RTSTRUCT ROIName -> pipeline standard name. Unknown names are returned unchanged."""
    key = re.sub(r"[^a-z0-9]", "", str(name).strip().lower())
    return ROI_ALIASES.get(key, str(name).strip())


# ---------------------------------------------------------------------------
# Contour plane coordinate system
# ---------------------------------------------------------------------------
@dataclass
class ContourFrame:
    """Coordinate system of the planes the contours lie on."""

    rotation: np.ndarray   # (3,3) rows = u, v, w (orthonormal). w = plane normal
    tilt_deg: float        # angle between the z axis and w
    planarity_mm: float    # maximum out-of-plane deviation of each contour (should be close to 0)

    @property
    def normal(self) -> np.ndarray:
        return self.rotation[2]


def _orthonormal_basis(w: np.ndarray) -> np.ndarray:
    """Build an orthonormal basis (u, v, w) from the normal w (as matrix rows)."""
    w = np.asarray(w, dtype=float)
    w = w / np.linalg.norm(w)
    # pick the axis least parallel to w to build u
    seed = np.eye(3)[int(np.argmin(np.abs(w)))]
    u = np.cross(seed, w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    R = np.stack([u, v, w])
    if np.linalg.det(R) < 0:      # keep a right-handed coordinate system
        R[1] = -R[1]
    return R


def contour_frame(rtstruct_path: str, roi_names: list[str] | None = None) -> ContourFrame:
    """Estimate the common plane normal from all contours of the RTSTRUCT."""
    rs = pydicom.dcmread(rtstruct_path)
    name_of = {int(s.ROINumber): canonical_roi_name(s.ROIName)
               for s in rs.StructureSetROISequence}
    wanted = None if roi_names is None else {canonical_roi_name(n) for n in roi_names}

    normals, weights, planarity = [], [], 0.0
    for roi in rs.get("ROIContourSequence", []):
        nm = name_of.get(int(roi.ReferencedROINumber))
        if wanted is not None and nm not in wanted:
            continue
        for c in roi.get("ContourSequence", []):
            d = np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
            if len(d) < 3:
                continue
            cen = d - d.mean(axis=0)
            n = np.linalg.svd(cen, full_matrices=False)[2][-1]
            if n[2] < 0:
                n = -n
            normals.append(n)
            weights.append(len(d))
            planarity = max(planarity, float(np.max(np.abs(cen @ n))))

    if not normals:
        raise ValueError("컨투어를 찾을 수 없습니다.")

    w = np.average(np.asarray(normals), axis=0, weights=np.asarray(weights, dtype=float))
    w /= np.linalg.norm(w)
    tilt = float(np.degrees(np.arccos(np.clip(abs(w[2]), -1.0, 1.0))))
    return ContourFrame(rotation=_orthonormal_basis(w), tilt_deg=tilt,
                        planarity_mm=planarity)


# ---------------------------------------------------------------------------
# Polygon rasterization
# ---------------------------------------------------------------------------
def rasterize_polygon(
    poly_xy: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
) -> np.ndarray:
    """Point-in-polygon test (even-odd crossing number).

    Parameters
    ----------
    poly_xy : (N, 2) polygon vertices (grid local coordinates) [mm]
    x_coords, y_coords : grid local coordinates [mm], ascending

    Returns
    -------
    (ny, nx) bool mask
    """
    ny, nx = len(y_coords), len(x_coords)
    mask = np.zeros((ny, nx), dtype=bool)
    if len(poly_xy) < 3:
        return mask

    xmin, ymin = poly_xy.min(axis=0)
    xmax, ymax = poly_xy.max(axis=0)
    ix0, ix1 = np.searchsorted(x_coords, xmin, "left"), np.searchsorted(x_coords, xmax, "right")
    iy0, iy1 = np.searchsorted(y_coords, ymin, "left"), np.searchsorted(y_coords, ymax, "right")
    if ix0 >= ix1 or iy0 >= iy1:
        return mask

    X, Y = np.meshgrid(x_coords[ix0:ix1], y_coords[iy0:iy1])
    inside = np.zeros(X.shape, dtype=bool)

    x1, y1 = poly_xy[:, 0], poly_xy[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)

    for a_x, a_y, b_x, b_y in zip(x1, y1, x2, y2):
        if a_y == b_y:                       # skip horizontal edges
            continue
        cond = (a_y > Y) != (b_y > Y)        # does the +x ray cross this edge
        if not cond.any():
            continue
        t = (Y - a_y) / (b_y - a_y)
        inside ^= cond & (X < a_x + t * (b_x - a_x))

    mask[iy0:iy1, ix0:ix1] = inside
    return mask


# ---------------------------------------------------------------------------
# 3D masks
# ---------------------------------------------------------------------------
def build_masks(
    rtstruct_path: str,
    grid,
    roi_names: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Convert the ROIs of an RTSTRUCT into bool masks with the grid's shape.

    Parameters
    ----------
    grid : DoseGrid  (includes rotation. Must match the contour plane coordinate system to be accurate)
    """
    rs = pydicom.dcmread(rtstruct_path)
    name_of = {int(s.ROINumber): canonical_roi_name(s.ROIName)
               for s in rs.StructureSetROISequence}
    wanted = None if roi_names is None else {canonical_roi_name(n) for n in roi_names}

    R = grid.rotation
    x_coords, y_coords, z_coords = grid.local_axes()
    nz, ny, nx = grid.shape
    out: dict[str, np.ndarray] = {}

    for roi in rs.get("ROIContourSequence", []):
        name = name_of.get(int(roi.ReferencedROINumber))
        if name is None or (wanted is not None and name not in wanted):
            continue
        contours = roi.get("ContourSequence", [])
        if not len(contours):
            continue

        # transform to local coordinates, then group by plane (w offset)
        planes: dict[float, list[np.ndarray]] = {}
        for c in contours:
            if str(getattr(c, "ContourGeometricType", "")) != "CLOSED_PLANAR":
                continue
            d = np.asarray(c.ContourData, dtype=float).reshape(-1, 3) @ R.T  # -> local
            key = round(float(np.mean(d[:, 2])), 2)
            planes.setdefault(key, []).append(d[:, :2])
        if not planes:
            continue

        plane_w = np.array(sorted(planes.keys()), dtype=float)
        slab = float(np.median(np.diff(plane_w))) if len(plane_w) > 1 else float(grid.spacing[2])
        half = max(slab, float(grid.spacing[2])) / 2.0

        plane_masks: dict[float, np.ndarray] = {}
        for key, polys in planes.items():
            m = np.zeros((ny, nx), dtype=bool)
            for poly in polys:
                m ^= rasterize_polygon(poly, x_coords, y_coords)
            plane_masks[key] = m

        vol = np.zeros((nz, ny, nx), dtype=bool)
        for k, wz in enumerate(z_coords):
            idx = int(np.argmin(np.abs(plane_w - wz)))
            if abs(plane_w[idx] - wz) <= half + 1e-6:
                vol[k] = plane_masks[round(float(plane_w[idx]), 2)]
        # Alias collision (e.g. Sigmoid + Colon_Sigmoid) — use the union. The OAR D2cm3 then does not depend on
        # which one was picked and is a conservative value.
        out[name] = (out[name] | vol) if name in out else vol

    return out


def mask_volume_cm3(mask: np.ndarray, spacing: np.ndarray) -> float:
    return float(mask.sum()) * float(np.prod(np.asarray(spacing, dtype=float))) / 1000.0


def contour_volume_cm3(rtstruct_path: str, roi_name: str,
                       frame: ContourFrame | None = None) -> float:
    """Reference volume [cm^3] computed as polygon area (shoelace) x plane spacing.

    For validating the rasterized volume — it does not depend on grid resolution.
    The area is computed within the contour plane, so it is accurate for oblique planes too.

    Note: polygon areas on the same plane are simply summed, so structures with
    holes are overestimated. In that case the rasterization, which handles them with XOR, is correct.
    """
    if frame is None:
        frame = contour_frame(rtstruct_path)
    R = frame.rotation

    rs = pydicom.dcmread(rtstruct_path)
    want = canonical_roi_name(roi_name)
    num = next((int(s.ROINumber) for s in rs.StructureSetROISequence
                if canonical_roi_name(s.ROIName) == want), None)
    if num is None:
        raise KeyError(f"ROI '{roi_name}' 없음")

    for roi in rs.ROIContourSequence:
        if int(roi.ReferencedROINumber) != num:
            continue
        planes: dict[float, float] = {}
        for c in roi.get("ContourSequence", []):
            d = np.asarray(c.ContourData, dtype=float).reshape(-1, 3) @ R.T
            x, y = d[:, 0], d[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            key = round(float(np.mean(d[:, 2])), 2)
            planes[key] = planes.get(key, 0.0) + area
        if not planes:
            return 0.0
        ws = np.array(sorted(planes.keys()))
        slab = float(np.median(np.diff(ws))) if len(ws) > 1 else 1.0
        return float(sum(planes.values()) * slab) / 1000.0
    return 0.0
