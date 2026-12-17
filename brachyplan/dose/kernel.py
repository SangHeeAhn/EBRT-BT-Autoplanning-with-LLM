"""Dose grid definition, 3D dose calculation, and dwell influence matrix (kernel) generation.

The grid supports **rotation (oblique)**. In cervical brachytherapy, following the GEC-ESTRO
recommendations, contours are often drawn on para-transverse images perpendicular to the applicator axis,
so the structure planes are tilted relative to the patient axial direction. Rasterizing on an
axial grid then distorts the volumes badly (up to -32% in this case).

TG-43 computes dose at arbitrary points, so the grid does not need to be axis-aligned at all.
Defining the grid directly in the contour-plane coordinate system is therefore accurate and simple.

The inverse optimization of Phase 2 uses the form  dose = A^T . t.
  A[k, i] = dose that dwell k delivers to voxel i per unit time (1 s) [Gy/s]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tg43 import TG43Calculator


@dataclass
class DoseGrid:
    """Orthogonal grid. The rows of rotation are the directions of the grid x/y/z axes in patient coordinates.

    Patient coordinates of the center of voxel (i, j, k)
        p = origin + i*spacing[0]*u + j*spacing[1]*v + k*spacing[2]*w
    where u, v, w = rotation[0], rotation[1], rotation[2] (orthonormal).
    """

    origin: np.ndarray            # (3,) [mm] patient coordinates
    spacing: np.ndarray           # (3,) (dx, dy, dz) [mm]
    shape: tuple[int, int, int]   # (nz, ny, nx)
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=float)
        self.spacing = np.asarray(self.spacing, dtype=float)
        self.rotation = np.asarray(self.rotation, dtype=float)
        if self.rotation.shape != (3, 3):
            raise ValueError("rotation은 (3,3) 이어야 합니다.")
        if not np.allclose(self.rotation @ self.rotation.T, np.eye(3), atol=1e-8):
            raise ValueError("rotation이 정규직교가 아닙니다.")

    @property
    def is_axial(self) -> bool:
        return bool(np.allclose(self.rotation, np.eye(3), atol=1e-9))

    @property
    def voxel_volume_cm3(self) -> float:
        return float(np.prod(self.spacing)) / 1000.0

    def n_voxels(self) -> int:
        return int(np.prod(self.shape))

    # ------------------------------------------------------------------
    def local_origin(self) -> np.ndarray:
        """Local coordinates (3,) of origin projected onto the grid axes (u, v, w)."""
        return self.rotation @ self.origin

    def local_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Axis coordinate values (x, y, z) in the local coordinate system. Used for rasterization."""
        nz, ny, nx = self.shape
        o = self.local_origin()
        return (
            o[0] + np.arange(nx) * self.spacing[0],
            o[1] + np.arange(ny) * self.spacing[1],
            o[2] + np.arange(nz) * self.spacing[2],
        )

    def to_local(self, points_mm: np.ndarray) -> np.ndarray:
        """Patient coordinates → grid local coordinates."""
        return np.atleast_2d(np.asarray(points_mm, dtype=float)) @ self.rotation.T

    def points(self) -> np.ndarray:
        """(nz*ny*nx, 3) **patient coordinates** of the voxel centers. The order is C-order (z, y, x)."""
        x, y, z = self.local_axes()
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        local = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        return local @ self.rotation  # local -> patient

    def points_at(self, flat_idx: np.ndarray) -> np.ndarray:
        """Only the voxel center coordinates at the given flat indices (M, 3).

        The result equals `points()[idx]`, but **the whole grid is not built.**
        Voxels of interest are usually under 10 % of the total (9.1 % in this case), so building
        everything wastes memory on coordinates that are never used — on a 1 mm grid,
        7.29 million voxels x 3 x 8 byte = 175 MB.
        """
        nz, ny, nx = self.shape
        idx = np.asarray(flat_idx, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= nz * ny * nx):
            raise IndexError("flat_idx가 그리드 범위를 벗어났습니다.")
        k, rem = np.divmod(idx, ny * nx)      # z
        j, i = np.divmod(rem, nx)             # y, x
        o = self.local_origin()
        local = np.stack([o[0] + i * self.spacing[0],
                          o[1] + j * self.spacing[1],
                          o[2] + k * self.spacing[2]], axis=1)
        return local @ self.rotation


# ---------------------------------------------------------------------------
def make_grid(
    points_mm: np.ndarray,
    rotation: np.ndarray | None = None,
    spacing_mm: float | tuple[float, float, float] = 2.0,
    margin_mm: float = 15.0,
) -> DoseGrid:
    """Build a grid that contains all the given points (in the rotated coordinate system)."""
    R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    sp = np.asarray((spacing_mm,) * 3 if np.isscalar(spacing_mm) else spacing_mm, dtype=float)

    pts = np.atleast_2d(np.asarray(points_mm, dtype=float))
    local = pts @ R.T
    lo = local.min(axis=0) - margin_mm
    hi = local.max(axis=0) + margin_mm
    n = np.maximum(np.ceil((hi - lo) / sp).astype(int) + 1, 1)

    origin = lo @ R  # local -> patient
    return DoseGrid(origin=origin, spacing=sp,
                    shape=(int(n[2]), int(n[1]), int(n[0])), rotation=R)


# ---------------------------------------------------------------------------
def compute_dose_grid(
    calc: TG43Calculator,
    grid: DoseGrid,
    dwells,
    sk: float,
    chunk: int = 200_000,
) -> np.ndarray:
    """Dose on the whole grid [Gy]. shape = grid.shape."""
    pts = grid.points()
    out = np.zeros(len(pts), dtype=np.float64)
    for s in range(0, len(pts), chunk):
        out[s:s + chunk] = calc.dose_at_points(pts[s:s + chunk], dwells, sk)
    return out.reshape(grid.shape)


def compute_kernel(
    calc: TG43Calculator,
    points_mm: np.ndarray,
    dwells,
    sk: float,
) -> np.ndarray:
    """Influence matrix A [Gy/s]. shape = (n_dwell, n_point).

    dose[i] = sum_k A[k, i] * t[k]   (t [s])
    """
    pts = np.atleast_2d(np.asarray(points_mm, dtype=float))
    A = np.zeros((len(dwells), len(pts)), dtype=np.float64)
    for k, d in enumerate(dwells):
        # cGy/h/U -> Gy/s : / 100 / 3600
        A[k] = calc.dose_rate_per_U(pts, d.position, d.axis) * sk / 100.0 / 3600.0
    return A
