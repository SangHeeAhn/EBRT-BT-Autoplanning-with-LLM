"""Coordinate mapping — maps points in BT CT coordinates (fixed) to another image's coordinates (moving).

    q = mapping.map_points(p)      p: BT CT patient coordinates [mm], q: EBRT CT patient coordinates [mm]

Images are not resampled when transferring dose. BT-side voxel coordinates p are sent to q, and
the EBRT dose is read by interpolating at q (pull-back). This is the same way the TG-43 engine computes at
arbitrary points, so it can be used as is on a rotated BT dose grid.

Works without SimpleITK (numpy + scipy). DIR results are converted by registration.py into a
displacement field and stored in `DisplacementFieldMapping`.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates


class SpatialMapping:
    kind = "base"

    def map_points(self, points_mm: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> str:
        return self.kind


class IdentityMapping(SpatialMapping):
    """When the two images share a coordinate system (or a reference calculation that skips registration)."""
    kind = "identity"

    def map_points(self, points_mm):
        return np.atleast_2d(np.asarray(points_mm, dtype=float))


class RigidMapping(SpatialMapping):
    """q = R p + t  (4x4 homogeneous matrix)."""
    kind = "rigid"

    def __init__(self, matrix: np.ndarray):
        m = np.asarray(matrix, dtype=float)
        if m.shape != (4, 4):
            raise ValueError("matrix는 (4,4) 이어야 합니다")
        self.matrix = m

    @classmethod
    def from_translation(cls, shift_mm) -> "RigidMapping":
        m = np.eye(4)
        m[:3, 3] = np.asarray(shift_mm, dtype=float)
        return cls(m)

    def map_points(self, points_mm):
        p = np.atleast_2d(np.asarray(points_mm, dtype=float))
        return p @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def describe(self) -> str:
        t = self.matrix[:3, 3]
        return f"rigid (이동 {t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f} mm)"


class DisplacementFieldMapping(SpatialMapping):
    """q = p + u(p).  u is a displacement field [mm] stored on an axis-aligned grid.

    field  : (nz, ny, nx, 3)  displacement (ux, uy, uz)
    origin : (3,) centre of the first grid voxel (x, y, z) [mm]
    spacing: (3,) (dx, dy, dz) [mm]
    Points outside the grid are extrapolated with the nearest edge value.
    """
    kind = "deformable"

    def __init__(self, field: np.ndarray, origin, spacing, note: str = ""):
        f = np.asarray(field, dtype=np.float32)
        if f.ndim != 4 or f.shape[3] != 3:
            raise ValueError("field는 (nz, ny, nx, 3) 이어야 합니다")
        self.field = f
        self.origin = np.asarray(origin, dtype=float)
        self.spacing = np.asarray(spacing, dtype=float)
        self.note = note

    def displacement(self, points_mm) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points_mm, dtype=float))
        idx = (p - self.origin) / self.spacing          # (N,3) x,y,z indices
        coords = np.stack([idx[:, 2], idx[:, 1], idx[:, 0]])
        u = np.empty_like(p)
        for c in range(3):
            u[:, c] = map_coordinates(self.field[..., c], coords, order=1, mode="nearest")
        return u

    def map_points(self, points_mm):
        p = np.atleast_2d(np.asarray(points_mm, dtype=float))
        return p + self.displacement(p)

    def jacobian_determinant(self) -> np.ndarray:
        """Jacobian determinant of the transform (nz, ny, nx). Values of 0 or below indicate folding."""
        dx, dy, dz = self.spacing
        J = np.zeros(self.field.shape[:3] + (3, 3))
        for c in range(3):
            gz, gy, gx = np.gradient(self.field[..., c].astype(float), dz, dy, dx)
            J[..., c, 0], J[..., c, 1], J[..., c, 2] = gx, gy, gz
            J[..., c, c] += 1.0
        return np.linalg.det(J)

    def describe(self) -> str:
        mag = np.linalg.norm(self.field, axis=-1)
        kind = "rigid" if "[rigid" in self.note else "deformable"      # rigid results are also stored as a displacement field
        return (f"{kind} (변위 평균 {float(mag.mean()):.1f} mm, "
                f"최대 {float(mag.max()):.1f} mm){' ' + self.note if self.note else ''}")

    def save(self, path: str) -> None:
        np.savez_compressed(path, field=self.field, origin=self.origin,
                            spacing=self.spacing, note=self.note)

    @classmethod
    def load(cls, path: str) -> "DisplacementFieldMapping":
        d = np.load(path, allow_pickle=False)
        return cls(d["field"], d["origin"], d["spacing"], str(d["note"]))
