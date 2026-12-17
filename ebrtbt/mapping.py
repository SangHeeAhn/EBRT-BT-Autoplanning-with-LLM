"""좌표 매핑 — BT CT 좌표(fixed)의 점을 다른 영상 좌표(moving)로 옮긴다.

    q = mapping.map_points(p)      p: BT CT 환자좌표 [mm], q: EBRT CT 환자좌표 [mm]

선량을 옮길 때는 영상을 리샘플하지 않는다. BT 쪽 복셀 좌표 p를 q로 보낸 뒤
EBRT 선량을 q에서 보간해 읽는다 (pull-back). TG-43 엔진이 임의 점에서 계산하는
것과 같은 방식이라, 회전된 BT 선량 그리드에도 그대로 쓸 수 있다.

SimpleITK 없이 동작한다 (numpy + scipy). DIR 결과는 registration.py가
변위장으로 바꿔 `DisplacementFieldMapping`에 담는다.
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
    """두 영상이 같은 좌표계일 때 (또는 정합을 생략한 참고 계산)."""
    kind = "identity"

    def map_points(self, points_mm):
        return np.atleast_2d(np.asarray(points_mm, dtype=float))


class RigidMapping(SpatialMapping):
    """q = R p + t  (4x4 동차 행렬)."""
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
    """q = p + u(p).  u는 축정렬 격자에 저장된 변위장 [mm].

    field  : (nz, ny, nx, 3)  변위 (ux, uy, uz)
    origin : (3,) 격자 첫 복셀 중심 (x, y, z) [mm]
    spacing: (3,) (dx, dy, dz) [mm]
    격자 밖의 점은 가장 가까운 가장자리 값으로 외삽한다.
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
        idx = (p - self.origin) / self.spacing          # (N,3) x,y,z 인덱스
        coords = np.stack([idx[:, 2], idx[:, 1], idx[:, 0]])
        u = np.empty_like(p)
        for c in range(3):
            u[:, c] = map_coordinates(self.field[..., c], coords, order=1, mode="nearest")
        return u

    def map_points(self, points_mm):
        p = np.atleast_2d(np.asarray(points_mm, dtype=float))
        return p + self.displacement(p)

    def jacobian_determinant(self) -> np.ndarray:
        """변환의 야코비 행렬식 (nz, ny, nx). 0 이하이면 접힘(folding)이다."""
        dx, dy, dz = self.spacing
        J = np.zeros(self.field.shape[:3] + (3, 3))
        for c in range(3):
            gz, gy, gx = np.gradient(self.field[..., c].astype(float), dz, dy, dx)
            J[..., c, 0], J[..., c, 1], J[..., c, 2] = gx, gy, gz
            J[..., c, c] += 1.0
        return np.linalg.det(J)

    def describe(self) -> str:
        mag = np.linalg.norm(self.field, axis=-1)
        kind = "rigid" if "[rigid" in self.note else "deformable"      # 강체 결과도 변위장으로 저장한다
        return (f"{kind} (변위 평균 {float(mag.mean()):.1f} mm, "
                f"최대 {float(mag.max()):.1f} mm){' ' + self.note if self.note else ''}")

    def save(self, path: str) -> None:
        np.savez_compressed(path, field=self.field, origin=self.origin,
                            spacing=self.spacing, note=self.note)

    @classmethod
    def load(cls, path: str) -> "DisplacementFieldMapping":
        d = np.load(path, allow_pickle=False)
        return cls(d["field"], d["origin"], d["spacing"], str(d["note"]))
