"""정합 평가와 수동 정합.

자동 정합(BT CT -> EBRT CT)을 눈으로 확인하고, 필요하면 강체 이동·회전을 손으로 더해 저장한다.

* 수동 정합은 **강체**다. 자동 강체 결과 M_auto에 화면에서 준 이동·회전 T를 더한다.
  화면(BT 좌표)에서 EBRT 영상을 T만큼 움직였다는 것은, BT의 점 p에 EBRT의 M_auto · T⁻¹ · p가 온다는 뜻이다.
      M_manual = M_auto · T⁻¹
  T는 표시 격자의 좌표계(화면의 가로·세로·슬라이스 방향)에서 pivot(선원 위치의 중심)을 축으로 한다.
* 저장하면 `output/<케이스>/registration/fx<k>_manual.json`에 남고, `open_session`이 자동 정합 대신 쓴다
  (웹 화면, 콘솔 실행, 모델 비교 모두 같다). 변형 정합을 골랐더라도 수동 정합이 있으면 강체만 쓴다.
* "승인"은 자동 결과를 그대로 쓴다는 기록만 남긴다 (계산은 바뀌지 않는다).
* CT 파일이 바뀌면(이름·크기) 저장된 수동 정합은 쓰지 않는다.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mapping import RigidMapping

MAX_SHIFT_MM = 150.0
MAX_ROT_DEG = 45.0


def manual_path(work: Path, fx: int) -> Path:
    return Path(work) / "registration" / f"fx{fx}_manual.json"


def inputs_hash(fixed_files: dict, moving_files: dict) -> str:
    """정합에 쓰는 영상 파일(이름·크기)의 지문. 수동 정합이 어느 CT 쌍에 대한 것인지 확인한다."""
    inputs = [[(Path(p).name, Path(p).stat().st_size) for p in sorted(f.get(m) or [])]
              for f in (fixed_files, moving_files) for m in ("CT",)]
    return hashlib.sha1(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_review(work: Path, fx: int) -> dict | None:
    try:
        return json.loads(manual_path(work, fx).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def clean_params(params: dict | None) -> dict:
    """화면에서 온 이동 [mm]·회전 [deg] 값을 검사한다."""
    p = params or {}
    t = [float(v) for v in (p.get("t") or [0, 0, 0])]
    r = [float(v) for v in (p.get("r") or [0, 0, 0])]
    if len(t) != 3 or len(r) != 3 or not all(np.isfinite(t + r)):
        raise ValueError("이동·회전 값이 올바르지 않습니다.")
    if max(abs(v) for v in t) > MAX_SHIFT_MM or max(abs(v) for v in r) > MAX_ROT_DEG:
        raise ValueError(f"이동은 ±{MAX_SHIFT_MM:g} mm, 회전은 ±{MAX_ROT_DEG:g}도 안에서만 줄 수 있습니다.")
    return {"t": [round(v, 2) for v in t], "r": [round(v, 2) for v in r]}


def is_zero(params: dict) -> bool:
    return all(abs(v) < 1e-6 for v in params["t"] + params["r"])


def _rot(r_deg) -> np.ndarray:
    """R = Rz · Ry · Rx (도). x = 가로축(좌우), y = 세로축(앞뒤), z = 슬라이스 방향."""
    ax, ay, az = np.deg2rad(r_deg)
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def compose(auto: np.ndarray, grid_rotation: np.ndarray, pivot_mm: np.ndarray, params: dict) -> np.ndarray:
    """자동 강체 행렬에 화면에서 준 이동·회전을 더한 4x4 행렬 (BT 환자좌표 -> EBRT 환자좌표)."""
    G = np.asarray(grid_rotation, dtype=float)           # 행 = 화면 축의 환자좌표 방향 (local = G · patient)
    R = G.T @ _rot(params["r"]) @ G                       # 환자좌표에서의 회전
    d = G.T @ np.asarray(params["t"], dtype=float)        # 환자좌표에서의 이동
    c = np.asarray(pivot_mm, dtype=float)
    T = np.eye(4)                                         # p' = R (p - c) + c + d
    T[:3, :3], T[:3, 3] = R, c + d - R @ c
    return np.asarray(auto, dtype=float) @ np.linalg.inv(T)


def auto_rigid(session) -> np.ndarray | None:
    """자동 정합의 강체 행렬. 수동 정합이 적용된 세션에서도 자동 값을 돌려준다."""
    reg = session.registration or {}
    mat = (reg.get("auto") or {}).get("matrix")
    if mat is not None:
        return np.asarray(mat, dtype=float)
    from .viewer import display_rigid
    rigid, _ = display_rigid(session)
    return None if rigid is None else np.asarray(rigid.matrix, dtype=float)


def pivot_of(session) -> np.ndarray:
    """회전축이 지나는 점: 선원 위치의 중심 (applicator 가운데)."""
    return np.mean([d.position for d in session.fraction.ctx.plan.dwells], axis=0)


def apply_manual(registration: dict, review: dict) -> dict:
    """세션의 정합 요약을 수동 정합 기준으로 바꾼다. 자동 결과는 'auto'에 남긴다."""
    reg = dict(registration or {})
    qa = dict(reg.get("qa") or {})
    reg["auto"] = {"mode": reg.get("mode"), "matrix": review.get("auto_matrix"),
                   "structures": qa.get("structures") or {}, "bone_dsc": (qa.get("rigid") or {}).get("bone_dsc")}
    mq = review.get("qa") or {}
    qa["structures"] = mq.get("structures") or {}
    qa["rigid"] = {**(qa.get("rigid") or {}), "matrix": review["matrix"], "bone_dsc": mq.get("bone_dsc"),
                   "rotation_deg": mq.get("rotation_deg") or [0.0, 0.0, 0.0]}
    qa["warnings"] = list(mq.get("warnings") or [])
    qa.pop("jacobian", None)
    qa["method"] = "manual"
    p = review.get("params") or {"t": [0, 0, 0], "r": [0, 0, 0]}
    reg.update(mode="manual", qa=qa, manual={k: review.get(k) for k in ("params", "reviewer", "time", "comment")},
               summary=["수동 정합 (%s, %s): 자동 강체 결과에서 이동 (%.1f, %.1f, %.1f) mm, 회전 (%.1f, %.1f, %.1f) deg"
                        % (review.get("reviewer", "?"), review.get("time", "?"), *p["t"], *p["r"])])
    return reg


def session_override(work: Path, fx: int, fixed_files: dict, moving_files: dict, registration: dict):
    """open_session에서 쓴다. 저장된 수동 정합이 있으면 (RigidMapping, 바뀐 정합 요약, 주의문)을 돌려준다."""
    rv = load_review(work, fx)
    if not rv or rv.get("status") != "manual" or rv.get("matrix") is None:
        return None, registration, None
    if rv.get("inputs") != inputs_hash(fixed_files, moving_files):
        return None, registration, ("저장된 수동 정합은 다른 CT에 대한 것이라 쓰지 않았습니다 — "
                                    "정합 평가 화면에서 다시 확인하십시오.")
    return RigidMapping(np.asarray(rv["matrix"], dtype=float)), apply_manual(registration, rv), None


# ---------------------------------------------------------------------------
@dataclass
class Workspace:
    """정합 평가 화면용: BT CT와 EBRT CT를 메모리에 두고, 요청한 단면만 그때그때 옮긴다."""
    grid: object
    factor: int
    bt: object                 # ImageVolume
    ebrt: object               # ImageVolume
    auto: np.ndarray
    pivot: np.ndarray
    inputs: str

    @classmethod
    def open(cls, session) -> "Workspace":
        from .case import scan_dicom
        from .viewer import ImageVolume, bt_display_grid, fine_factor
        auto = auto_rigid(session)
        if auto is None or session.layout.ebrt_dir is None:
            raise FileNotFoundError("자동 정합 결과가 없습니다 (EBRT CT 또는 BT CT가 없거나 정합에 실패했습니다).")
        bf = scan_dicom(session.fraction.folder, recursive=False)
        ef = scan_dicom(session.layout.ebrt_dir)
        if not (bf.get("CT") and ef.get("CT")):
            raise FileNotFoundError("BT CT 또는 EBRT CT가 없습니다.")
        grid = bt_display_grid(session)
        return cls(grid=grid, factor=fine_factor(grid), bt=ImageVolume(bf["CT"]), ebrt=ImageVolume(ef["CT"]),
                   auto=auto, pivot=pivot_of(session), inputs=inputs_hash(bf, ef))

    def meta(self) -> dict:
        nz, ny, nx = self.grid.shape
        sp = [float(v) for v in np.asarray(self.grid.spacing, float) * np.ones(3)]
        local = (self.grid.rotation @ self.pivot - self.grid.local_origin()) / np.asarray(sp)
        return {"shape": [int(nz), int(ny), int(nx)], "spacing": sp, "factor": int(self.factor),
                "pivot_index": [round(float(v), 2) for v in local],      # (i, j, k) 격자 인덱스
                "max_shift_mm": MAX_SHIFT_MM, "max_rot_deg": MAX_ROT_DEG}

    def matrix(self, params: dict) -> np.ndarray:
        return compose(self.auto, self.grid.rotation, self.pivot, params)

    def _plane(self, plane: str, index: int) -> tuple[np.ndarray, tuple[int, int]]:
        """단면의 화소 중심 환자좌표와 (행, 열) 크기. 단면 안(x, y)은 촘촘하게, z는 격자 간격 그대로."""
        nz, ny, nx = self.grid.shape
        f = self.factor
        sp = np.asarray(self.grid.spacing, float) * np.ones(3)
        o = self.grid.local_origin()
        fi = (np.arange(nx * f) + 0.5) / f - 0.5
        fj = (np.arange(ny * f) + 0.5) / f - 0.5
        kk = np.arange(nz, dtype=float)
        if plane == "ax":
            J, I = np.meshgrid(fj, fi, indexing="ij")
            K = np.full_like(I, float(np.clip(index, 0, nz - 1)))
        elif plane == "co":
            K, I = np.meshgrid(kk, fi, indexing="ij")
            J = np.full_like(I, float(np.clip(index, 0, ny - 1)))
        else:
            K, J = np.meshgrid(kk, fj, indexing="ij")
            I = np.full_like(J, float(np.clip(index, 0, nx - 1)))
        local = np.stack([o[0] + I.ravel() * sp[0], o[1] + J.ravel() * sp[1], o[2] + K.ravel() * sp[2]], axis=1)
        return local @ self.grid.rotation, I.shape

    def slices(self, params: dict, k: int, j: int, i: int) -> bytes:
        """BT CT 세 단면 + 같은 자리의 EBRT CT 세 단면 (int16 HU, ax·co·sa 순서)."""
        m = RigidMapping(self.matrix(params))
        to_i2 = lambda a: np.clip(np.round(a), -1024, 3071).astype("<i2")   # noqa: E731
        planes = [self._plane(p, idx)[0] for p, idx in (("ax", k), ("co", j), ("sa", i))]
        out = [to_i2(self.bt.sample(pts)) for pts in planes]
        out += [to_i2(self.ebrt.sample(m.map_points(pts))) for pts in planes]
        return b"".join(a.tobytes() for a in out)


def build_review(ws: Workspace, params: dict, reviewer: str, comment: str, when: str, qa: dict) -> dict:
    m = ws.matrix(params)
    return {"status": "manual", "params": params, "pivot_mm": [round(float(v), 2) for v in ws.pivot],
            "auto_matrix": [[float(x) for x in row] for row in ws.auto],
            "matrix": [[float(x) for x in row] for row in m],
            "qa": qa, "reviewer": reviewer, "comment": comment, "time": when, "inputs": ws.inputs}
