"""Registration review and manual registration.

Visually check the automatic registration (BT CT -> EBRT CT) and, if needed, add a rigid translation/rotation by hand and save it.

* Manual registration is **rigid**. The translation/rotation T given on screen is added to the automatic rigid result M_auto.
  Moving the EBRT image by T on screen (BT coordinates) means that the EBRT point M_auto · T⁻¹ · p lands on BT point p.
      M_manual = M_auto · T⁻¹
  T is defined in the display grid's coordinate system (horizontal, vertical and slice directions of the screen), about the pivot (centre of the source positions).
* Saving writes to `output/<case>/registration/fx<k>_manual.json`, and `open_session` uses it instead of the automatic registration
  (the same for the web UI, console runs and model comparison). Even if deformable registration is selected, only rigid is used when a manual registration exists.
* "Approve" only records that the automatic result is used as is (the calculation does not change).
* If the CT files change (name or size), the saved manual registration is not used.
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
    """Fingerprint of the image files (name and size) used for registration. Identifies which CT pair a manual registration belongs to."""
    inputs = [[(Path(p).name, Path(p).stat().st_size) for p in sorted(f.get(m) or [])]
              for f in (fixed_files, moving_files) for m in ("CT",)]
    return hashlib.sha1(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def load_review(work: Path, fx: int) -> dict | None:
    try:
        return json.loads(manual_path(work, fx).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def clean_params(params: dict | None) -> dict:
    """Validate the translation [mm] and rotation [deg] values coming from the UI."""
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
    """R = Rz · Ry · Rx (degrees). x = horizontal axis (left-right), y = vertical axis (anterior-posterior), z = slice direction."""
    ax, ay, az = np.deg2rad(r_deg)
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def compose(auto: np.ndarray, grid_rotation: np.ndarray, pivot_mm: np.ndarray, params: dict) -> np.ndarray:
    """4x4 matrix adding the on-screen translation/rotation to the automatic rigid matrix (BT patient coordinates -> EBRT patient coordinates)."""
    G = np.asarray(grid_rotation, dtype=float)           # rows = patient-coordinate directions of the screen axes (local = G · patient)
    R = G.T @ _rot(params["r"]) @ G                       # rotation in patient coordinates
    d = G.T @ np.asarray(params["t"], dtype=float)        # translation in patient coordinates
    c = np.asarray(pivot_mm, dtype=float)
    T = np.eye(4)                                         # p' = R (p - c) + c + d
    T[:3, :3], T[:3, 3] = R, c + d - R @ c
    return np.asarray(auto, dtype=float) @ np.linalg.inv(T)


def auto_rigid(session) -> np.ndarray | None:
    """Rigid matrix of the automatic registration. Returns the automatic value even in a session where a manual registration is applied."""
    reg = session.registration or {}
    mat = (reg.get("auto") or {}).get("matrix")
    if mat is not None:
        return np.asarray(mat, dtype=float)
    from .viewer import display_rigid
    rigid, _ = display_rigid(session)
    return None if rigid is None else np.asarray(rigid.matrix, dtype=float)


def pivot_of(session) -> np.ndarray:
    """Point the rotation axes pass through: centre of the source positions (middle of the applicator)."""
    return np.mean([d.position for d in session.fraction.ctx.plan.dwells], axis=0)


def apply_manual(registration: dict, review: dict) -> dict:
    """Switch the session's registration summary to the manual registration. The automatic result is kept under 'auto'."""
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
    """Used by open_session. If a saved manual registration exists, returns (RigidMapping, updated registration summary, caution text)."""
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
    """For the registration review screen: keeps the BT CT and EBRT CT in memory and resamples only the requested planes on demand."""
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
                "pivot_index": [round(float(v), 2) for v in local],      # (i, j, k) grid index
                "max_shift_mm": MAX_SHIFT_MM, "max_rot_deg": MAX_ROT_DEG}

    def matrix(self, params: dict) -> np.ndarray:
        return compose(self.auto, self.grid.rotation, self.pivot, params)

    def _plane(self, plane: str, index: int) -> tuple[np.ndarray, tuple[int, int]]:
        """Patient coordinates of the pixel centres of a plane and its (rows, cols) size. Dense in-plane (x, y); z keeps the grid spacing."""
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
        """Three BT CT planes + the three EBRT CT planes at the same location (int16 HU, in ax·co·sa order)."""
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
