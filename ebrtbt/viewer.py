"""Volumes for the web viewer — builds the image, dose components and structure masks on one common grid.

Two views
  bt   : BT CT (or MR) coordinates. This fraction's dose, the EBRT EQD2 moved by registration,
         and the EQD2 of completed fractions that can be moved. The browser combines these into
             predicted total EQD2 = EBRT + completed BT + multiplier x EQD2(this fraction's dose)
         and draws it.
  ebrt : EBRT CT coordinates. EBRT physical dose and EQD2.

The grid follows the conventional axial orientation (screen left = patient right, up = anterior). When the BT
structures were drawn on tilted planes, it is aligned to those planes as well.

Numeric arrays are sent quantized to uint16 (value = integer x scale). They are for display only;
the metrics used for the verdict are computed by the guard at the original precision.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
from scipy.ndimage import map_coordinates

from brachyplan.dose.kernel import DoseGrid, compute_dose_grid, make_grid
from brachyplan.io.struct_to_mask import build_masks

from .accumulate import prescription_eqd2
from .case import Session, scan_dicom
from .eqd2 import eqd2_single

BT_DOSE_CAP = 60.0          # display cap for this fraction's physical dose [Gy] (hundreds of Gy near the source)
EQD2_CAP = 400.0
ORDER = ["HR_CTV", "IR_CTV", "GTV", "Bladder", "Rectum", "Sigmoid", "Bowel", "Urethra", "Anus"]
COLORS = {"HR_CTV": "#ff4d4d", "IR_CTV": "#ff9f1a", "GTV": "#c0392b", "Bladder": "#f4d03f",
          "Rectum": "#b9770e", "Sigmoid": "#2ecc71", "Bowel": "#1abc9c", "Urethra": "#af7ac5",
          "Anus": "#aab7b8", "BODY": "#5d6d7e"}
PALETTE = ["#5dade2", "#f1948a", "#82e0aa", "#f8c471", "#bb8fce", "#76d7c4", "#f0b27a", "#85929e"]


# ---------------------------------------------------------------------------
class ImageVolume:
    """CT/MR series. Supports slices of arbitrary (oblique) orientation."""

    def __init__(self, paths: list[str]):
        heads = []
        for p in paths:
            ds = pydicom.dcmread(p, stop_before_pixels=True)
            heads.append((ds, p))
        first = heads[0][0]
        iop = np.asarray(first.ImageOrientationPatient, dtype=float)
        self.row, self.col = iop[:3], iop[3:]
        self.normal = np.cross(self.row, self.col)
        heads.sort(key=lambda h: float(np.dot(np.asarray(h[0].ImagePositionPatient, float),
                                               self.normal)))
        self.origin = np.asarray(heads[0][0].ImagePositionPatient, dtype=float)
        self.pos = np.array([float(np.dot(np.asarray(h[0].ImagePositionPatient, float)
                                          - self.origin, self.normal)) for h in heads])
        px = np.asarray(first.PixelSpacing, dtype=float)          # [row spacing (y), column spacing (x)]
        self.dx, self.dy = float(px[1]), float(px[0])
        self.modality = str(first.Modality)
        vol = np.empty((len(heads), int(first.Rows), int(first.Columns)), dtype=np.float32)
        for k, (_, p) in enumerate(heads):
            ds = pydicom.dcmread(p)
            vol[k] = (ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1) or 1)
                      + float(getattr(ds, "RescaleIntercept", 0) or 0))
        self.array = vol
        self.fill = -1000.0 if self.modality == "CT" else 0.0

    def sample(self, points_mm: np.ndarray, chunk: int = 400_000) -> np.ndarray:
        out = np.empty(len(points_mm), dtype=np.float32)
        for s in range(0, len(points_mm), chunk):
            rel = points_mm[s:s + chunk] - self.origin
            i = rel @ self.row / self.dx
            j = rel @ self.col / self.dy
            w = rel @ self.normal
            k = np.interp(w, self.pos, np.arange(len(self.pos)), left=-1, right=-1) \
                if len(self.pos) > 1 else np.zeros_like(w)
            out[s:s + chunk] = map_coordinates(self.array, np.stack([k, j, i]), order=1,
                                               mode="constant", cval=self.fill)
        return out


def _quant(a: np.ndarray, cap: float) -> tuple[np.ndarray, float]:
    scale = cap / 65535.0
    return np.round(np.clip(a, 0.0, cap) / scale).astype("<u2"), scale


DISPLAY_MARGIN_MM = 40.0        # BT view: margin shown beyond the dose grid
IMAGE_PIXEL_MM = 1.0            # the image is resampled finer than the dose grid (in-plane only)
IMAGE_MAX_VOXELS = 20_000_000


def fine_factor(grid: DoseGrid) -> int:
    """In-plane scale factor for the image. One dose-grid cell is split into f x f pixels."""
    nz, ny, nx = grid.shape
    f = max(1, int(round(float(np.min(np.asarray(grid.spacing, float)[:2])) / IMAGE_PIXEL_MM)))
    while f > 1 and nz * ny * nx * f * f > IMAGE_MAX_VOXELS:
        f -= 1
    return f


def _fine_slabs(grid: DoseGrid, f: int, slab: int = 6):
    """Yield (k0, k1, grid indices kk/jj/ii, patient coordinates) per slice chunk. Pixel-center based."""
    nz, ny, nx = grid.shape
    sp = np.asarray(grid.spacing, float) * np.ones(3)
    o = grid.local_origin()
    i = (np.arange(nx * f) + 0.5) / f - 0.5
    j = (np.arange(ny * f) + 0.5) / f - 0.5
    for k0 in range(0, nz, slab):
        k = np.arange(k0, min(nz, k0 + slab), dtype=float)
        K, J, I = np.meshgrid(k, j, i, indexing="ij")
        local = np.stack([o[0] + I.ravel() * sp[0], o[1] + J.ravel() * sp[1], o[2] + K.ravel() * sp[2]], axis=1)
        yield k0, k0 + len(k), (K.ravel(), J.ravel(), I.ravel()), local @ grid.rotation


def _fine_volume(grid: DoseGrid, f: int, sample) -> np.ndarray:
    """Apply sample(indices, patient coordinates) -> values over the whole fine image grid."""
    nz, ny, nx = grid.shape
    out = np.empty((nz, ny * f, nx * f), dtype=np.float32)
    for k0, k1, idx, pts in _fine_slabs(grid, f):
        out[k0:k1] = np.asarray(sample(idx, pts)).reshape(k1 - k0, ny * f, nx * f)
    return out


def _image_block(vol: ImageVolume | None, grid: DoseGrid) -> tuple[np.ndarray | None, dict]:
    if vol is None:
        return None, {"present": False}
    f = fine_factor(grid)
    v = _fine_volume(grid, f, lambda idx, pts: vol.sample(pts))
    if vol.modality == "CT":
        arr = np.clip(np.round(v), -1024, 3071).astype("<i2")
        return arr, {"present": True, "modality": "CT", "window": [40, 400], "offset": 0, "factor": f}
    lo, hi = np.percentile(v[v > 0], [1, 99]) if np.any(v > 0) else (0.0, 1.0)
    arr = np.clip(np.round(v), 0, 32767).astype("<i2")
    return arr, {"present": True, "modality": vol.modality, "factor": f,
                 "window": [float((lo + hi) / 2), float(max(hi - lo, 1.0))], "offset": 0}


def _mask_block(rtstruct: str | None, grid: DoseGrid) -> tuple[np.ndarray, list[dict]]:
    bits = np.zeros(grid.shape, dtype="<u2")
    if not rtstruct:
        return bits, []
    masks = build_masks(rtstruct, grid)
    names = [n for n in ORDER if n in masks] + sorted(n for n in masks if n not in ORDER)
    names = [n for n in names if masks[n].any()][:16]
    info = []
    for b, n in enumerate(names):
        bits |= (masks[n].astype("<u2") << b)
        info.append({"name": n, "bit": b, "color": COLORS.get(n, PALETTE[b % len(PALETTE)]),
                     "volume_cm3": round(float(masks[n].sum()) * grid.voxel_volume_cm3, 1),
                     "known": n in ORDER})
    return bits, info


def _grid_meta(grid: DoseGrid) -> dict:
    return {"shape": list(grid.shape), "spacing": [float(v) for v in grid.spacing]}


def _conventional_rotation(normal: np.ndarray) -> np.ndarray:
    """Orthonormal basis in the plane with normal `normal`, with u = patient +x and v = roughly +y (posterior)."""
    w = np.asarray(normal, dtype=float)
    w = w / np.linalg.norm(w)
    if w[2] < 0:
        w = -w
    u = np.array([1.0, 0.0, 0.0]) - w[0] * w
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(w, u), w])


# ---------------------------------------------------------------------------
def display_rigid(session: Session):
    """Rigid transform (BT -> EBRT) to use for the overlay. (RigidMapping, source description) or (None, "").

    Deformable registration aligns only the structure contours (structure mode), so tissue between contours stretches without constraint,
    and moving the CT with that displacement makes the image look distorted. Use the rigid result when checking the registration by eye.
    """
    from .mapping import DisplacementFieldMapping, RigidMapping
    m = session.mapping
    if m is None:
        return None, ""
    if isinstance(m, RigidMapping):
        return m, "강체 정합"
    reg = session.registration or {}
    mat = ((reg.get("qa") or reg).get("rigid") or {}).get("matrix")
    if mat is not None:
        return RigidMapping(np.asarray(mat, dtype=float)), "강체 정합"
    if not isinstance(m, DisplacementFieldMapping):
        return None, ""
    # registrations saved earlier have no matrix: find the rigid transform that best fits the displacement field (Kabsch, large residuals excluded)
    nz, ny, nx = m.field.shape[:3]
    st = max(1, int(round((nz * ny * nx / 20000.0) ** (1 / 3))))
    K, J, I = np.meshgrid(np.arange(0, nz, st), np.arange(0, ny, st), np.arange(0, nx, st), indexing="ij")
    P = m.origin + np.stack([I.ravel(), J.ravel(), K.ravel()], axis=1) * m.spacing
    Q = P + m.field[K.ravel(), J.ravel(), I.ravel()].astype(float)
    keep = np.ones(len(P), dtype=bool)
    M = np.eye(4)
    for _ in range(4):
        p, q = P[keep], Q[keep]
        cp, cq = p.mean(axis=0), q.mean(axis=0)
        U, _s, Vt = np.linalg.svd((p - cp).T @ (q - cq))
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        M[:3, :3], M[:3, 3] = R, cq - R @ cp
        res = np.linalg.norm(P @ R.T + M[:3, 3] - Q, axis=1)
        keep = res <= np.percentile(res, 60)
    return RigidMapping(M.copy()), "강체 정합(변위장에서 추정)"


def bt_display_grid(session: Session, spacing_mm: float = 2.0,
                    margin_mm: float = DISPLAY_MARGIN_MM) -> DoseGrid:
    ctx = session.fraction.ctx
    g = ctx.grid
    nz, ny, nx = g.shape
    corners = g.points_at(np.array([k * ny * nx + j * nx + i
                                    for k in (0, nz - 1) for j in (0, ny - 1) for i in (0, nx - 1)]))
    return make_grid(corners, rotation=_conventional_rotation(ctx.frame.normal),
                     spacing_mm=spacing_mm, margin_mm=margin_mm)


def plan_dose(session: Session, grid: DoseGrid, t: np.ndarray) -> np.ndarray:
    """dwell time -> this fraction's physical dose [Gy] on the display grid."""
    ctx = session.fraction.ctx
    dwells = [type(d)(position=d.position, time_s=float(ti), axis=d.axis, channel=d.channel)
              for d, ti in zip(ctx.plan.dwells, np.asarray(t, dtype=float))]
    return compute_dose_grid(ctx.calc, grid, dwells, ctx.sk)


def quantize_bt_dose(dose: np.ndarray) -> tuple[np.ndarray, float]:
    return _quant(dose, BT_DOSE_CAP)


def build_bt_view(session: Session, spacing_mm: float = 2.0,
                  margin_mm: float = DISPLAY_MARGIN_MM) -> tuple[dict, dict[str, np.ndarray]]:
    """BT-coordinate view. Returns (meta, dict of arrays)."""
    fr, course = session.fraction, session.course
    ctx = fr.ctx
    grid = bt_display_grid(session, spacing_mm, margin_mm)
    pts = grid.points()
    files = scan_dicom(fr.folder, recursive=False)
    arrays: dict[str, np.ndarray] = {}

    imgs = files.get("CT") or files.get("MR")
    image, image_meta = _image_block(ImageVolume(imgs) if imgs else None, grid)
    if image is not None:
        arrays["image"] = image
    arrays["masks"], structures = _mask_block((files["RTSTRUCT"] or [None])[0], grid)

    layers: dict = {}
    notes: list[str] = []
    voxel_ebrt = session.ebrt_plan is not None and session.mapping is not None
    q = None
    if session.mapping is not None:
        q = np.vstack([session.mapping.map_points(pts[s:s + 400_000])
                       for s in range(0, len(pts), 400_000)])
    # for checking the registration: move the EBRT CT onto the BT grid with the same mapping (overlaid on the BT CT)
    fused_meta: dict = {"present": False}
    if q is not None and session.layout.ebrt_dir is not None:
        try:
            eimgs = scan_dicom(session.layout.ebrt_dir).get("CT") or []
            if eimgs:
                # the displacement field is smooth, so correspondences found on the dose grid are interpolated for the fine pixels
                evol, f = ImageVolume(eimgs), fine_factor(grid)
                qg = q.reshape(*grid.shape, 3)

                def warped(idx, _pts):
                    c = np.stack(idx)
                    qq = np.stack([map_coordinates(qg[..., a], c, order=1, mode="nearest")
                                   for a in range(3)], axis=1)
                    return evol.sample(qq)

                to_i2 = lambda a: np.clip(np.round(a), -1024, 3071).astype("<i2")   # noqa: E731
                rigid, rigid_src = display_rigid(session)
                deformed = to_i2(_fine_volume(grid, f, warped))
                fused_meta = {"present": True, "modality": "CT", "factor": f}
                is_rigid = str((session.registration or {}).get("mode", "")) in ("rigid", "identity", "manual")
                if rigid is not None and rigid is not session.mapping and not is_rigid:
                    # the default display is the rigidly moved EBRT CT. The deformably moved one is kept separately (the dose follows this one)
                    arrays["ebrt_image"] = to_i2(_fine_volume(grid, f, lambda idx, p: evol.sample(rigid.map_points(p))))
                    arrays["ebrt_image_def"] = deformed
                    fused_meta.update(source=rigid_src, deformable=True)
                else:
                    arrays["ebrt_image"] = deformed
                    fused_meta.update(source=("수동 정합(강체)" if (session.registration or {}).get("mode") == "manual" else "강체 정합") if is_rigid else session.mapping.describe(), deformable=False)
        except Exception as e:                     # the overlay is an auxiliary feature — proceed even if it fails
            notes.append(f"EBRT CT를 겹쳐 보기용으로 옮기지 못했습니다: {e}")
    if voxel_ebrt:
        for ab in (3, 10):
            arrays[f"ebrt{ab}"], sc = _quant(
                session.ebrt_plan.eqd2_at(q, float(ab)).reshape(grid.shape), EQD2_CAP)
            layers[f"ebrt{ab}"] = {"scale": sc}
        ebrt_source = f"EBRT 선량을 정합으로 옮김 — {session.mapping.describe()}"
    else:
        ebrt_source = "EBRT 처방 균일 가정 (선량 격자 또는 정합 없음)"
        notes.append("EBRT 선량을 voxel로 옮기지 못해 처방 균일값을 더해 표시합니다.")
    uniform = {str(ab): round(prescription_eqd2(course, float(ab)), 3) for ab in (3, 10)}

    mapped = {m[0] for m in session.previous_maps}
    all_prev = bool(course.delivered) and all(r.index in mapped for r in course.delivered)
    if all_prev:
        acc = {3: np.zeros(len(pts)), 10: np.zeros(len(pts))}
        for _, pctx, pt, pmap in session.previous_maps:
            dwells = [type(d)(position=d.position, time_s=float(ti), axis=d.axis, channel=d.channel)
                      for d, ti in zip(pctx.plan.dwells, np.asarray(pt, dtype=float))]
            for s in range(0, len(pts), 400_000):
                d = pctx.calc.dose_at_points(pmap.map_points(pts[s:s + 400_000]), dwells, pctx.sk)
                for ab in (3, 10):
                    acc[ab][s:s + 400_000] += eqd2_single(d, float(ab))
        for ab in (3, 10):
            arrays[f"prev{ab}"], sc = _quant(acc[ab].reshape(grid.shape), EQD2_CAP)
            layers[f"prev{ab}"] = {"scale": sc}
        multiplier = course.n_remaining
        total_text = (f"EBRT + 완료 BT {course.n_delivered} fx(정합으로 옮김) + "
                      f"이번 계획 x {multiplier} fx")
    else:
        multiplier = course.planned_fractions
        total_text = f"EBRT + 이번 계획 x {multiplier} fx"
        if course.delivered:
            notes.append("완료 fraction 선량을 voxel로 옮기지 못해, 지도에서는 이번 계획이 전체 "
                         "BT 횟수만큼 반복된 것으로 그립니다. 판정 수치는 가드 표를 따릅니다.")

    local = (np.array([d.position for d in ctx.plan.dwells]) @ grid.rotation.T
             - grid.local_origin()) / grid.spacing
    meta = {
        "view": "bt", **_grid_meta(grid), "margin_mm": float(margin_mm),
        "image": image_meta, "ebrt_image": fused_meta,
        "structures": structures, "layers": layers, "dose_scale": BT_DOSE_CAP / 65535.0, "dose_cap": BT_DOSE_CAP,
        "ebrt_uniform_eqd2": uniform, "ebrt_voxel": voxel_ebrt, "ebrt_source": ebrt_source,
        "multiplier": multiplier, "total_text": total_text, "notes": notes,
        "dwells": [{"i": round(float(p[0]), 2), "j": round(float(p[1]), 2),
                    "k": round(float(p[2]), 2), "channel": int(d.channel)}
                   for p, d in zip(local, ctx.plan.dwells)],
        "tilt_deg": round(float(ctx.frame.tilt_deg), 2),
    }
    return meta, arrays


def build_ebrt_view(session: Session, spacing_mm: float = 2.5,
                    max_voxels: int = 2_500_000) -> tuple[dict, dict[str, np.ndarray]] | None:
    """EBRT-coordinate view. None if there is no EBRT dose."""
    if session.ebrt_plan is None or session.layout.ebrt_dir is None:
        return None
    plan = session.ebrt_plan
    ref = plan.phases[0].dose
    total = sum(ph.dose.array for ph in plan.phases
                if ph.dose.array.shape == ref.array.shape) if len(plan.phases) > 1 else ref.array
    idx = np.argwhere(total > 0.1 * float(total.max()))
    lo = ref.origin + idx.min(axis=0)[::-1] * ref.spacing
    hi = ref.origin + idx.max(axis=0)[::-1] * ref.spacing
    sp = float(spacing_mm)
    while np.prod(np.ceil((hi - lo + 50.0) / sp) + 1) > max_voxels:
        sp *= 1.25
    grid = make_grid(np.stack([lo, hi]), rotation=np.eye(3), spacing_mm=sp, margin_mm=25.0)
    pts = grid.points()
    files = scan_dicom(session.layout.ebrt_dir)
    arrays: dict[str, np.ndarray] = {}
    imgs = files.get("CT") or files.get("MR")
    image, image_meta = _image_block(ImageVolume(imgs) if imgs else None, grid)
    if image is not None:
        arrays["image"] = image
    arrays["masks"], structures = _mask_block((files["RTSTRUCT"] or [None])[0], grid)

    layers = {}
    phys = plan.physical_at(pts).reshape(grid.shape)
    cap = max(float(phys.max()) * 1.05, 1.0)
    arrays["physical"], sc = _quant(phys, cap)
    layers["physical"] = {"scale": sc}
    for ab in (3, 10):
        arrays[f"eqd{ab}"], sc = _quant(plan.eqd2_at(pts, float(ab)).reshape(grid.shape), EQD2_CAP)
        layers[f"eqd{ab}"] = {"scale": sc}
    meta = {"view": "ebrt", **_grid_meta(grid), "image": image_meta, "structures": structures,
            "layers": layers, "max_physical_gy": round(float(phys.max()), 2),
            "phases": plan.summary(), "notes": []}
    return meta, arrays


def save_view(folder: Path, name: str, meta: dict, arrays: dict[str, np.ndarray]) -> None:
    import json
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{name}.npz", **arrays)
    (folder / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_view(folder: Path, name: str) -> tuple[dict, dict[str, np.ndarray]] | None:
    import json
    if not (folder / f"{name}.npz").is_file() or not (folder / f"{name}.json").is_file():
        return None
    meta = json.loads((folder / f"{name}.json").read_text("utf-8"))
    with np.load(folder / f"{name}.npz") as z:
        return meta, {k: z[k] for k in z.files}
