"""Review material before selection — comparison of dose distribution, DVH and dwell times of the clinical plan and the scenarios.

Builds the review.json read by the "Dose/DVH review" tab of the web UI. All numbers are
values computed by the TG-43 engine; the UI only draws them.

Contents
  * Slice dose: only slices around the target on the contour planes (grid z axis). Converted to % of the
    prescription dose, compressed to uint8 (0-255 ↔ 0-DOSE_PCT_MAX %), base64. The difference map is drawn
    in the UI by subtracting the two arrays.
  * Structure masks: the same slices bit-packed, base64. Contours are extracted in the UI.
  * DVH curves: per-structure cumulative volume (%) vs dose (Gy). Clinical + scenarios.
  * dwell: channel, grid coordinates (voxel units), clinical times. Scenario times are in scenarios.
"""

from __future__ import annotations

import base64
import json

import numpy as np

from ..optim.pipeline import DEFAULT_TARGETS, PlanContext

DOSE_PCT_MAX = 400.0        # %Rx corresponding to uint8 255 (resolution about 1.6 %)
SLICE_MARGIN_MM = 10.0      # thickness included above and below the target
DVH_POINTS = 200


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _slice_range(ctx: PlanContext) -> tuple[int, int]:
    nz = ctx.grid.shape[0]
    zs = [np.flatnonzero(ctx.masks[n].any(axis=(1, 2)))
          for n in DEFAULT_TARGETS if n in ctx.masks]
    zs = [z for z in zs if len(z)]
    if not zs:
        return 0, nz
    lo = min(int(z.min()) for z in zs)
    hi = max(int(z.max()) for z in zs)
    pad = int(round(SLICE_MARGIN_MM / float(ctx.grid.spacing[2])))
    return max(0, lo - pad), min(nz, hi + pad + 1)


def _dose_slices(D: np.ndarray, rx: float, z0: int, z1: int) -> list[str]:
    pct = np.clip(D[z0:z1] / rx * 100.0, 0.0, DOSE_PCT_MAX)
    u8 = np.round(pct / DOSE_PCT_MAX * 255.0).astype(np.uint8)
    return [_b64(u8[k]) for k in range(u8.shape[0])]


def _mask_slices(m: np.ndarray, z0: int, z1: int) -> list[str]:
    return [_b64(np.packbits(m[k].ravel())) for k in range(z0, z1)]


def dvh_curve(dose: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Cumulative DVH: volume fraction [%] receiving at least bins[i]."""
    if dose.size == 0:
        return np.zeros_like(bins)
    srt = np.sort(dose)
    n = srt.size
    idx = np.searchsorted(srt, bins, side="left")
    return (n - idx) / n * 100.0


def _view(ctx: PlanContext, z0: int, z1: int) -> dict:
    """Display convention — patient orientation (anterior up, patient left on screen right) and cropping around the structures.

    The in-plane grid axes (u, v) come from SVD of the contour planes, so their order and sign relative to the
    patient axes are arbitrary. The axis closest to patient x (left-right) becomes the screen horizontal, the one closest
    to y (anterior-posterior) the screen vertical, and they are flipped so that +x → right and +y (posterior) → down.
    """
    R = ctx.grid.rotation
    u, v = R[0], R[1]                     # patient-coordinate directions of the grid x and y axes
    if abs(u[0]) >= abs(v[0]):
        col, row = ("x", u), ("y", v)
    else:
        col, row = ("y", v), ("x", u)
    col_axis, col_vec = col
    row_axis, row_vec = row
    nz, ny, nx = ctx.grid.shape
    any_mask = np.zeros((ny, nx), bool)
    for m in ctx.masks.values():
        any_mask |= m[z0:z1].any(axis=0)
    ys, xs = np.nonzero(any_mask)
    pad = 4
    if len(xs):
        x0, x1 = max(0, int(xs.min()) - pad), min(nx, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(ny, int(ys.max()) + pad + 1)
    else:
        x0, x1, y0, y1 = 0, nx, 0, ny
    return {"col": col_axis, "col_flip": bool(col_vec[0] < 0),
            "row": row_axis, "row_flip": bool(row_vec[1] < 0),
            "x0": x0, "x1": x1, "y0": y0, "y1": y1}


def build_review(ctx: PlanContext, scenarios: list, clinical_t: np.ndarray) -> dict:
    """Contents of review.json. scenarios is a list of Scenario (key, name, t)."""
    rx = float(ctx.prescription_gy)
    z0, z1 = _slice_range(ctx)
    nz, ny, nx = ctx.grid.shape
    dx, dy, dz = (float(v) for v in ctx.grid.spacing)

    plans = [("clinical", "임상", np.asarray(clinical_t, float))] + \
            [(s.key, s.name, np.asarray(s.t, float)) for s in scenarios]

    # DVH axis: 0 to 3 x prescription (OARs all end below that)
    bins = np.linspace(0.0, 3.0 * rx, DVH_POINTS)
    dvh: dict[str, dict[str, list[float]]] = {n: {} for n in ctx.kernels}
    out_plans = {}
    for key, name, t in plans:
        D = ctx.dose_grid_from_t(t)
        out_plans[key] = {"name": name, "dwell_times_s": [float(x) for x in t],
                          "slices": _dose_slices(D, rx, z0, z1),
                          "dmax_pct": float(D.max() / rx * 100.0)}
        doses = ctx.structure_doses(t)
        for n, d in doses.items():
            dvh[n][key] = [round(float(v), 2) for v in dvh_curve(d, bins)]

    # dwell grid coordinates (voxel units, float)
    o = ctx.grid.local_origin()
    loc = ctx.grid.to_local(np.array([d.position for d in ctx.plan.dwells]))
    dwells = []
    for d, p in zip(ctx.plan.dwells, loc):
        dwells.append({"channel": int(d.channel),
                       "x": float((p[0] - o[0]) / dx), "y": float((p[1] - o[1]) / dy),
                       "z": float((p[2] - o[2]) / dz)})

    masks = {n: _mask_slices(m, z0, z1) for n, m in ctx.masks.items()
             if m[z0:z1].any()}
    return {
        "view": _view(ctx, z0, z1),
        "prescription_gy": rx, "dose_pct_max": DOSE_PCT_MAX,
        "grid": {"nx": nx, "ny": ny, "nz": nz, "dx": dx, "dy": dy, "dz": dz,
                 "z0": z0, "z1": z1, "tilt_deg": float(getattr(ctx.frame, "tilt_deg", 0.0))},
        "structures": list(masks), "targets": [n for n in DEFAULT_TARGETS if n in masks],
        "masks": masks,
        "plans": out_plans, "plan_order": [k for k, _, _ in plans],
        "dvh": {"bins_gy": [round(float(b), 3) for b in bins], "curves": dvh},
        "dwells": dwells,
        "channels": sorted({int(d.channel) for d in ctx.plan.dwells}),
    }


def save_review(review: dict, path: str) -> int:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(review, fh, ensure_ascii=False, separators=(",", ":"))
    import os
    return os.path.getsize(path)
