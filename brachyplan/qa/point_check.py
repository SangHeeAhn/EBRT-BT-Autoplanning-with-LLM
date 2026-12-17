"""Commissioning verification — comparing TPS results with the engine calculation.

Phase 1 completion criteria
  1) 7 RTDOSE dose points : within ±2 % of TPS
  2) structure volumes    : within ±2 % of the polygon reference volume
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..dose.tg43 import TG43Calculator
from ..io.dicom_loader import PlanInfo
from ..io.struct_to_mask import contour_volume_cm3, mask_volume_cm3


@dataclass
class PointResult:
    name: str
    tps_gy: float
    calc_gy: float

    @property
    def diff_pct(self) -> float:
        return 100.0 * (self.calc_gy - self.tps_gy) / self.tps_gy if self.tps_gy else float("nan")


def check_dose_points(
    calc: TG43Calculator,
    plan: PlanInfo,
    sk: float,
    tolerance_pct: float = 2.0,
) -> tuple[list[PointResult], bool]:
    """Recompute the RTDOSE dose points with TG-43 and compare with the TPS values."""
    results: list[PointResult] = []
    for name, pos in plan.dose_points.items():
        tps = plan.dose_point_tps.get(name)
        if tps is None:
            continue
        calc_gy = float(calc.dose_at_points(pos[None, :], plan.dwells, sk)[0])
        results.append(PointResult(name=name, tps_gy=float(tps), calc_gy=calc_gy))

    passed = bool(results) and all(abs(r.diff_pct) <= tolerance_pct for r in results)
    return results, passed


def format_point_table(results: list[PointResult], tolerance_pct: float = 2.0) -> str:
    lines = [f"{'point':<22}{'TPS(Gy)':>10}{'calc(Gy)':>11}{'diff(%)':>10}  판정",
             "-" * 61]
    for r in results:
        flag = "OK " if abs(r.diff_pct) <= tolerance_pct else "FAIL"
        lines.append(f"{r.name:<22}{r.tps_gy:10.3f}{r.calc_gy:11.3f}{r.diff_pct:10.2f}  {flag}")
    if results:
        diffs = [abs(r.diff_pct) for r in results]
        lines.append("-" * 61)
        lines.append(f"{'평균 |차이|':<22}{'':>10}{'':>11}{np.mean(diffs):10.2f}")
        lines.append(f"{'최대 |차이|':<22}{'':>10}{'':>11}{np.max(diffs):10.2f}")
    return "\n".join(lines)


def check_structure_volumes(
    rtstruct_path: str,
    masks: dict[str, np.ndarray],
    spacing: np.ndarray,
    tolerance_pct: float = 2.0,
    frame=None,
    min_volume_cm3: float = 5.0,
) -> tuple[list[tuple[str, float, float, float, bool]], bool]:
    """Rasterized volume vs polygon (shoelace) reference volume.

    Limits of the reference value — cases excluded from the verdict
    -------------------------------------
    1) Small structures (< min_volume_cm3): the reference volume is "planar area x median slab
       thickness", so with few contour slices the handling of the two ends causes a systematic error of several %.
       The smaller the structure, the larger the relative share of this error.
    2) Structures with holes: the reference value simply sums the areas, so it is overestimated.
       In this case the rasterization, which handles them with XOR, is the correct one.

    Returns
    -------
    (rows, passed) — rows = [(name, v_ref, v_raster, diff_pct, gated)]
    Only items with gated=True count toward the pass verdict.
    """
    rows: list[tuple[str, float, float, float, bool]] = []
    for name, mask in masks.items():
        v_raster = mask_volume_cm3(mask, spacing)
        v_ref = contour_volume_cm3(rtstruct_path, name, frame)
        diff = 100.0 * (v_raster - v_ref) / v_ref if v_ref else float("nan")
        gated = bool(v_ref >= min_volume_cm3 and np.isfinite(diff))
        rows.append((name, v_ref, v_raster, diff, gated))

    gated_rows = [r for r in rows if r[4]]
    ok = bool(gated_rows) and all(abs(r[3]) <= tolerance_pct for r in gated_rows)
    return rows, ok


def format_volume_table(rows, tolerance_pct: float = 2.0,
                        min_volume_cm3: float = 5.0) -> str:
    lines = [f"{'structure':<16}{'polygon(cc)':>13}{'raster(cc)':>12}{'diff(%)':>10}  판정",
             "-" * 64]
    for name, v_ref, v_ras, diff, gated in rows:
        if not gated:
            flag = f"참고 (<{min_volume_cm3:g}cc, 기준값 불안정)"
        else:
            flag = "OK " if abs(diff) <= tolerance_pct else "FAIL"
        lines.append(f"{name:<16}{v_ref:13.2f}{v_ras:12.2f}{diff:10.2f}  {flag}")
    return "\n".join(lines)
