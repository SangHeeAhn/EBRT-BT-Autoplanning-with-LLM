"""Voxel accumulation — auxiliary path (reference / uncertainty information).

For every structure voxel of the BT CT, build
    total EQD2 = EBRT EQD2 (mapped by registration) + completed BT fraction EQD2 + current plan EQD2 x remaining fractions
and read D90/D98/D2cm3 from that distribution.

Not used for the constraint verdict (the EMBRACE constraints were built assuming simple summation of DVH metrics).
It is attached next to the guard report for reference, and used only when steering the optimizer with per-voxel OAR upper bounds.

Registration uncertainty: a range is built from the min/max EBRT dose at 6 points ±sigma_mm away from each
voxel. It shows how much the metrics fluctuate when the DIR error is of that size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brachyplan.dose.dvh import DVH
from brachyplan.optim.objectives import OptimizationProblem

from .config import Config
from .course import Course
from .ebrt import EbrtPlan
from .eqd2 import eqd2_single, physical_per_fraction
from .mapping import SpatialMapping


@dataclass
class VoxelBackground:
    """EQD2 already accumulated in the structure voxels before this fraction's dose is added."""

    ebrt: dict[str, np.ndarray]
    ebrt_lo: dict[str, np.ndarray]
    ebrt_hi: dict[str, np.ndarray]
    previous: dict[str, np.ndarray]            # sum of EQD2 of the completed fractions mapped to voxels
    previous_fractions: list[int]              # numbers of the fractions mapped to voxels
    coverage: dict[str, float]                 # fraction of voxels that fall inside the EBRT dose grid
    mapping_text: str = ""
    sigma_mm: float = 0.0
    notes: list[str] = field(default_factory=list)


def build_background(
    ctx,
    ebrt_plan: EbrtPlan,
    mapping: SpatialMapping,
    cfg: Config,
    previous: list[tuple[int, object, np.ndarray, SpatialMapping]] | None = None,
) -> VoxelBackground:
    """Map the EBRT and completed-fraction doses onto the structure voxels of ctx (this BT fraction).

    previous: (fraction number, that fraction's PlanContext, dwell times, mapping from this CT -> that CT)
    """
    acc = cfg.section("accumulation")
    sigma = float(acc.get("uncertainty_sigma_mm", 0.0) or 0.0)
    eqd2_first = acc.get("warp_order", "physical_then_eqd2") == "eqd2_then_warp"
    eqd2_vols: dict[float, object] = {}

    def ebrt_at(q, ab):
        if not eqd2_first:
            return ebrt_plan.eqd2_at(q, ab)
        if ab not in eqd2_vols:
            eqd2_vols[ab] = ebrt_plan.eqd2_volume(ab)
        return eqd2_vols[ab].sample(q)

    offsets = [np.zeros(3)]
    if sigma > 0:
        for ax in range(3):
            for s in (-sigma, sigma):
                o = np.zeros(3)
                o[ax] = s
                offsets.append(o)

    bg = VoxelBackground({}, {}, {}, {}, [], {}, mapping.describe(), sigma)
    for name, idx in ctx.voxel_index.items():
        pts = ctx.grid.points_at(idx)
        ab = cfg.alpha_beta_of(name)
        q = mapping.map_points(pts)
        samples = np.stack([ebrt_at(q + o, ab) for o in offsets])
        bg.ebrt[name] = samples[0]
        bg.ebrt_lo[name] = samples.min(axis=0)
        bg.ebrt_hi[name] = samples.max(axis=0)
        bg.coverage[name] = ebrt_plan.phases[0].dose.covers(q)
        if bg.coverage[name] < 0.99:
            bg.notes.append(f"{name}: 복셀의 {100 * (1 - bg.coverage[name]):.0f}%가 EBRT 선량 "
                            f"격자 밖입니다 (정합 또는 좌표계 확인 필요)")
        bg.previous[name] = np.zeros(len(idx))

    for index, pctx, pt, pmap in (previous or []):
        t_by_dwell = np.asarray(pt, dtype=float)
        dwells = [type(d)(position=d.position, time_s=float(ti), axis=d.axis, channel=d.channel)
                  for d, ti in zip(pctx.plan.dwells, t_by_dwell)]
        for name, idx in ctx.voxel_index.items():
            q = pmap.map_points(ctx.grid.points_at(idx))
            dose = pctx.calc.dose_at_points(q, dwells, pctx.sk)
            bg.previous[name] += eqd2_single(dose, cfg.alpha_beta_of(name))
        bg.previous_fractions.append(int(index))
    return bg


def voxel_metrics(ctx, t: np.ndarray, bg: VoxelBackground, course: Course,
                  cfg: Config) -> dict:
    """Metrics of the voxel-accumulated EQD2 including the current plan. The uncertainty range (lo, hi) is given as well.

    Completed fractions that could not be mapped to voxels are added by DVH-metric summation and flagged in mode.
    """
    doses = ctx.structure_doses(np.asarray(t, dtype=float))
    vv = ctx.grid.voxel_volume_cm3
    by_dvh = [r for r in course.delivered if r.index not in bg.previous_fractions]
    out: dict[str, dict] = {}
    for c in cfg.constraints:
        name = c.structure
        if name not in doses or name not in bg.ebrt or c.metric == "point_Gy":
            continue
        cur = eqd2_single(doses[name], c.alpha_beta)
        n_vox = course.n_remaining
        extra = 0.0
        for rec in by_dvh:
            v = (rec.metrics.get(name) or {}).get(c.metric)
            if v is None:
                n_vox += 1                       # if the metric is missing, assume this fraction's value was repeated
            else:
                extra += float(eqd2_single(v, c.alpha_beta))
        row = out.setdefault(name, {})
        for tag, e in (("", bg.ebrt[name]), ("_lo", bg.ebrt_lo[name]), ("_hi", bg.ebrt_hi[name])):
            dvh = DVH(name, e + bg.previous[name] + n_vox * cur, vv)
            if c.metric == "D2cm3_Gy":
                val = dvh.D_cc(2.0)
            else:
                val = dvh.D_percent(float(c.metric[1:3]))
            row[c.metric + tag] = round(float(val) + extra, 3)
    return {
        "metrics_eqd2": out,
        "mode": "voxel" if not by_dvh else "voxel(EBRT·현재안) + DVH 합산(완료 fraction)",
        "mapping": bg.mapping_text,
        "uncertainty_sigma_mm": bg.sigma_mm,
        "notes": list(bg.notes),
    }


def voxel_dose_limits(ctx, bg: VoxelBackground, course: Course, cfg: Config,
                      use: str = "aim") -> dict[str, np.ndarray]:
    """Per-voxel upper bound on this fraction's physical dose for an OAR.

    When voxel i has already received an EQD2 of b_i, the dose that fills the total EQD2 upper bound over the remaining n fractions:
        b_i + n * EQD2(d_i) = upper bound
    Voxels in the EBRT high-dose region get a lower upper bound.
    """
    out: dict[str, np.ndarray] = {}
    for c in cfg.constraints:
        if c.kind != "max" or c.metric != "D2cm3_Gy" or c.structure not in bg.ebrt:
            continue
        total = c.aim if use == "aim" and c.aim is not None else c.limit
        if total is None:
            continue
        budget = total - bg.ebrt[c.structure] - bg.previous[c.structure]
        out[c.structure] = np.asarray(
            physical_per_fraction(budget, course.n_remaining, c.alpha_beta), dtype=float)
    return out


# ---------------------------------------------------------------------------
@dataclass
class VoxelAwareProblem(OptimizationProblem):
    """Optimization problem that takes the OAR upper bounds as per-voxel arrays.

    The form of the objective function is unchanged, so it is still convex. When the agent changes a structure's scalar
    dose_max, all per-voxel upper bounds move by the same ratio.
    """

    voxel_dose_max: dict[str, np.ndarray] = field(default_factory=dict)
    _voxel_ref: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        super().__post_init__()
        for name, arr in self.voxel_dose_max.items():
            o = self._obj_by_name.get(name)
            if o is None or o.dose_max is None:
                raise KeyError(f"voxel 상한을 줄 구조물 '{name}'에 dose_max 목표가 없습니다")
            if len(arr) != self.kernels[name].shape[1]:
                raise ValueError(f"'{name}' voxel 상한 길이가 kernel과 다릅니다")
            self._voxel_ref[name] = float(o.dose_max) if o.dose_max > 0 else 1.0

    def value_and_grad(self, t: np.ndarray) -> tuple[float, np.ndarray]:
        if not self.voxel_dose_max:
            return super().value_and_grad(t)
        # Structures with per-voxel upper bounds are computed here; the rest is left to the parent.
        saved = {}
        t = np.asarray(t, dtype=float)
        J_extra, g_extra = 0.0, np.zeros_like(t)
        for name, arr in self.voxel_dose_max.items():
            o = self._obj_by_name[name]
            saved[name] = o.weight_over
            if o.weight_over <= 0 or o.dose_max is None:
                continue
            K = self.kernels[name]
            lim = arr * (float(o.dose_max) / self._voxel_ref[name])
            over = np.maximum(0.0, K.T @ t - lim)
            J_extra += o.weight_over * float(np.mean(over ** 2))
            g_extra += K @ (2.0 * o.weight_over / K.shape[1] * over)
            o.weight_over = 0.0                 # so the parent does not double-count the scalar term
        try:
            J, g = super().value_and_grad(t)
        finally:
            for name, w in saved.items():
                self._obj_by_name[name].weight_over = w
        return J + J_extra, g + g_extra
