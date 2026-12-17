"""Phase 2 pipeline — from case loading to building the optimization problem.

Preparation code shared by run_phase2.py and the Phase 3 LLM agent.
The agent loop reuses the `PlanContext` built by this module over and over
(the kernel needs to be computed only once, so iterations are very fast).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..dose.dvh import evaluate_plan
from ..dose.kernel import DoseGrid, compute_kernel, make_grid
from ..dose.source_data import SourceData
from ..dose.tg43 import TG43Calculator
from ..io.dicom_loader import PlanInfo, find_files, load_plan
from ..io.struct_to_mask import ContourFrame, build_masks, contour_frame
from .objectives import OptimizationProblem, StructureObjective

DEFAULT_TARGETS = ("GTV", "HR_CTV", "IR_CTV")


@dataclass
class PlanContext:
    """Everything that needs to be prepared only once per case."""

    plan: PlanInfo
    calc: TG43Calculator
    grid: DoseGrid
    frame: ContourFrame
    masks: dict[str, np.ndarray]
    sk: float
    prescription_gy: float
    kernels: dict[str, np.ndarray] = field(default_factory=dict)  # per structure (n_dwell, n_vox)
    voxel_index: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def clinical_t(self) -> np.ndarray:
        """Clinical dwell times [s] recorded in the RTPLAN."""
        return np.array([d.time_s for d in self.plan.dwells], dtype=float)

    @property
    def channel_of(self) -> np.ndarray:
        return np.array([d.channel for d in self.plan.dwells], dtype=int)

    # ------------------------------------------------------------------
    def dose_grid_from_t(self, t: np.ndarray) -> np.ndarray:
        """dwell time -> full 3D dose [Gy]. (for evaluation/reporting, slow)"""
        from ..dose.kernel import compute_dose_grid
        dwells = []
        for d, ti in zip(self.plan.dwells, np.asarray(t, dtype=float)):
            dwells.append(type(d)(position=d.position, time_s=float(ti),
                                  axis=d.axis, channel=d.channel))
        return compute_dose_grid(self.calc, self.grid, dwells, self.sk)

    def structure_doses(self, t: np.ndarray) -> dict[str, np.ndarray]:
        """dwell time -> per-structure voxel dose [Gy]. (for the optimization loop, fast)"""
        t = np.asarray(t, dtype=float)
        return {name: K.T @ t for name, K in self.kernels.items()}

    def evaluate(self, t: np.ndarray) -> dict[str, dict[str, float]]:
        """Kernel-based DVH metrics — instant, without recomputing the full grid."""
        from ..dose.dvh import DVH
        vv = self.grid.voxel_volume_cm3
        doses = self.structure_doses(t)
        out: dict[str, dict[str, float]] = {}
        for name, d in doses.items():
            if len(d) == 0:
                continue
            dvh = DVH(name, d, vv)
            row = {"volume_cm3": dvh.volume_cm3, "Dmean_Gy": dvh.mean}
            if name in DEFAULT_TARGETS:
                row["D50_Gy"] = dvh.D_percent(50)          # reporting item of protocol Table 10.3
                row["D90_Gy"] = dvh.D_percent(90)
                row["D98_Gy"] = dvh.D_percent(98)
                row["V100_pct"] = dvh.V_percent_of(self.prescription_gy, 100)
                row["V150_pct"] = dvh.V_percent_of(self.prescription_gy, 150)
                row["V200_pct"] = dvh.V_percent_of(self.prescription_gy, 200)
            else:
                row["D2cm3_Gy"] = dvh.D_cc(2.0)
                row["D01cm3_Gy"] = dvh.D_cc(0.1)
                row["D1cm3_Gy"] = dvh.D_cc(1.0)            # plan work sheet item
                row["D5cm3_Gy"] = dvh.D_cc(5.0)
            out[name] = row
        return out


# ---------------------------------------------------------------------------
def load_context(
    case_dir: str,
    source_name: str = "ir192_mHDR_v2_clrp",
    spacing_mm: float = 2.0,
    margin_mm: float = 15.0,
    decay_to: str | None = None,
    roi_names: list[str] | None = None,
) -> PlanContext:
    """Read a case and prepare everything needed for optimization."""
    files = find_files(case_dir)
    if not files["RTSTRUCT"] or not files["RTPLAN"]:
        raise FileNotFoundError(f"RTSTRUCT/RTPLAN이 없습니다: {case_dir}")
    rs_path = files["RTSTRUCT"][0]
    rd_path = files["RTDOSE"][0] if files["RTDOSE"] else None

    plan = load_plan(files["RTPLAN"][0], rd_path)
    calc = TG43Calculator(SourceData.load(source_name))
    calc_date = datetime.strptime(decay_to, "%Y%m%d") if decay_to else None
    sk = plan.sk_at(calc_date)

    frame = contour_frame(rs_path)

    import pydicom
    from ..io.struct_to_mask import canonical_roi_name
    rs = pydicom.dcmread(rs_path)
    # if roi_names is given, the grid extent is set from those structures only (excluding large structures such as BODY)
    wanted = None if roi_names is None else {canonical_roi_name(n) for n in roi_names}
    name_of = {int(s.ROINumber): canonical_roi_name(s.ROIName)
               for s in rs.StructureSetROISequence}
    pts = [np.asarray(c.ContourData, float).reshape(-1, 3)
           for roi in rs.get("ROIContourSequence", [])
           if wanted is None or name_of.get(int(roi.ReferencedROINumber)) in wanted
           for c in roi.get("ContourSequence", [])]
    pts.append(np.array([d.position for d in plan.dwells]))
    grid = make_grid(np.vstack(pts), rotation=frame.rotation,
                     spacing_mm=spacing_mm, margin_mm=margin_mm)

    masks = build_masks(rs_path, grid, roi_names)

    return PlanContext(
        plan=plan, calc=calc, grid=grid, frame=frame, masks=masks, sk=sk,
        prescription_gy=plan.fraction_dose_gy or 5.0,
    )


def build_kernels(ctx: PlanContext, names: list[str] | None = None) -> None:
    """Compute the per-structure influence matrix A [Gy/s] and fill it into ctx.

    A large voxel count uses a lot of memory (n_dwell x n_vox x 8 bytes).
    On a 2 mm grid this case is 19 x ~90k = about 14 MB.

    Structures already built are **not recomputed.** This is so that kernel
    computation is not duplicated even when make_problem() is called repeatedly.
    """
    for name in (names or list(ctx.masks)):
        if name in ctx.kernels:          # already present — do not recompute
            continue
        mask = ctx.masks[name]
        idx = np.flatnonzero(mask.ravel())
        if len(idx) == 0:
            continue
        # Extract only the needed voxels without building the full grid coordinates.
        # (the voxels of interest are under 10% of the total)
        pts = ctx.grid.points_at(idx)
        ctx.kernels[name] = compute_kernel(ctx.calc, pts, ctx.plan.dwells, ctx.sk)
        ctx.voxel_index[name] = idx


def kernel_memory_mb(ctx: PlanContext) -> float:
    return sum(K.nbytes for K in ctx.kernels.values()) / 1e6


# ---------------------------------------------------------------------------
def clinical_oar_limits(ctx: PlanContext, t: np.ndarray | None = None,
                        metric: str = "D2cm3_Gy") -> dict[str, float]:
    """Use the clinical plan's OAR metric values directly as the goal upper bounds.

    A way to avoid writing in specific EMBRACE-II numbers arbitrarily.
    It also matches exactly the Phase 2 completion criterion of "equal to or better than the clinical plan".
    """
    t = ctx.clinical_t if t is None else t
    table = ctx.evaluate(t)
    return {name: row[metric] for name, row in table.items()
            if name not in DEFAULT_TARGETS and metric in row}


def iso_target_match(
    ctx: PlanContext,
    problem: OptimizationProblem,
    target: str,
    target_d90_gy: float,
    oar_names: list[str],
    w_lo: float = 1.0,
    w_hi: float = 1e5,
    tol_gy: float = 0.005,
    max_iter: int = 40,
) -> tuple[np.ndarray, float, int]:
    """Iso-target search for comparing OARs **after matching** target D90 to a given value.

    Why this is needed
    -----------
    "Is the optimized plan's D90 higher than the clinical one" is not a fair comparison. The clinical plan
    gave a D90 (5.57 Gy) above the prescription (5 Gy) as the result of paying that much
    OAR dose. It amounts to comparing different points on the Pareto curve.

    The standard comparison is to **match target coverage and then look at the OARs**.
    Raising the OAR weight decreases D90 monotonically, so D90 can be matched by bisection.

    Returns
    -------
    (t, oar_weight used, number of iterations)
    """
    from .optimizer import optimize_dwell_times

    def d90_at(w: float) -> tuple[float, np.ndarray]:
        for o in problem.objectives:
            if o.name in oar_names:
                o.weight_over = w
        r = optimize_dwell_times(problem)
        return ctx.evaluate(r.t)[target]["D90_Gy"], r.t

    d_lo, t_lo = d90_at(w_lo)     # small weight -> high D90
    d_hi, t_hi = d90_at(w_hi)     # large weight -> low D90
    if d_lo < target_d90_gy:
        return t_lo, w_lo, 0      # falls short of the goal even at the loosest setting
    if d_hi > target_d90_gy:
        return t_hi, w_hi, 0      # exceeds the goal even at the tightest setting

    t_best = t_lo
    w_best = w_lo
    n = 0
    for n in range(1, max_iter + 1):
        w_mid = float(np.sqrt(w_lo * w_hi))     # log-scale bisection
        d_mid, t_mid = d90_at(w_mid)
        # adopt the solution with the largest weight among those that stay at or above the goal
        if d_mid >= target_d90_gy:
            w_best, t_best = w_mid, t_mid
            w_lo = w_mid
        else:
            w_hi = w_mid
        if abs(d_mid - target_d90_gy) < tol_gy or w_hi / w_lo < 1.001:
            break
    return t_best, w_best, n


def make_problem(
    ctx: PlanContext,
    objectives: list[StructureObjective],
    t_max: float = 60.0,
    lam_smooth: float = 0.0,
    lam_total: float = 0.0,
    total_time_ref: float | None = None,
) -> OptimizationProblem:
    needed = {o.name for o in objectives}
    missing = needed - set(ctx.kernels)
    if missing:
        build_kernels(ctx, sorted(missing))
    return OptimizationProblem(
        kernels={n: ctx.kernels[n] for n in needed},
        objectives=objectives,
        channel_of=ctx.channel_of,
        t_max=t_max,
        lam_smooth=lam_smooth,
        lam_total=lam_total,
        total_time_ref=total_time_ref,
    )
