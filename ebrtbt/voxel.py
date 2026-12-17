"""voxel 누적 — 보조 경로 (참고·불확실성 정보).

BT CT의 구조물 복셀마다
    총 EQD2 = EBRT EQD2(정합으로 옮김) + 완료 BT fraction EQD2 + 현재안 EQD2 x 남은 횟수
를 만들고, 그 분포에서 D90/D98/D2cm3를 읽는다.

제약 판정에는 쓰지 않는다 (EMBRACE 제약은 DVH 지표 단순 합산을 전제로 만들어졌다).
가드 보고서 옆에 참고로 붙이고, voxel별 OAR 상한으로 최적화기를 유도할 때만 쓴다.

정합 불확실성: 각 복셀에서 ±sigma_mm 떨어진 6개 점의 EBRT 선량 최소/최대로
범위를 만든다. DIR 오차가 그 정도일 때 지표가 얼마나 흔들리는지 보여주는 값이다.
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
    """이번 fraction 선량을 더하기 전, 구조물 복셀에 이미 쌓인 EQD2."""

    ebrt: dict[str, np.ndarray]
    ebrt_lo: dict[str, np.ndarray]
    ebrt_hi: dict[str, np.ndarray]
    previous: dict[str, np.ndarray]            # voxel로 옮긴 완료 fraction의 EQD2 합
    previous_fractions: list[int]              # voxel로 옮긴 fraction 번호
    coverage: dict[str, float]                 # EBRT 선량 격자 안에 들어온 복셀 비율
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
    """ctx(이번 BT fraction)의 구조물 복셀에 EBRT와 완료 fraction 선량을 옮긴다.

    previous: (fraction 번호, 그 fraction의 PlanContext, dwell time, 이번 CT -> 그 CT 매핑)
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
    """현재안을 더한 voxel 누적 EQD2의 지표. 불확실성 범위(lo, hi)를 함께 준다.

    voxel로 옮기지 못한 완료 fraction은 DVH 지표 합산으로 더하고 mode에 표시한다.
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
                n_vox += 1                       # 지표가 없으면 이번 값이 반복됐다고 본다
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
    """OAR 복셀별 이번 fraction 물리선량 상한.

    복셀 i가 이미 받은 EQD2가 b_i 일 때, 남은 n회에 걸쳐 총 EQD2 상한을 채우는 선량:
        b_i + n * EQD2(d_i) = 상한
    EBRT 고선량 영역에 있는 복셀일수록 상한이 낮아진다.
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
    """OAR 상한을 복셀별 배열로 받는 최적화 문제.

    목적함수 형태는 그대로이므로 여전히 볼록이다. 에이전트가 구조물의 스칼라
    dose_max를 바꾸면 복셀별 상한 전체가 같은 비율로 움직인다.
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
        # 복셀별 상한이 있는 구조물은 여기서 계산하고, 나머지는 부모에 맡긴다.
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
            o.weight_over = 0.0                 # 부모가 스칼라 항을 중복 계산하지 않게
        try:
            J, g = super().value_and_grad(t)
        finally:
            for name, w in saved.items():
                self._obj_by_name[name].weight_over = w
        return J + J_extra, g + g_extra
