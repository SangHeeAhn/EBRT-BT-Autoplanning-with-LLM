"""플래너 선택용 다중 시나리오 — 같은 기하, 다른 목적함수 설정.

왜 필요한가
-----------
"최적 plan" 하나를 내놓으면 플래너는 그것이 Pareto 곡선의 어느 점인지 알 수
없다. 표적 커버리지와 OAR 절감은 서로 맞바꾸는 관계이므로, 곡선 위의 대표
점 몇 개를 **결정론적으로** 계산해 나란히 보여주고 플래너가 고르게 한다.

시나리오 (전부 dwell 위치는 원본 그대로, 시간만 다름)
  S1 임상 동등   : 표적 D90을 임상 plan과 같게 맞춘 뒤 OAR 최소화 (iso-target)
  S2 프로토콜 최소: 표적 D90을 필수 하한(limit)에 맞춘 뒤 OAR 최대 절감
  S3 표적 우선   : 모든 OAR 필수 상한을 지키는 범위에서 표적 D90 최대
  S5 에이전트    : LLM 루프의 best plan (이 모듈 밖에서 만들어 `Scenario`로 감쌈)

S1~S3는 LLM 없이 이분법 탐색만 쓰므로 같은 입력이면 항상 같은 결과가 나온다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..agent.evaluator import Goal, PlanScore, score_plan
from .objectives import OptimizationProblem, StructureObjective, objectives_from_goals
from .optimizer import optimize_dwell_times

SCENARIO_KEYS = ("S1", "S2", "S3", "S5")
SCENARIO_NAMES = {
    "S1": "임상 동등",
    "S2": "프로토콜 최소",
    "S3": "표적 우선",
    "S5": "에이전트",
}


@dataclass
class Scenario:
    key: str
    name: str
    description: str
    t: np.ndarray
    metrics: dict
    score: PlanScore
    source: str                      # "deterministic" | "llm" | "heuristic"
    notes: list[str] = field(default_factory=list)

    @property
    def total_time_s(self) -> float:
        return float(np.sum(self.t))

    @property
    def n_active(self) -> int:
        return int(np.sum(self.t > 0.5))

    def to_json(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "notes": list(self.notes),
            "dwell_times_s": [float(x) for x in self.t],
            "total_time_s": round(self.total_time_s, 2),
            "n_active": self.n_active,
            "metrics": {s: {k: float(v) for k, v in row.items()}
                        for s, row in self.metrics.items()},
            "score": round(self.score.total, 2),
            "n_met": self.score.n_met,
            "n_goals": len(self.score.results),
            "hard_ok": self.score.acceptable,
            "hard_violations": list(self.score.hard_violations),
            "goals": [{"goal": r.goal.describe(), "value": round(r.value, 4),
                       "limit": r.goal.limit, "ok": r.ok, "hard": r.goal.hard,
                       "margin_pct": round(r.margin_pct, 1)}
                      for r in self.score.results],
        }


# ---------------------------------------------------------------------------
def _hard_min(goals: list[Goal], target: str) -> Goal | None:
    return next((g for g in goals if g.hard and g.kind == "min"
                 and g.structure == target), None)


def _hard_max_names(goals: list[Goal]) -> list[str]:
    return sorted({g.structure for g in goals if g.hard and g.kind == "max"})


def _base_problem(ctx, goals, target, secondary, t_max, lam_smooth) -> OptimizationProblem:
    from .pipeline import make_problem
    objs = objectives_from_goals(goals, primary_target=target,
                                 secondary_target=secondary,
                                 available=set(ctx.masks))
    return make_problem(ctx, objs, t_max=t_max, lam_smooth=lam_smooth)


def _solve(problem: OptimizationProblem) -> np.ndarray:
    return optimize_dwell_times(problem).t


def _finish(ctx, goals, key, desc, t, notes, source="deterministic") -> Scenario:
    m = ctx.evaluate(t)
    return Scenario(key=key, name=SCENARIO_NAMES[key], description=desc,
                    t=np.asarray(t, dtype=float), metrics=m,
                    score=score_plan(m, goals), source=source, notes=list(notes))


# ---------------------------------------------------------------------------
def scenario_s1(ctx, goals, target="HR_CTV", secondary="IR_CTV",
                t_max=200.0, lam_smooth=0.05) -> Scenario | None:
    """S1 임상 동등 — 표적 D90을 임상 plan에 맞추고 OAR 최소화.

    임상 dwell time이 없거나 전부 0이면(신환 템플릿 plan) 의미가 없으므로 None.
    """
    from .pipeline import iso_target_match
    t_clin = ctx.clinical_t
    if t_clin.sum() <= 0:
        return None
    clin = ctx.evaluate(t_clin)
    if target not in clin or "D90_Gy" not in clin[target]:
        return None
    d90_clin = float(clin[target]["D90_Gy"])
    problem = _base_problem(ctx, goals, target, secondary, t_max, lam_smooth)
    oars = [o.name for o in problem.objectives if o.dose_max is not None]
    if not oars:
        return None
    t, w, n = iso_target_match(ctx, problem, target, d90_clin, oars)
    notes = []
    if n == 0:
        notes.append("표적 D90을 임상값에 정확히 맞추지 못함 (탐색 범위 경계)")
    return _finish(ctx, goals, "S1",
                   f"{target} D90을 임상 plan({d90_clin:.3f} Gy)과 같게 맞춘 뒤 "
                   "OAR 선량을 최소화", t, notes)


def scenario_s2(ctx, goals, target="HR_CTV", secondary="IR_CTV",
                t_max=200.0, lam_smooth=0.05) -> Scenario | None:
    """S2 프로토콜 최소 — 표적 D90을 필수 하한에 맞추고 OAR 최대 절감."""
    from .pipeline import iso_target_match
    hm = _hard_min(goals, target)
    if hm is None:
        return None
    problem = _base_problem(ctx, goals, target, secondary, t_max, lam_smooth)
    oars = [o.name for o in problem.objectives if o.dose_max is not None]
    if not oars:
        return None
    t, w, n = iso_target_match(ctx, problem, target, hm.limit, oars)
    notes = []
    if n == 0:
        notes.append("표적 D90을 필수 하한에 정확히 맞추지 못함 (탐색 범위 경계)")
    return _finish(ctx, goals, "S2",
                   f"{target} D90을 필수 하한({hm.limit:.3f} Gy)에 맞춘 뒤 "
                   "OAR 선량을 최대한 낮춤", t, notes)


def scenario_s3(ctx, goals, target="HR_CTV", secondary="IR_CTV",
                t_max=200.0, lam_smooth=0.05, w_lo=1e-4, w_hi=1e5,
                ceiling_factor=1.5, max_iter=40) -> Scenario | None:
    """S3 표적 우선 — OAR 필수 상한을 전부 지키는 범위에서 표적 D90 최대.

    표적 dose_min을 planning aim의 ceiling_factor배로 올려 두고, 표적 가중치를
    로그 이분법으로 키운다. 가중치가 클수록 D90은 단조 증가하고 OAR 선량도
    따라 오르므로, "모든 필수 상한을 만족하는 가장 큰 가중치"를 찾는다.
    """
    hard_max = _hard_max_names(goals)
    if not hard_max:
        return None
    problem = _base_problem(ctx, goals, target, secondary, t_max, lam_smooth)
    tgt = next((o for o in problem.objectives if o.name == target), None)
    if tgt is None or tgt.dose_min is None:
        return None
    tgt.dose_min = tgt.dose_min * ceiling_factor
    hard_goals = [g for g in goals if g.hard and g.kind == "max"]

    def feasible(t) -> bool:
        m = ctx.evaluate(t)
        return all(g.satisfied(float(m[g.structure][g.metric]))
                   for g in hard_goals if g.structure in m)

    def solve_at(w: float) -> np.ndarray:
        tgt.weight_under = w
        return _solve(problem)

    notes = []
    t_lo = solve_at(w_lo)
    if not feasible(t_lo):
        notes.append("가장 낮은 표적 가중치에서도 OAR 필수 상한을 넘음 — "
                     "이 기하로는 동시 충족 불가")
        return _finish(ctx, goals, "S3",
                       "OAR 필수 상한을 지키는 범위에서 표적 D90 최대 (달성 불가)",
                       t_lo, notes)
    t_hi = solve_at(w_hi)
    if feasible(t_hi):
        return _finish(ctx, goals, "S3",
                       "OAR 필수 상한을 지키는 범위에서 표적 D90 최대",
                       t_hi, ["가장 높은 표적 가중치에서도 OAR 상한 이내"])
    t_best = t_lo
    for _ in range(max_iter):
        w_mid = float(np.sqrt(w_lo * w_hi))
        t_mid = solve_at(w_mid)
        if feasible(t_mid):
            t_best, w_lo = t_mid, w_mid
        else:
            w_hi = w_mid
        if w_hi / w_lo < 1.01:
            break
    return _finish(ctx, goals, "S3",
                   "OAR 필수 상한을 지키는 범위에서 표적 D90 최대", t_best, notes)


def wrap_agent(ctx, goals, t, source: str, notes=()) -> Scenario:
    """에이전트 best plan을 S5 시나리오로 감싼다."""
    desc = ("LLM이 목적함수 가중치를 반복 조정해 얻은 best plan"
            if source == "llm" else "내장 휴리스틱이 가중치를 조정해 얻은 best plan")
    return _finish(ctx, goals, "S5", desc, t, notes, source=source)


def build_scenarios(ctx, goals, target="HR_CTV", secondary="IR_CTV",
                    t_max=200.0, lam_smooth=0.05,
                    include_clinical=True) -> list[Scenario]:
    """S1~S3를 계산한다 (S5는 호출자가 wrap_agent로 추가)."""
    kw = dict(target=target, secondary=secondary, t_max=t_max, lam_smooth=lam_smooth)
    out = []
    if include_clinical:
        s = scenario_s1(ctx, goals, **kw)
        if s is not None:
            out.append(s)
    for fn in (scenario_s2, scenario_s3):
        s = fn(ctx, goals, **kw)
        if s is not None:
            out.append(s)
    return out


def check_order(scenarios: list[Scenario], target="HR_CTV", tol=0.02) -> list[str]:
    """S2 ≤ S1 ≤ S3 (표적 D90) 순서가 깨지면 경고 문자열을 돌려준다."""
    by = {s.key: s for s in scenarios}
    d = {k: float(by[k].metrics[target]["D90_Gy"]) for k in by
         if target in by[k].metrics and "D90_Gy" in by[k].metrics[target]}
    warn = []
    if "S2" in d and "S1" in d and d["S2"] > d["S1"] + tol:
        warn.append(f"S2 D90({d['S2']:.3f}) > S1 D90({d['S1']:.3f})")
    if "S1" in d and "S3" in d and d["S1"] > d["S3"] + tol:
        warn.append(f"S1 D90({d['S1']:.3f}) > S3 D90({d['S3']:.3f})")
    if "S2" in d and "S3" in d and d["S2"] > d["S3"] + tol:
        warn.append(f"S2 D90({d['S2']:.3f}) > S3 D90({d['S3']:.3f})")
    return warn
