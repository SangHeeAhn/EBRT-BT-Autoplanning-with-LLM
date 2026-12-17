"""Generation of plan scenarios the planner can choose from.

Why scenarios
---------------
There is no single optimal plan. Target coverage and OAR dose are in a Pareto relationship, so
"how far to raise the target and where to protect the OARs" is a clinical judgment. Instead of the tool
picking one point, it builds a few plans that **differ only in objective settings on the same kernel and
structures**, and the planner chooses. The geometry (dwell positions) is identical across all
scenarios — what the TPS reconstructed is used as is.

Scenarios (S1-S3 are deterministic, no LLM)
  S1  Clinical equivalent  match target D90 to the clinical plan and minimize OARs (iso-target)
  S2  Protocol minimum     match target D90 to the mandatory lower bound (EMBRACE-II limit) and spare OARs maximally
  S3  Target priority      maximize target D90 while keeping every mandatory OAR upper bound
  S5  Agent                best plan of the LLM (or heuristic) loop — attached by run_phase3.py

S1 is meaningful only when the clinical plan's dwell times are real values. If the times are
arbitrary, as for a new patient, omit it with include_clinical=False.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..optim.objectives import StructureObjective, objectives_from_goals
from ..optim.optimizer import optimize_dwell_times
from ..optim.pipeline import PlanContext, iso_target_match, make_problem
from .embrace2 import AB_OAR, AB_TUMOR, cumulative_eqd2_from_bt
from .evaluator import Goal, PlanScore, score_plan

TARGET_NAMES = ("GTV", "HR_CTV", "IR_CTV")
ACTIVE_THRESHOLD_S = 0.5


@dataclass
class Scenario:
    key: str
    name: str
    description: str
    t: np.ndarray
    metrics: dict
    score: PlanScore
    source: str = "deterministic"        # deterministic | llm | heuristic
    note: str = ""
    params: dict = field(default_factory=dict)

    @property
    def total_time_s(self) -> float:
        return float(np.sum(self.t))

    @property
    def n_active(self) -> int:
        return int(np.sum(self.t > ACTIVE_THRESHOLD_S))

    def to_json(self, clinical: dict | None = None, n_bt: int | None = None,
                ebrt_dose_gy: float | None = None,
                ebrt_fractions: int | None = None) -> dict:
        goals_rows = []
        for r in self.score.results:
            g = r.goal
            row = {"structure": g.structure, "metric": g.metric, "kind": g.kind,
                   "limit": g.limit, "value": r.value, "ok": r.ok, "hard": g.hard,
                   "margin_pct": r.margin_pct, "label": g.label}
            if n_bt and ebrt_dose_gy is not None and ebrt_fractions is not None:
                ab = AB_TUMOR if g.structure in TARGET_NAMES else AB_OAR
                row["eqd2_cum"] = cumulative_eqd2_from_bt(
                    r.value, n_bt, ab, ebrt_dose_gy, ebrt_fractions)
                row["eqd2_limit"] = cumulative_eqd2_from_bt(
                    g.limit, n_bt, ab, ebrt_dose_gy, ebrt_fractions)
            if clinical and g.structure in clinical and g.metric in clinical[g.structure]:
                row["clinical"] = float(clinical[g.structure][g.metric])
            goals_rows.append(row)
        return {
            "key": self.key, "name": self.name, "description": self.description,
            "source": self.source, "note": self.note,
            "score": self.score.total, "n_met": self.score.n_met,
            "n_goals": len(self.score.results),
            "hard_ok": self.score.acceptable,
            "hard_violations": list(self.score.hard_violations),
            "total_time_s": self.total_time_s, "n_active": self.n_active,
            "n_dwell": int(len(self.t)),
            "metrics": self.metrics, "goals": goals_rows,
            "dwell_times_s": [float(x) for x in self.t],
            "params": self.params,
        }


# ---------------------------------------------------------------------------
def _hard_floor(goals: list[Goal], target: str) -> float | None:
    vals = [g.limit for g in goals if g.structure == target and g.kind == "min" and g.hard]
    if vals:
        return max(vals)
    vals = [g.limit for g in goals if g.structure == target and g.kind == "min"]
    return max(vals) if vals else None


def _hard_max_ok(metrics: dict, goals: list[Goal]) -> bool:
    for g in goals:
        if g.kind != "max" or not g.hard:
            continue
        row = metrics.get(g.structure)
        if row is None or g.metric not in row:
            continue
        if not g.satisfied(float(row[g.metric])):
            return False
    return True


def _base_objectives(ctx: PlanContext, goals: list[Goal], target: str,
                     secondary: str | None) -> list[StructureObjective]:
    return objectives_from_goals(goals, primary_target=target,
                                 secondary_target=secondary,
                                 available=set(ctx.masks),
                                 target_weight_under=100.0,
                                 secondary_weight_under=50.0, oar_weight=1.0)


def _make(ctx, objectives, t_max, lam_smooth):
    return make_problem(ctx, objectives, t_max=t_max, lam_smooth=lam_smooth)


# ---------------------------------------------------------------------------
def scenario_iso_target(ctx: PlanContext, goals: list[Goal], target: str,
                        secondary: str | None, d90_gy: float,
                        t_max: float, lam_smooth: float,
                        key: str, name: str, description: str) -> Scenario:
    """Plan with target D90 matched to the given value and the OAR weight then raised to the maximum.

    Pass 1: OAR upper bound = value derived from the goals (same setup as run_phase2/3). If the OARs are
         near the bound, raising the weight lowers D90 and bisection works.
    Pass 2: If the OARs are far below the bound, raising the weight does not lower D90
         (because the penalty is 0). In that case switch to OAR dose_max = 0 — "minimize OAR mean dose" —
         and fit again. The note records which path was taken.
    """
    objs = _base_objectives(ctx, goals, target, secondary)
    for o in objs:
        if o.name == target:
            o.dose_min = d90_gy
    problem = _make(ctx, objs, t_max, lam_smooth)
    oar_names = [o.name for o in problem.objectives if o.dose_max is not None]
    t, w, n = iso_target_match(ctx, problem, target, d90_gy, oar_names,
                               w_lo=1e-3, w_hi=1e5)
    m = ctx.evaluate(t)
    note = ""
    mode = "limit"
    if n == 0 and m[target]["D90_Gy"] > d90_gy:
        for o in problem.objectives:
            if o.name in oar_names:
                o.dose_max = 0.0
        t, w, n = iso_target_match(ctx, problem, target, d90_gy, oar_names,
                                   w_lo=1e-4, w_hi=1e5)
        m = ctx.evaluate(t)
        mode = "mean"
        note = "OAR이 상한보다 충분히 낮아 OAR 평균선량 최소화로 D90을 맞춤"
    if n == 0:
        got = m[target]["D90_Gy"]
        if got < d90_gy:
            note = f"OAR 가중치를 최소로 해도 D90 {got:.3f} < {d90_gy:.3f} Gy — 도달 불가"
        else:
            note = f"OAR 가중치를 최대로 해도 D90 {got:.3f} > {d90_gy:.3f} Gy"
    return Scenario(key, name, description, t, m, score_plan(m, goals),
                    note=note, params={"target_d90_gy": d90_gy, "oar_weight": w,
                                       "oar_mode": mode})


def scenario_target_max(ctx: PlanContext, goals: list[Goal], target: str,
                        secondary: str | None, floor_gy: float,
                        t_max: float, lam_smooth: float,
                        w_lo: float = 1e-2, w_hi: float = 1e5,
                        max_iter: int = 30) -> Scenario:
    """Maximize target D90 while keeping every mandatory OAR upper bound.

    The target dose_min is set high, at 2x the lower bound, so the under-penalty keeps pushing the
    target up, and the target weight is grown by log-scale bisection. The larger the weight, the more
    D90 rises and the OARs start exceeding their bounds. **The largest weight that keeps every mandatory
    upper bound** is adopted. The verdict uses hard goals only; the objective also includes soft upper bounds
    so that organs without a limit (Urethra etc.) are not ignored.
    """
    objs = _base_objectives(ctx, goals, target, secondary)
    for o in objs:
        if o.name == target:
            o.dose_min = 2.0 * floor_gy
    problem = _make(ctx, objs, t_max, lam_smooth)
    tgt = next(o for o in problem.objectives if o.name == target)

    def solve(w: float):
        tgt.weight_under = w
        t = optimize_dwell_times(problem).t
        return t, ctx.evaluate(t)

    t_lo, m_lo = solve(w_lo)
    if not _hard_max_ok(m_lo, goals):
        sc = score_plan(m_lo, goals)
        return Scenario("S3", "표적 우선", "", t_lo, m_lo, sc,
                        note="표적 가중치를 최소로 해도 OAR 필수 상한 위반 — "
                             "이 기하로는 동시 충족 불가",
                        params={"target_weight": w_lo})
    t_best, m_best, w_best = t_lo, m_lo, w_lo
    for _ in range(max_iter):
        w_mid = float(np.sqrt(w_lo * w_hi))
        t_mid, m_mid = solve(w_mid)
        if _hard_max_ok(m_mid, goals):
            w_lo, t_best, m_best, w_best = w_mid, t_mid, m_mid, w_mid
        else:
            w_hi = w_mid
        if w_hi / w_lo < 1.05:
            break
    return Scenario("S3", "표적 우선", "", t_best, m_best,
                    score_plan(m_best, goals), params={"target_weight": w_best})


# ---------------------------------------------------------------------------
DESCRIPTIONS = {
    "S1": "표적 D90을 임상 plan과 동일하게 맞춘 뒤 OAR 선량을 최소화. 임상 plan과 직접 비교용.",
    "S2": "표적 D90을 프로토콜 필수 하한에 맞추고 OAR을 최대한 절감. 가장 보수적.",
    "S3": "OAR 필수 상한을 모두 지키는 범위에서 표적 D90을 최대로. 가장 공격적.",
    "S5": "LLM 에이전트가 가중치를 조정해 찾은 최고 점수 plan.",
}


def build_scenarios(ctx: PlanContext, goals: list[Goal], target: str,
                    secondary: str | None, t_max: float, lam_smooth: float,
                    clinical: dict | None = None,
                    include_clinical: bool = True) -> list[Scenario]:
    """Build S1, S2 and S3. The caller attaches S5 with scenario_from_agent()."""
    out: list[Scenario] = []
    floor = _hard_floor(goals, target)
    if include_clinical and clinical and target in clinical:
        out.append(scenario_iso_target(
            ctx, goals, target, secondary, float(clinical[target]["D90_Gy"]),
            t_max, lam_smooth, "S1", "임상 동등", DESCRIPTIONS["S1"]))
    if floor is not None:
        s2 = scenario_iso_target(ctx, goals, target, secondary, floor,
                                 t_max, lam_smooth, "S2", "프로토콜 최소",
                                 DESCRIPTIONS["S2"])
        out.append(s2)
        s3 = scenario_target_max(ctx, goals, target, secondary, floor,
                                 t_max, lam_smooth)
        s3.description = DESCRIPTIONS["S3"]
        # By construction S3 D90 >= S2 D90 must hold. If bisection gives a lower solution, substitute S2.
        if s3.metrics[target]["D90_Gy"] < s2.metrics[target]["D90_Gy"] - 1e-6:
            s3 = Scenario("S3", "표적 우선", DESCRIPTIONS["S3"], s2.t.copy(),
                          s2.metrics, s2.score,
                          note="표적을 더 올릴 여지가 없어 S2와 동일", params=s2.params)
        out.append(s3)
    return out


def scenario_from_agent(res, used_llm: bool) -> Scenario:
    """Wrap the run_agent() result as S5."""
    src = "llm" if used_llm else "heuristic"
    return Scenario("S5", "에이전트", DESCRIPTIONS["S5"], np.asarray(res.t, float),
                    res.metrics, res.score, source=src,
                    note="" if used_llm else "LM Studio 미사용 — 내장 휴리스틱 결과",
                    params={"iterations": res.iterations, "stop_reason": res.stop_reason})


# ---------------------------------------------------------------------------
def summary_table(scenarios: list[Scenario], target: str,
                  oars: tuple[str, ...]) -> str:
    cols = [(target, "D90_Gy")] + [(o, "D2cm3_Gy") for o in oars
                                    if any(o in s.metrics for s in scenarios)]
    head = f"{'시나리오':<14}{'점수':>7}{'필수':>6}{'총시간':>8}" + \
        "".join(f"{c[0][:8]:>10}" for c in cols)
    lines = [head, "-" * len(head)]
    for s in scenarios:
        row = f"{s.key + ' ' + s.name:<14}{s.score.total:7.1f}" \
              f"{'PASS' if s.score.acceptable else 'FAIL':>6}{s.total_time_s:7.1f}s"
        for st, met in cols:
            v = s.metrics.get(st, {}).get(met)
            row += f"{v:10.3f}" if v is not None else f"{'-':>10}"
        lines.append(row)
    return "\n".join(lines)


def template_explanation(scenarios: list[Scenario], target: str) -> str:
    """Explanation text built without an LLM. All numbers come from computed values."""
    by = {s.key: s for s in scenarios}
    parts = []
    for s in scenarios:
        d90 = s.metrics.get(target, {}).get("D90_Gy", float("nan"))
        parts.append(f"{s.key} {s.name}: {target} D90 {d90:.2f} Gy/fx, "
                     f"점수 {s.score.total:.1f}, 필수 "
                     f"{'충족' if s.score.acceptable else '위반(' + ', '.join(s.score.hard_violations) + ')'}"
                     f"{' — ' + s.note if s.note else ''}.")
    if "S2" in by and "S3" in by:
        d2 = by["S2"].metrics[target]["D90_Gy"]
        d3 = by["S3"].metrics[target]["D90_Gy"]
        parts.append(f"S2→S3로 표적 D90을 {d2:.2f}→{d3:.2f} Gy 올리는 대가로 OAR 선량이 "
                     f"오르며, 그 사이 어디를 고를지는 임상 판단입니다.")
    return "\n".join(parts)


def explain_scenarios(scenarios: list[Scenario], target: str, client=None,
                      seed: int = 0) -> tuple[str, str]:
    """(explanation text, source) — LLM if a client is available, template on failure."""
    fallback = template_explanation(scenarios, target)
    if client is None:
        return fallback, "template"
    table = summary_table(scenarios, target,
                          ("Bladder", "Rectum", "Sigmoid", "Bowel", "Urethra", "Anus"))
    goal_lines = []
    for s in scenarios:
        viol = ", ".join(s.score.hard_violations) or "없음"
        goal_lines.append(f"{s.key} {s.name}: 필수 위반 {viol}; {s.note or ''}")
    prompt = (
        "다음은 같은 환자·같은 dwell 위치에서 목적함수 설정만 다르게 만든 HDR 근접치료 "
        "plan 시나리오입니다 (fraction당 물리선량, Gy). 각 시나리오가 무엇을 우선하는지와 "
        "서로의 트레이드오프를 임상 물리사에게 설명하는 한국어 문단을 시나리오마다 1~2문장, "
        "마지막에 선택 시 고려할 점 1~2문장으로 작성하십시오. 표에 없는 숫자를 만들지 말고, "
        "특정 시나리오를 추천하지 마십시오.\n\n" + table + "\n\n" + "\n".join(goal_lines)
    )
    try:
        r = client.chat([{"role": "system",
                          "content": "당신은 근접치료 계획을 설명하는 의학물리 보조자입니다. "
                                     "간결하고 사실에 기반해 답합니다."},
                         {"role": "user", "content": prompt}], seed=seed)
        text = (r.content or "").strip()
        if len(text) < 20:
            return fallback, "template"
        return text, "llm"
    except Exception:
        return fallback, "template"
