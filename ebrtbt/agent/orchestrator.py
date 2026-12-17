"""Orchestrator — ties the agent loop and the guard together.

    goals (remaining margin -> physical dose for this fraction)
      -> agent loop (the model adjusts weights, the optimizer computes dwell times)
      -> guard: **recomputes** the metrics from the dwell times and checks them
           pass   -> adjusted plan shown to the physician side by side with the initial plan
           reject -> reason fed back to the model and retried (up to a set number of times)
           rejected to the end -> feasibility search; only the initial plan goes to the physician, with no adjusted plan

The final pass/fail decision is made by this module, not by the model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from brachyplan.agent.loop import run_agent
from brachyplan.optim.objectives import StructureObjective, objectives_from_goals
from brachyplan.optim.pipeline import make_problem

from .. import feasibility
from ..accumulate import compare_bases, delivered_term, ebrt_term
from ..eqd2 import physical_per_fraction
from ..budget import budget_table, fraction_goals
from ..guard import GuardReport, validate_plan
from ..voxel import VoxelAwareProblem, voxel_dose_limits, voxel_metrics
from .audit import known_values, numeric_audit
from .planners import ARMS, ComboPlanner, make_client

PRIMARY, SECONDARY = "HR_CTV", "IR_CTV"


@dataclass
class PlanOutcome:
    arm: str
    model: str
    status: str                       # proposed | initial_only | infeasible
    initial_t: np.ndarray
    initial_metrics: dict
    initial_guard: GuardReport
    proposed_t: np.ndarray | None = None
    proposed_metrics: dict | None = None
    proposed_guard: GuardReport | None = None
    attempts: list[dict] = field(default_factory=list)
    feasibility: dict = field(default_factory=dict)
    budget_rows: list[dict] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    audit: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    llm: dict = field(default_factory=dict)                      # LLM call statistics (TrackedClient.stats)
    images: dict = field(default_factory=dict, repr=False)      # name -> png bytes (images of the final plan)
    # Images actually sent to the model, in call order: {"call", "attempt", "slices": png, "dvh": png}.
    # Filled only when keep_sent_images=True (hundreds of kB per call, so not accumulated in model comparison)
    sent_images: list = field(default_factory=list, repr=False)
    tools: dict = field(default_factory=dict)                    # usage record of the plan query tools

    def to_json(self) -> dict:
        from ebrtbt.version import code_version
        return {
            "code": code_version(),
            "arm": self.arm, "model": self.model, "status": self.status,
            "initial": {"dwell_times_s": [round(float(v), 3) for v in self.initial_t],
                        "metrics": self.initial_metrics, "guard": self.initial_guard.to_json()},
            "proposed": None if self.proposed_t is None else {
                "dwell_times_s": [round(float(v), 3) for v in self.proposed_t],
                "metrics": self.proposed_metrics, "guard": self.proposed_guard.to_json()},
            "physician_final": None,
            "attempts": self.attempts, "feasibility": self.feasibility,
            "budget": self.budget_rows, "reasoning": self.reasoning, "audit": self.audit,
            "timing": self.timing, "notes": self.notes, "llm": self.llm,
            "tools": self.tools,
        }


def goal_structures(session) -> set[str]:
    """Names that can be given goals: contoured structures + OAR reference points enabled as optimization goals in the config."""
    fr = session.fraction
    points = set(session.cfg.get("agent", "point_objectives", None) or []) & set(fr._points)
    return set(fr.ctx.masks) | points


def build_problem(session, goals, voxel_guided: bool):
    """Build the optimization problem from the goals. With a voxel background, OAR upper bounds are given per voxel."""
    fr, cfg = session.fraction, session.cfg
    bt = cfg.section("bt")
    available = set(fr.ctx.masks)
    objectives = objectives_from_goals(goals, PRIMARY, SECONDARY, available=available)
    # Reference-point objectives (agent.point_objectives): put a penalty of the same form as for structures on the reference-point dose.
    # With only one or two points, it is not diluted in a mean the way structures are.
    point_objs = [o for o in objectives_from_goals(
        [g for g in goals if g.metric == "point_Gy"], PRIMARY, SECONDARY,
        available=goal_structures(session) - available)]
    have = {o.name for o in objectives}
    for name in dict.fromkeys(g.structure for g in goals):      # inactive objectives to serve as handles
        if name in have or name not in available:
            continue
        mins = [g.limit for g in goals if g.structure == name and g.kind == "min"]
        maxs = [g.limit for g in goals if g.structure == name and g.kind == "max"]
        objectives.append(StructureObjective(
            name=name, dose_min=max(mins) if mins else None,
            dose_max=min(maxs) if maxs and not mins else None))
    problem = make_problem(fr.ctx, objectives, t_max=float(bt.get("t_max_s", 200.0)),
                           lam_smooth=float(bt.get("lam_smooth", 0.05)))
    for o in point_objs:                 # reference-point kernels are not put in ctx.kernels (so they do not get mixed into the DVH calculation)
        problem.kernels[o.name] = fr._points[o.name]
        problem.objectives.append(o)
        problem._obj_by_name[o.name] = o
    if voxel_guided and session.background is not None:
        limits = voxel_dose_limits(fr.ctx, session.background, session.course, cfg)
        limits = {n: a for n, a in limits.items()
                  if n in problem._obj_by_name and problem._obj_by_name[n].dose_max}
        if limits:
            problem = VoxelAwareProblem(
                kernels=problem.kernels, objectives=problem.objectives,
                channel_of=problem.channel_of, t_max=problem.t_max,
                lam_smooth=problem.lam_smooth, voxel_dose_max=limits)
    return problem


def target_normalizer(session, goals=()):
    """If the target D90 exceeds the aim upper bound, scale all dwell times down to bring it to the middle of the aim range.

    Dose is linear in dwell time, so a uniform scale factor can hit the D90 exactly, and
    all OAR doses come down with it by the same factor. It only works in the reducing direction (never raises).

    Even when reducing, it does not break the hard lower bounds of other targets (e.g. GTV D98 limit). Without this condition
    this step would simply undo the dose the agent gained by raising the GTV weight, and however much is adjusted
    the result ends up nearly the same as the initial plan (observed: weight 0 -> 20000 gave GTV D98 89.1 -> 89.5 Gy).
    """
    cfg, course = session.cfg, session.course
    c = next((c for c in cfg.constraints if c.structure == PRIMARY and c.metric == "D90_Gy"
              and c.aim is not None and c.aim_upper is not None), None)
    if c is None or not cfg.get("agent", "normalize_target", True):
        return None
    e, _ = ebrt_term(c, course, session.basis)
    done, assumed = delivered_term(c, course, fallback_physical=0.0)
    n = course.n_remaining + len(assumed)
    d_upper = float(physical_per_fraction(c.aim_upper - e - done, n, c.alpha_beta))
    d_mid = float(physical_per_fraction(0.5 * (c.aim + c.aim_upper) - e - done, n, c.alpha_beta))
    if d_mid <= 0:
        return None
    ctx = session.fraction.ctx

    floors = [g for g in goals if getattr(g, "hard", False) and g.kind == "min" and g.limit > 0]

    def normalize(t):
        m = ctx.evaluate(t)
        v = m.get(PRIMARY, {}).get("D90_Gy")
        if not v or v <= d_upper:
            return t
        s = d_mid / v
        for g in floors:                       # smallest scale factor that keeps the hard lower bounds
            x = (m.get(g.structure) or {}).get(g.metric)
            if x and x > 0:
                s = max(s, 1.005 * g.limit / x)
        return np.asarray(t, dtype=float) * s if s < 1.0 else t
    return normalize


def _reference(session, t) -> dict:
    """Reference values to attach next to the guard report (voxel-wise accumulation, comparison with the summation basis)."""
    ref = {"dvh_bases": compare_bases(session.cfg, session.course, session.fraction.evaluate(t))}
    if session.background is not None:
        ref["voxel"] = voxel_metrics(session.fraction.ctx, t, session.background,
                                     session.course, session.cfg)
    return ref


def check(session, t, t_initial=None) -> tuple[dict, GuardReport]:
    """Recompute the metrics from the dwell times and feed them to the guard (does not rely on model output)."""
    metrics = session.fraction.evaluate(t)
    report = validate_plan(metrics, session.course, session.cfg, session.basis,
                           dwell_times=t, initial_dwell_times=t_initial,
                           reference=_reference(session, t))
    return metrics, report


def attempt_stats(report) -> dict:
    """Numbers from the guard report that show the quality of the trade-off: number and amount of limit violations, number of aims met, what was violated."""
    from ..guard import NOT_EVALUATED, OK, REJECT
    rows = [r for r in report.rows if r.status != NOT_EVALUATED and r.projection is not None]
    viol = [r for r in rows if r.status == REJECT and r.constraint.limit is not None]
    return {
        "aims_met": sum(r.status == OK for r in rows), "n_constraints": len(rows),
        "limits_violated": len(viol),
        "limit_excess_gy": round(sum(abs(float(r.projection.total) - r.constraint.limit) for r in viol), 2),
        "violated": [r.constraint.key for r in viol],
        "totals": {r.constraint.key: round(float(r.projection.total), 2) for r in rows},
    }


def plan_fraction(
    session,
    arm: str = "vlm",
    client=None,
    clinical_context: str = "",
    voxel_guided: bool | None = None,
    log=print,
    keep_sent_images: bool = False,
) -> PlanOutcome:
    if arm not in ARMS:
        raise ValueError(f"arm은 {ARMS} 중 하나: {arm}")
    cfg, fr, course = session.cfg, session.fraction, session.course
    ag = cfg.section("agent")
    started = time.time()
    if voxel_guided is None:
        voxel_guided = bool(cfg.get("accumulation", "voxel_guided", False))

    t_init = fr.initial_t
    init_metrics, init_guard = check(session, t_init)
    goals, rows = fraction_goals(cfg, course, session.basis, goal_structures(session))
    dvh_goals = [g for g in goals if g.metric != "point_Gy"]          # only structure goals in the DVH plot
    goals_text = "\n".join(f"  - {g.describe()}  [{g.label}]" for g in goals)
    log(f"[경과] {course.describe()}")
    log("[이번 fraction 목표]\n" + budget_table(rows))
    log("[초기안 검증]\n" + init_guard.table())

    out = PlanOutcome(arm=arm, model="-", status="initial_only", initial_t=t_init,
                      initial_metrics=init_metrics, initial_guard=init_guard,
                      budget_rows=rows, notes=list(session.notes))

    # --- planners -----------------------------------------------------------
    problem = build_problem(session, goals, voxel_guided)
    structures = [o.name for o in problem.objectives]
    if arm == "rule":
        client = None
    elif client is None:
        client = make_client(cfg)
    if client is not None and not client.available():
        out.notes.append("LLM 서버에 연결할 수 없어 규칙 기반으로 진행했습니다.")
        log("[LLM] 연결 실패 — 규칙 기반으로 진행")
        client = None
    if client is not None:
        out.model = client.resolve_model()

    renderer = None
    if arm == "vlm" and client is not None:
        from ..render import SliceRenderer, dvh_png
        renderer = SliceRenderer(session)

    def context() -> str:
        t = fr.last_t if fr.last_t is not None else t_init
        _, rep = check(session, t, t_init)
        text = "## 검증 도구 결과 — 현재 plan의 예측 총 EQD2\n" + rep.table()
        v = rep.reference.get("voxel")
        if v:
            text += "\n\n## 참고: voxel 누적(DIR) 지표 — 판정에는 쓰지 않음\n" + "\n".join(
                f"  {n}: " + ", ".join(f"{k}={val:.1f}" for k, val in m.items())
                for n, m in v["metrics_eqd2"].items())
        if clinical_context:
            text += "\n\n## 임상 맥락\n" + clinical_context.strip()
        return text

    current = {"attempt": 1}                     # which guard attempt we are on now (for the record of sent images)

    def images() -> list[bytes]:
        t = fr.last_t if fr.last_t is not None else t_init
        pngs = [renderer.png(t), dvh_png(fr, t, dvh_goals)]
        out.images["slices"], out.images["dvh"] = pngs
        if keep_sent_images:
            out.sent_images.append({"call": len(out.sent_images) + 1, "attempt": current["attempt"],
                                    "slices": pngs[0], "dvh": pngs[1]})
        return pngs

    llm = cfg.section("llm")
    normalizer = target_normalizer(session, goals)
    toolbox = None
    if client is not None and bool(ag.get("tools", False)):
        # Plan query tools (MCP style): the model looks at critical points and sensitivities, and dry-runs adjustments
        from .plan_tools import PlanToolbox
        toolbox = PlanToolbox(session, problem, goals, normalizer)
    planner = ComboPlanner(client, structures, images=(arm == "vlm"),
                           context_provider=context,
                           image_provider=images if renderer is not None else None,
                           toolbox=toolbox, tool_rounds=int(ag.get("tool_rounds", 2)),
                           seed=llm.get("seed", 0), use_schema=bool(llm.get("use_schema", True)))

    # --- agent loop + guard -------------------------------------------------
    retries = int(ag.get("max_guard_retries", 2))
    budget_s = float(ag.get("latency_budget_s", 0) or 0)
    best = None
    for attempt in range(1, retries + 2):
        current["attempt"] = attempt
        res = run_agent(fr, problem, goals, planner, goals_text,
                        max_iter=int(ag.get("max_iter", 8)), patience=int(ag.get("patience", 3)),
                        target_score=float(ag.get("target_score", 99.5)),
                        verbose=True, log=log, postprocess=normalizer)
        metrics, report = check(session, res.t, t_init)
        out.attempts.append({
            "attempt": attempt, "iterations": res.iterations, "stop_reason": res.stop_reason,
            "score": round(res.score.total, 2), "verdict": report.verdict,
            "reasons": report.reasons, "llm_calls": res.n_propose_calls,
            # Who made the proposal: the model, or the rules (heuristics) standing in because the model failed
            "llm_proposals": sum(p.source == "llm" for p in res.proposals),
            "fallback_proposals": sum(p.source != "llm" for p in res.proposals) if client is not None else 0,
            "t_optimize_s": round(res.t_optimize_s, 2), "t_propose_s": round(res.t_propose_s, 2),
            **attempt_stats(report)})
        out.reasoning += [p.reasoning for p in res.proposals if p.source == "llm"]
        log(f"[가드] 시도 {attempt}: {report.verdict}")
        if report.passed:
            best = (res.t, metrics, report)
            break
        planner.feedback = "\n".join(f"- {r}" for r in report.reasons)
        problem.load_weights(res.params)                 # continue adjusting from the rejected state
        if budget_s and time.time() - started > budget_s:
            out.notes.append(f"지연시간 목표 {budget_s:.0f}s를 넘겨 재시도를 멈췄습니다.")
            break

    if best is not None:
        out.status = "proposed"
        out.proposed_t, out.proposed_metrics, out.proposed_guard = best
    else:
        log("[가드] 통과한 조정안이 없습니다 — 실현 가능성 탐색")
        out.feasibility = feasibility.probe(session, goals)
        if out.feasibility.get("feasible"):
            # Re-check the plan found by the search with the full guard (including institutional criteria); if it passes, present it as the adjusted plan
            t_f = np.asarray(out.feasibility["dwell_times"], dtype=float)
            m_f, rep_f = check(session, t_f, t_init)
            if rep_f.passed:
                out.status = "proposed"
                out.proposed_t, out.proposed_metrics, out.proposed_guard = t_f, m_f, rep_f
                out.notes.append("에이전트 반복에서는 통과안이 나오지 않아, 실현 가능성 탐색(OAR 가중치 "
                                 f"{out.feasibility.get('oar_weight'):g})이 찾은 계획을 조정안으로 제시합니다. "
                                 "모델이 만든 계획이 아닙니다.")
            else:
                out.notes.append("에이전트는 통과안을 만들지 못했고, 탐색이 찾은 계획은 기관 기준 검사를 "
                                 "통과하지 못했습니다. 조정안 없이 초기안만 제시합니다.")
        else:
            out.status = "infeasible"

    # --- record -------------------------------------------------------------
    if out.reasoning:
        known = planner.known + known_values(goals_text, rows, init_metrics)
        out.audit = numeric_audit("\n".join(out.reasoning), known)
    if renderer is not None:
        t_show = out.proposed_t if out.proposed_t is not None else t_init
        out.images["slices"] = renderer.png(t_show)
        from ..render import dvh_png as _dvh
        out.images["dvh"] = _dvh(fr, t_show, dvh_goals)
    elapsed = time.time() - started
    out.timing = {"total_s": round(elapsed, 1), "latency_budget_s": budget_s,
                  "within_budget": (elapsed <= budget_s) if budget_s else None,
                  "n_images_sent": planner.n_images_sent}
    out.notes += planner.notes
    out.llm = dict(getattr(client, "stats", None) or {})
    if toolbox is not None:
        out.tools = {"enabled": True, "rounds_allowed": planner.tool_rounds,
                     "unsupported": planner.tools_unsupported, "n_calls": planner.n_tool_calls,
                     "calls": [{"tool": x["tool"], "arguments": x["arguments"],
                                "result": x["result"][:1500]} for x in toolbox.log[:60]]}
    return out
