"""오케스트레이터 — 에이전트 루프와 가드를 묶는다.

    목표(남은 여유 -> 이번 fraction 물리선량)
      -> 에이전트 루프 (모델이 가중치 조정, 최적화기가 dwell time 계산)
      -> 가드: dwell time에서 지표를 **다시 계산해** 검사
           통과  -> 조정안을 초기안과 나란히 의사에게
           거절  -> 사유를 모델에 돌려주고 재시도 (정해진 횟수까지)
           끝내 거절 -> 실현 가능성 탐색, 조정안 없이 초기안만 의사에게

최종 통과 여부는 모델이 아니라 이 모듈이 정한다.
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
    llm: dict = field(default_factory=dict)                      # LLM 호출 통계 (TrackedClient.stats)
    images: dict = field(default_factory=dict, repr=False)      # 이름 -> png bytes (최종 계획의 그림)
    # 모델에 실제로 보낸 그림, 호출 순서대로: {"call", "attempt", "slices": png, "dvh": png}.
    # keep_sent_images=True일 때만 채운다 (호출마다 수백 kB라 모델 비교에서는 쌓지 않는다)
    sent_images: list = field(default_factory=list, repr=False)
    tools: dict = field(default_factory=dict)                    # 계획 조회 도구 사용 기록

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
    """목표를 줄 수 있는 이름: 윤곽이 있는 구조물 + 설정에서 최적화 목표로 켠 OAR 기준점."""
    fr = session.fraction
    points = set(session.cfg.get("agent", "point_objectives", None) or []) & set(fr._points)
    return set(fr.ctx.masks) | points


def build_problem(session, goals, voxel_guided: bool):
    """목표에서 최적화 문제를 만든다. voxel 배경이 있으면 OAR 상한을 복셀별로 준다."""
    fr, cfg = session.fraction, session.cfg
    bt = cfg.section("bt")
    available = set(fr.ctx.masks)
    objectives = objectives_from_goals(goals, PRIMARY, SECONDARY, available=available)
    # 기준점 목표 (agent.point_objectives): 구조물과 같은 꼴의 벌점을 기준점 선량에 건다.
    # 점이 한두 개라 구조물처럼 평균에 희석되지 않는다.
    point_objs = [o for o in objectives_from_goals(
        [g for g in goals if g.metric == "point_Gy"], PRIMARY, SECONDARY,
        available=goal_structures(session) - available)]
    have = {o.name for o in objectives}
    for name in dict.fromkeys(g.structure for g in goals):      # 손잡이용 비활성 objective
        if name in have or name not in available:
            continue
        mins = [g.limit for g in goals if g.structure == name and g.kind == "min"]
        maxs = [g.limit for g in goals if g.structure == name and g.kind == "max"]
        objectives.append(StructureObjective(
            name=name, dose_min=max(mins) if mins else None,
            dose_max=min(maxs) if maxs and not mins else None))
    problem = make_problem(fr.ctx, objectives, t_max=float(bt.get("t_max_s", 200.0)),
                           lam_smooth=float(bt.get("lam_smooth", 0.05)))
    for o in point_objs:                 # 기준점 kernel은 ctx.kernels에 넣지 않는다 (DVH 계산에 섞이지 않게)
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
    """표적 D90이 aim 상한을 넘으면 dwell time 전체를 줄여 aim 범위 가운데로 맞춘다.

    선량은 dwell time에 선형이므로 균일 배율로 D90을 정확히 맞출 수 있고, 그만큼
    모든 OAR 선량이 함께 내려간다. 줄이는 방향으로만 작동한다 (올리지 않는다).

    줄이더라도 다른 표적의 필수 하한(예: GTV D98 limit)은 깨지 않는다. 이 조건이 없으면
    에이전트가 GTV 가중치를 올려 얻은 선량을 이 단계가 그대로 되돌려, 조정을 아무리 해도
    결과가 초기안과 거의 같아진다 (실측: 가중치 0 -> 20000에 GTV D98 89.1 -> 89.5 Gy).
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
        for g in floors:                       # 필수 하한을 지키는 가장 작은 배율
            x = (m.get(g.structure) or {}).get(g.metric)
            if x and x > 0:
                s = max(s, 1.005 * g.limit / x)
        return np.asarray(t, dtype=float) * s if s < 1.0 else t
    return normalize


def _reference(session, t) -> dict:
    """가드 보고서 옆에 붙일 참고값 (voxel 누적, 합산 기준 비교)."""
    ref = {"dvh_bases": compare_bases(session.cfg, session.course, session.fraction.evaluate(t))}
    if session.background is not None:
        ref["voxel"] = voxel_metrics(session.fraction.ctx, t, session.background,
                                     session.course, session.cfg)
    return ref


def check(session, t, t_initial=None) -> tuple[dict, GuardReport]:
    """dwell time에서 지표를 다시 계산해 가드에 넣는다 (모델 출력에 의존하지 않는다)."""
    metrics = session.fraction.evaluate(t)
    report = validate_plan(metrics, session.course, session.cfg, session.basis,
                           dwell_times=t, initial_dwell_times=t_initial,
                           reference=_reference(session, t))
    return metrics, report


def attempt_stats(report) -> dict:
    """가드 보고서에서 절충의 질을 보는 숫자: limit 위반 수와 초과량, aim 충족 수, 무엇을 어겼는가."""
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
    dvh_goals = [g for g in goals if g.metric != "point_Gy"]          # DVH 그림에는 구조물 목표만
    goals_text = "\n".join(f"  - {g.describe()}  [{g.label}]" for g in goals)
    log(f"[경과] {course.describe()}")
    log("[이번 fraction 목표]\n" + budget_table(rows))
    log("[초기안 검증]\n" + init_guard.table())

    out = PlanOutcome(arm=arm, model="-", status="initial_only", initial_t=t_init,
                      initial_metrics=init_metrics, initial_guard=init_guard,
                      budget_rows=rows, notes=list(session.notes))

    # --- 플래너 -------------------------------------------------------------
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

    current = {"attempt": 1}                     # 지금 몇 번째 가드 시도인가 (보낸 그림 기록용)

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
        # 계획 조회 도구 (MCP 형태): 모델이 중요 지점·민감도를 보고, 조정안을 미리 돌려 본다
        from .plan_tools import PlanToolbox
        toolbox = PlanToolbox(session, problem, goals, normalizer)
    planner = ComboPlanner(client, structures, images=(arm == "vlm"),
                           context_provider=context,
                           image_provider=images if renderer is not None else None,
                           toolbox=toolbox, tool_rounds=int(ag.get("tool_rounds", 2)),
                           seed=llm.get("seed", 0), use_schema=bool(llm.get("use_schema", True)))

    # --- 에이전트 루프 + 가드 -----------------------------------------------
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
            # 제안을 낸 주체: 모델이 낸 것과, 모델이 실패해 규칙(휴리스틱)이 대신 낸 것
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
        problem.load_weights(res.params)                 # 거절된 상태에서 이어서 조정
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
            # 탐색이 찾은 계획을 전체 가드(기관 기준 포함)로 다시 검사해, 통과하면 조정안으로 낸다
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

    # --- 기록 ---------------------------------------------------------------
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
