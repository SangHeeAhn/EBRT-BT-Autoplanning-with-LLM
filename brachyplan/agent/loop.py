"""Agent loop — repeat observe → analyze → update.

    theta_0 (initial weights)
    repeat:
        t       = optimize(problem with theta)      <- deterministic, convex, global optimum
        metrics = evaluate(t)                       <- uses only the kernel, so under 1 s
        score   = score_plan(metrics, goals)
        memory.add(...)
        if converged: break
        theta   = guard(planner.propose(...))       <- LLM (or heuristic)

In the end the **best plan recorded in memory** is returned. Because the best is used rather than
the last iteration, a bad proposal from the LLM along the way does not worsen the result.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from ..optim.objectives import OptimizationProblem
from ..optim.optimizer import optimize_dwell_times
from .evaluator import Goal, PlanScore, score_plan
from .memory import Memory, Step
from .planner import Planner, Proposal

KEY_METRICS = [("HR_CTV", "D90_Gy"), ("Bladder", "D2cm3_Gy"), ("Rectum", "D2cm3_Gy")]


@dataclass
class AgentResult:
    t: np.ndarray
    score: PlanScore
    metrics: dict
    params: dict
    memory: Memory
    iterations: int
    stop_reason: str
    elapsed_s: float
    llm_calls: int = 0
    llm_failures: int = 0
    n_reverts: int = 0
    revert_iterations: list[int] = field(default_factory=list)
    proposals: list[Proposal] = field(default_factory=list)
    # --- Time breakdown (seconds) -----------------------------------------
    # To prevent the misreading "the optimization is slow", split out where the time went.
    t_optimize_s: float = 0.0     # convex optimization (deterministic)
    t_evaluate_s: float = 0.0     # DVH evaluation + score
    t_propose_s: float = 0.0      # proposal (LLM call or heuristic)
    n_propose_calls: int = 0      # actual number of LLM calls (including retries)

    def timing_lines(self) -> list[str]:
        """Human-readable time breakdown table."""
        other = max(self.elapsed_s - self.t_optimize_s
                    - self.t_evaluate_s - self.t_propose_s, 0.0)
        rows = [("볼록 최적화", self.t_optimize_s),
                ("DVH 평가·점수", self.t_evaluate_s),
                (f"제안(LLM {self.n_propose_calls}회 호출)"
                 if self.n_propose_calls else "제안(휴리스틱)", self.t_propose_s),
                ("기타", other)]
        tot = self.elapsed_s or 1.0
        out = [f"  {'단계':<22}{'시간':>9}{'비중':>8}"]
        for name, v in rows:
            out.append(f"  {name:<22}{v:8.1f}s{v / tot * 100:7.1f}%")
        out.append(f"  {'합계':<22}{self.elapsed_s:8.1f}s{100.0:7.1f}%")
        if self.n_propose_calls and self.iterations:
            out.append(f"  → LLM 호출 평균 "
                       f"{self.t_propose_s / max(self.n_propose_calls, 1):.1f}s/회")
        return out


def _key_metrics(metrics: dict) -> dict:
    out = {}
    for s, m in KEY_METRICS:
        row = metrics.get(s)
        if row and m in row:
            out[f"{s}.{m.split('_')[0]}"] = float(row[m])
    return out


def run_agent(
    ctx,
    problem: OptimizationProblem,
    goals: list[Goal],
    planner: Planner,
    goals_text: str,
    max_iter: int = 12,
    patience: int = 4,
    target_score: float = 99.5,
    t0: np.ndarray | None = None,
    revert_margin: float = 2.0,
    trust_factor: float = 2.0,
    max_adjustments_when_ok: int = 3,
    verbose: bool = True,
    log=print,
    postprocess=None,
) -> AgentResult:
    """Run the agent loop.

    Regression recovery (revert_margin / trust_factor)
    ---------------------------------------
    Problem observed in real LLM runs: after obtaining a plan that met every mandatory goal,
    it reasoned "the OARs have margin, so let's push the target harder", moved the weights too far,
    wrecked the plan, and wasted the remaining iterations on recovery.

    Two countermeasures
      1) If the score drops by revert_margin or more below the best so far, **revert to the best
         parameters** and then take the next proposal. Do not build on a bad state.
      2) Once the mandatory goals are met, the weight change is limited to within trust_factor
         times the current value (planner.apply_trust_region).
    """
    memory = Memory()
    proposals: list[Proposal] = []
    started = time.time()
    stop_reason = "max_iter 도달"
    pending: Proposal | None = None
    status_note = ""
    revert_iterations: list[int] = []

    t_opt_total = t_eval_total = t_prop_total = 0.0
    n_prop_calls = 0

    for it in range(1, max_iter + 1):
        params_now = copy.deepcopy(problem.get_weights())

        _t = time.perf_counter()
        r = optimize_dwell_times(problem, t0=t0)
        if postprocess is not None:
            # [ebrtbt addition] Apply deterministic post-processing (e.g. target D90 normalization) to the optimization solution.
            r.t = np.asarray(postprocess(r.t), dtype=float)
        t_opt = time.perf_counter() - _t
        t_opt_total += t_opt

        _t = time.perf_counter()
        metrics = ctx.evaluate(r.t)
        sc = score_plan(metrics, goals)
        t_eval = time.perf_counter() - _t
        t_eval_total += t_eval

        memory.add(Step(
            iteration=it,
            params=params_now,
            score=sc.total,
            n_met=sc.n_met,
            n_goals=len(sc.results),
            hard_violations=list(sc.hard_violations),
            key_metrics=_key_metrics(metrics),
            reasoning=(pending.reasoning if pending else "초기 파라미터"),
            source=(pending.source if pending else "initial"),
            t=[float(x) for x in r.t],
        ))

        best = memory.best
        if verbose:
            log(f"  #{it:<2} score={sc.total:6.2f} ({sc.n_met}/{len(sc.results)})"
                f"{'  [필수위반]' if sc.hard_violations else ''}"
                f"  KKT={r.kkt_residual:.1e}"
                f"  best={best.score:.2f}@#{best.iteration}"
                f"  [최적화 {t_opt:.2f}s + 평가 {t_eval:.2f}s]")

        if sc.acceptable and sc.total >= target_score:
            stop_reason = f"목표 점수 {target_score} 도달"
            break
        if memory.stagnant_for() >= patience:
            stop_reason = f"{patience}회 연속 개선 없음"
            break
        if it == max_iter:
            break

        # --- Regression recovery -------------------------------------------------
        # Revert **only when we already hold a plan that meets every mandatory goal.**
        #
        # A score drop before convergence is part of the search. Reverting even then
        # (a) makes the deterministic planner repeat the same proposal and deadlock, and
        # (b) misses the better solution that would have been reached through the drop.
        # Measured: with unconditional reverting, a run that used to reach 99.86 stopped at 91.22.
        #
        # After reverting, base is acceptable, so the trust region (2x limit) applies.
        # The next proposal therefore has a different step size from the last one and the deadlock is broken.
        status_note = ""
        base_score = sc
        regressed = best.acceptable_step and (
            not sc.acceptable or sc.total < best.score - revert_margin
        )
        if best.iteration != it and regressed:
            problem.load_weights(best.params)
            params_now = copy.deepcopy(problem.get_weights())
            base_metrics = ctx.evaluate(np.asarray(best.t, dtype=float))
            base_score = score_plan(base_metrics, goals)
            metrics = base_metrics
            revert_iterations.append(it)
            status_note = (
                f"직전 변경으로 점수가 {best.score:.1f} -> {sc.total:.1f} 로 "
                f"떨어졌습니다. 그 변경은 되돌렸고, 지금은 최고 기록"
                f"(#{best.iteration}) 상태입니다. 같은 방향으로 다시 크게 움직이지 "
                f"마십시오. 더 작은 폭으로 시도하거나 다른 항목을 건드리십시오."
            )
            if verbose:
                log(f"      [복구] #{best.iteration} 파라미터로 되돌림 "
                    f"({sc.total:.1f} -> {best.score:.1f})")

        # if the mandatory goals are met, narrow both the change size and the number of items
        ok_now = base_score.acceptable
        max_change = trust_factor if ok_now else 0.0
        max_adj = max_adjustments_when_ok if ok_now else 0

        _t = time.perf_counter()
        if planner.client is not None and not getattr(planner, "llm_disabled", False):
            # so the log does not look frozen while waiting for the response
            print(f"      LLM 제안 요청 중… (응답 대기 최대 {planner.client.timeout_s:.0f}s)",
                  flush=True)
        pending = planner.propose(
            score=base_score,
            metrics=metrics,
            current_params=params_now,
            goals_text=goals_text,
            history_text=memory.prompt_text(),
            iteration=it,
            max_iter=max_iter,
            status_note=status_note,
            max_change_factor=max_change,
            max_adjustments=max_adj,
        )
        t_prop = time.perf_counter() - _t
        t_prop_total += t_prop
        n_prop_calls += pending.n_calls
        proposals.append(pending)
        if verbose:
            tag = "LLM" if pending.source == "llm" else "휴리스틱"
            # Two calls means the schema attempt failed and was retried — that one call is
            # a complete waste with reasoning models. Leave it visible.
            extra = (f" ({pending.n_calls}회 호출)" if pending.n_calls > 1 else "")
            log(f"      [{tag} {t_prop:.1f}s{extra}] {pending.reasoning[:120]}")
            for n in pending.clipped:
                log(f"      [안전장치] {n}")

        if not pending.params:
            stop_reason = "더 제안할 조정이 없음"
            break
        try:
            problem.set_weights(pending.params)
        except (KeyError, ValueError) as e:
            # if it is rejected even after passing sanitize, discard that proposal and continue
            if verbose:
                log(f"      [안전장치] 제안 거부: {e}")
            pending = None

    best = memory.best
    assert best is not None
    t_best = np.asarray(best.t, dtype=float)
    metrics_best = ctx.evaluate(t_best)
    score_best = score_plan(metrics_best, goals)

    client = planner.client
    return AgentResult(
        t=t_best,
        score=score_best,
        metrics=metrics_best,
        params=best.params,
        memory=memory,
        iterations=len(memory),
        stop_reason=stop_reason,
        elapsed_s=time.time() - started,
        llm_calls=(client.n_calls if client else 0),
        llm_failures=planner.failures,
        n_reverts=len(revert_iterations),
        revert_iterations=revert_iterations,
        t_optimize_s=t_opt_total,
        t_evaluate_s=t_eval_total,
        t_propose_s=t_prop_total,
        n_propose_calls=n_prop_calls,
        proposals=proposals,
    )
