"""LLM model comparison — on the same cases and conditions, swap only the model and compare the dwell time adjustment results.

Goals, optimizer and guard are identical for every model; only the model that sets the optimization conditions (weights) differs.
The rule-based planner (no LLM) is run alongside as the baseline. Items compared:

  * pass        : did the plan made by that model pass the guard (plans found by the search instead are not counted)
  * aims met    : among the evaluated constraints, the number satisfied up to aim, and the number of limit violations
  * dose        : HR_CTV D90 total EQD2, the smallest margin to limit left by the OAR D2cm³ values
  * cost        : number of LLM calls, elapsed time
  * explanation : whether a Korean explanation exists, the number of dose figures in the explanation that have no source

Ranking is by (number of cases passed, total aims met, fewer total limit violations first, shorter time first).
With few cases the differences may be due to chance, so run several times with --repeat.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

from .agent import plan_fraction
from .guard import NOT_EVALUATED, OK, REJECT

BASELINE = "규칙 기반 (LLM 없음)"


def summarize(o) -> dict:
    """Reduce one PlanOutcome to one row of the comparison table."""
    n_llm = sum(a.get("llm_proposals", 0) for a in o.attempts)
    n_fallback = sum(a.get("fallback_proposals", 0) for a in o.attempts)
    by_model = bool(o.status == "proposed" and o.attempts and o.attempts[-1]["verdict"] != "reject")
    # If an LLM arm had not a single model proposal (the first optimization already met the goals, or the model failed every time), it is not the model's plan
    model_driven = bool(by_model and n_llm > 0)
    g = o.proposed_guard if o.proposed_guard is not None else o.initial_guard
    rows = [r for r in g.rows if r.status != NOT_EVALUATED and r.projection is not None]
    total = {r.constraint.key: float(r.projection.total) for r in rows}
    margins = [float(r.constraint.limit - r.projection.total) for r in rows
               if r.constraint.kind != "min" and r.constraint.limit is not None
               and r.constraint.metric == "D2cm3_Gy"]
    text = "\n".join(o.reasoning)
    # When no plan passed: among the plans the model tried, the one that violates limits the least (quality of the trade-off)
    tried = [a for a in o.attempts if "limit_excess_gy" in a]
    best_try = min(tried, key=lambda a: (a["limits_violated"], a["limit_excess_gy"], -a["aims_met"])) if tried else None
    from .agent.orchestrator import attempt_stats
    init = attempt_stats(o.initial_guard)
    return {
        "best_attempt": ({k: best_try[k] for k in ("limits_violated", "limit_excess_gy", "aims_met", "violated", "totals")}
                         if best_try else None),
        "initial": {k: init[k] for k in ("limits_violated", "limit_excess_gy", "aims_met", "violated")},
        "status": o.status, "by_model": by_model,
        # model_driven: a passing plan in which model proposals were actually applied. model_only: no rule-substituted proposals mixed in
        "model_driven": model_driven, "model_only": bool(model_driven and n_fallback == 0),
        "passed": bool(by_model and g.verdict != "reject"),
        "verdict": g.verdict if o.proposed_guard is not None else None,
        "initial_verdict": o.initial_guard.verdict,
        "aims_met": sum(r.status == OK for r in rows), "limits_violated": sum(r.status == REJECT for r in rows),
        "n_constraints": len(rows),
        "hr_ctv_d90": total.get("HR_CTV.D90_Gy"),
        "min_oar_margin_gy": round(min(margins), 2) if margins else None,
        "totals": {k: round(v, 2) for k, v in total.items()},
        "llm_calls": sum(a.get("llm_calls", 0) for a in o.attempts), "attempts": len(o.attempts),
        # Number of proposals the model actually made, and number the rules made instead because the model failed. If many were substituted,
        # the plan is effectively a rule-based result (pass/fail alone cannot tell them apart).
        "llm_proposals": sum(a.get("llm_proposals", 0) for a in o.attempts),
        "fallback_proposals": sum(a.get("fallback_proposals", 0) for a in o.attempts),
        "llm": {k: v for k, v in (getattr(o, "llm", None) or {}).items()},
        "tool_calls": int((getattr(o, "tools", None) or {}).get("n_calls", 0)),
        "tools_unsupported": bool((getattr(o, "tools", None) or {}).get("unsupported", False)),
        "time_s": o.timing.get("total_s"),
        "korean": bool(re.search(r"[가-힣]", text)) if text else None,
        "unsourced_numbers": (o.audit or {}).get("n_unmatched"),
        "reasoning": [r for r in o.reasoning if r][-1:] if o.reasoning else [],
        "notes": list(o.notes)[-3:],
    }


def rank(rows: list[dict]) -> list[dict]:
    """Per-model totals and ranking. rows: {"model", "case", ...summarize()}."""
    out = []
    for m in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == m and not r.get("error")]
        n = len(rs)
        times = [r["time_s"] for r in rs if r["time_s"] is not None]
        d90 = [r["hr_ctv_d90"] for r in rs if r["passed"] and r["hr_ctv_d90"] is not None]
        out.append({
            "model": m, "runs": n, "errors": sum(1 for r in rows if r["model"] == m and r.get("error")),
            "passed": sum(r["passed"] for r in rs),
            "pass_rate": round(sum(r["passed"] for r in rs) / max(1, sum(1 for r in rows if r["model"] == m)), 3),
            "model_driven": sum(bool(r.get("model_driven")) for r in rs),
            "model_only": sum(bool(r.get("model_only")) for r in rs),
            "aims_met": sum(r["aims_met"] for r in rs if r["passed"]),
            "limits_violated": sum(r["limits_violated"] for r in rs),
            "mean_hr_ctv_d90": round(sum(d90) / len(d90), 1) if d90 else None,
            "llm_calls": sum(r["llm_calls"] for r in rs),
            "mean_time_s": round(sum(times) / len(times), 1) if times else None,
            "korean_runs": sum(1 for r in rs if r["korean"]),
            "llm_proposals": sum(r.get("llm_proposals", 0) for r in rs),
            "fallback_proposals": sum(r.get("fallback_proposals", 0) for r in rs),
            "failed_calls": sum(sum((r.get("llm") or {}).get(k, 0) for k in ("timeout", "empty", "error")) for r in rs),
            "truncated_calls": sum((r.get("llm") or {}).get("truncated", 0) for r in rs),
            "tool_calls": sum(r.get("tool_calls", 0) for r in rs),
            "reasoning_tokens": sum((r.get("llm") or {}).get("reasoning_tokens", 0) for r in rs),
            "completion_tokens": sum((r.get("llm") or {}).get("completion_tokens", 0) for r in rs),
            # For runs with no passing plan, the mean amount by which the best plan the model tried exceeded limits [Gy]
            "mean_excess_when_failed_gy": (lambda v: round(sum(v) / len(v), 2) if v else None)(
                [r["best_attempt"]["limit_excess_gy"] for r in rs if not r["passed"] and r.get("best_attempt")]),
        })
    # The baseline runs once and models run repeat times, so compare by rate rather than count (errored runs count as failures)
    order = sorted(out, key=lambda x: (-x["pass_rate"], -x["aims_met"] / max(1, x["passed"]),
                                       x["mean_excess_when_failed_gy"] if x["mean_excess_when_failed_gy"] is not None else 0.0,
                                       x["limits_violated"],
                                       x["mean_time_s"] if x["mean_time_s"] is not None else 1e9))
    for i, x in enumerate(order, start=1):
        x["rank"] = i
    return order


def compare(sessions: list, models: list[str], make_cfg, arm: str = "vlm", repeat: int = 1,
            baseline: bool = True, log=print, progress=None, arms: list[str] | None = None,
            checkpoint=None, case_numbers: list[int] | None = None) -> dict:
    """Adjust each fraction of sessions with every model and compare.

    make_cfg(model) -> Config : a config set up to use that model.
    progress(done, total, text) : progress notification (optional).
    """
    if len(models) < 2:
        raise ValueError("비교하려면 모델을 2개 이상 지정해야 합니다")
    arms = list(arms) if arms else [arm]
    tag = (lambda m, a: f"{m} · {a}") if len(arms) > 1 else (lambda m, a: m)
    jobs = [(s, m, a, i) for s in sessions
            for m, a in ([(BASELINE, "rule")] if baseline else []) + [(m, a) for m in models for a in arms]
            for i in range(1 if m == BASELINE else repeat)]
    numbers = case_numbers or list(range(1, len(sessions) + 1))
    rows, t0 = [], time.time()
    for n, (s, m0, a, i) in enumerate(jobs):
        m = m0 if m0 == BASELINE else tag(m0, a)
        case = s.layout.name
        if progress:
            progress(n, len(jobs), f"{m} ({n + 1}/{len(jobs)})")
        row = {"case": case, "fraction": s.fraction.index, "model": m, "repeat": i + 1,
               "arm": a, "base_model": m0}
        try:
            if m != BASELINE:
                try:
                    s.cfg = make_cfg(m0, i)
                except TypeError:
                    s.cfg = make_cfg(m0)
                row["temperature"] = s.cfg.get("llm", "temperature")
                row["seed"] = s.cfg.get("llm", "seed")
            s.fraction.last_t = None                       # do not continue from the previous run's plan
            o = plan_fraction(s, arm=row["arm"], log=lambda *a, **k: None,
                              clinical_context=str(s.layout.meta.get("clinical_context", "")))
            row.update(summarize(o))
            if m != BASELINE and o.model == "-":
                # Could not connect to the LLM server, so it was solved rule-based. This is not the model's result, so count it as an error.
                raise RuntimeError("LLM 서버에 연결하지 못해 이 모델로 실행하지 못했습니다")
        except Exception as e:                             # even if one model fails, the rest continue
            row.update({"error": f"{type(e).__name__}: {e}"[:300], "passed": False, "by_model": False,
                        "aims_met": 0, "limits_violated": 0, "llm_calls": 0, "time_s": None,
                        "hr_ctv_d90": None, "korean": None, "status": "error"})
        rows.append(row)
        if checkpoint:
            checkpoint(rows)
        log(f"[{n + 1}/{len(jobs)}] 케이스 {numbers[sessions.index(s)]} · {m} #{i + 1}: {row['status']}"
            + (f", aim {row['aims_met']}/{row.get('n_constraints', 0)}, {row['time_s']} s" if not row.get("error") else ""))
    if progress:
        progress(len(jobs), len(jobs), "완료")
    ranking = rank(rows)
    llm_rank = [x for x in ranking if x["model"] != BASELINE]
    from ebrtbt.version import code_version
    return {"created": datetime.now().isoformat(timespec="seconds"), "code": code_version(), "arm": "+".join(arms), "repeat": repeat,
            "arms": arms, "case_numbers": numbers,
            "models": [tag(m, a) for m in models for a in arms], "cases": [{"case": s.layout.name, "fraction": s.fraction.index} for s in sessions],
            "rows": rows, "ranking": ranking, "best": llm_rank[0]["model"] if llm_rank else None,
            "elapsed_s": round(time.time() - t0, 1)}


def save(result: dict, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1, ensure_ascii=False)
    p = folder / f"{result['created'].replace(':', '').replace('-', '')}.json"
    p.write_text(text, encoding="utf-8")
    (folder / "latest.json").write_text(text, encoding="utf-8")
    return p


def format_table(result: dict) -> str:
    """Console summary. Cases are written by number only (patient IDs are not printed)."""
    nums = result.get("case_numbers") or list(range(1, len(result["cases"]) + 1))
    idx = {c["case"]: nums[i] for i, c in enumerate(result["cases"])}
    lines = [f"{'순위':<4}{'모델':<34}{'통과':>6}{'aim':>6}{'limit위반':>9}{'D90':>7}{'호출':>6}{'시간(s)':>9}{'한글':>6}"
             f"{'모델제안':>8}{'대신':>6}{'실패':>6}{'잘림':>6}{'사고%':>7}",
             "-" * 121]
    for x in result["ranking"]:
        lines.append(f"{x['rank']:<5}{x['model'][:32]:<34}{x['passed']}/{x['runs']:<4}{x['aims_met']:>6}{x['limits_violated']:>9}"
                     f"{x['mean_hr_ctv_d90'] if x['mean_hr_ctv_d90'] is not None else '-':>7}{x['llm_calls']:>6}"
                     f"{x['mean_time_s'] if x['mean_time_s'] is not None else '-':>9}{x['korean_runs']:>6}"
                     f"{x.get('llm_proposals', 0):>8}{x.get('fallback_proposals', 0):>6}{x.get('failed_calls', 0):>6}"
                     f"{x.get('truncated_calls', 0):>6}"
                     f"{round(100 * x['reasoning_tokens'] / x['completion_tokens']) if x.get('completion_tokens') else '-':>7}")
    lines.append("  모델제안 = 모델이 낸 제안 수, 대신 = 모델이 실패해 규칙이 대신 낸 제안 수, 실패 = 실패한 호출,")
    lines.append("  잘림 = 토큰 한도에서 끊긴 응답, 사고% = 출력 토큰 중 사고(reasoning) 비율")
    lines.append("")
    for r in result["rows"]:
        if r.get("error"):
            lines.append(f"  케이스 {idx[r['case']]} · {r['model'][:30]}: 오류 {r['error'][:80]}")
        else:
            lines.append(f"  케이스 {idx[r['case']]} · {r['model'][:30]:<32} {r['status']:<13}"
                         f"{'모델 계획' if r['by_model'] else '-':<8} aim {r['aims_met']}/{r['n_constraints']} "
                         f"D90 {r['hr_ctv_d90'] if r['hr_ctv_d90'] is None else round(r['hr_ctv_d90'], 1)} "
                         f"여유 {r['min_oar_margin_gy']} 호출 {r['llm_calls']} "
                         f"(모델 {r.get('llm_proposals', 0)}, 대신 {r.get('fallback_proposals', 0)}) {r['time_s']} s"
                         + (f" | 최선 시도: limit 위반 {r['best_attempt']['limits_violated']}건, 초과 {r['best_attempt']['limit_excess_gy']} Gy"
                            f" (초기안 {r['initial']['limits_violated']}건, {r['initial']['limit_excess_gy']} Gy)"
                            if not r["passed"] and r.get("best_attempt") else ""))
    if result.get("best"):
        lines.append(f"\nLLM 모델 중 1위: {result['best']} (전체 순위는 위 표. 규칙 기반 기준선 포함)")
    return "\n".join(lines)
