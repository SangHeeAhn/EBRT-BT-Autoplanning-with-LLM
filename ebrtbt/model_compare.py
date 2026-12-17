"""LLM 모델 비교 — 같은 케이스·같은 조건에서 모델만 바꿔 dwell time 조정 결과를 견준다.

목표·최적화기·가드는 모든 모델에 똑같고, 최적화 조건(가중치)을 정하는 모델만 다르다.
기준선으로 규칙 기반(LLM 없음)을 함께 돌린다. 비교 항목:

  * 통과     : 그 모델이 만든 계획이 가드를 통과했는가 (탐색이 대신 찾은 계획은 세지 않는다)
  * aim 충족 : 평가된 제약 가운데 aim까지 만족한 개수, limit 위반 개수
  * 선량     : HR_CTV D90 총 EQD2, OAR D2cm³가 limit까지 남긴 여유의 최솟값
  * 비용     : LLM 호출 수, 걸린 시간
  * 설명     : 한글 설명 유무, 설명에 나온 선량 숫자 중 출처 없는 것의 수

순위는 (통과한 케이스 수, aim 충족 합계, limit 위반 합계가 적은 순, 시간이 짧은 순)으로 매긴다.
케이스 수가 적으면 차이가 우연일 수 있으므로 --repeat로 여러 번 돌려 본다.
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
    """PlanOutcome 하나를 비교표 한 줄로 줄인다."""
    n_llm = sum(a.get("llm_proposals", 0) for a in o.attempts)
    n_fallback = sum(a.get("fallback_proposals", 0) for a in o.attempts)
    by_model = bool(o.status == "proposed" and o.attempts and o.attempts[-1]["verdict"] != "reject")
    # LLM 방식에서 모델 제안이 한 건도 없었다면(첫 최적화가 이미 충족, 또는 모델이 전부 실패) 모델의 계획이 아니다
    model_driven = bool(by_model and n_llm > 0)
    g = o.proposed_guard if o.proposed_guard is not None else o.initial_guard
    rows = [r for r in g.rows if r.status != NOT_EVALUATED and r.projection is not None]
    total = {r.constraint.key: float(r.projection.total) for r in rows}
    margins = [float(r.constraint.limit - r.projection.total) for r in rows
               if r.constraint.kind != "min" and r.constraint.limit is not None
               and r.constraint.metric == "D2cm3_Gy"]
    text = "\n".join(o.reasoning)
    # 통과안이 없을 때: 모델이 시도한 계획 가운데 limit을 가장 덜 어긴 것 (절충의 질)
    tried = [a for a in o.attempts if "limit_excess_gy" in a]
    best_try = min(tried, key=lambda a: (a["limits_violated"], a["limit_excess_gy"], -a["aims_met"])) if tried else None
    from .agent.orchestrator import attempt_stats
    init = attempt_stats(o.initial_guard)
    return {
        "best_attempt": ({k: best_try[k] for k in ("limits_violated", "limit_excess_gy", "aims_met", "violated", "totals")}
                         if best_try else None),
        "initial": {k: init[k] for k in ("limits_violated", "limit_excess_gy", "aims_met", "violated")},
        "status": o.status, "by_model": by_model,
        # model_driven: 모델 제안이 실제로 반영된 통과안. model_only: 규칙이 대신 낸 제안이 섞이지 않음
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
        # 모델이 실제로 낸 제안 수와, 모델이 실패해 규칙이 대신 낸 제안 수. 대신 낸 것이 많으면
        # 그 계획은 사실상 규칙 기반의 결과다 (통과 여부만으로는 구별되지 않는다).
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
    """모델별 합계와 순위. rows: {"model", "case", ...summarize()}."""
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
            # 통과안이 없던 실행에서, 모델이 시도한 최선안이 limit을 넘긴 양의 평균 [Gy]
            "mean_excess_when_failed_gy": (lambda v: round(sum(v) / len(v), 2) if v else None)(
                [r["best_attempt"]["limit_excess_gy"] for r in rs if not r["passed"] and r.get("best_attempt")]),
        })
    # 기준선은 1회, 모델은 repeat회 돌므로 횟수가 아니라 비율로 견준다 (오류 난 실행은 실패로 센다)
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
    """sessions의 각 fraction을 모델마다 조정해 비교한다.

    make_cfg(model) -> Config : 그 모델을 쓰도록 만든 설정.
    progress(done, total, text) : 진행 상황 알림 (선택).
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
            s.fraction.last_t = None                       # 앞 실행의 계획에서 이어 가지 않는다
            o = plan_fraction(s, arm=row["arm"], log=lambda *a, **k: None,
                              clinical_context=str(s.layout.meta.get("clinical_context", "")))
            row.update(summarize(o))
            if m != BASELINE and o.model == "-":
                # LLM 서버에 연결하지 못해 규칙 기반으로 풀렸다. 이 모델의 결과가 아니므로 오류로 센다.
                raise RuntimeError("LLM 서버에 연결하지 못해 이 모델로 실행하지 못했습니다")
        except Exception as e:                             # 한 모델이 실패해도 나머지는 계속한다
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
    """콘솔용 요약. 케이스는 번호로만 적는다 (환자 ID를 찍지 않는다)."""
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
