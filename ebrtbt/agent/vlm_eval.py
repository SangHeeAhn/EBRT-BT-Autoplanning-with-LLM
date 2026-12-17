"""VLM evaluator experiment (research stage 4) — check the model's constraint judgments against the guard.

The same plan is asked about with three kinds of input.
  text  : metric table only
  image : DVH and dose figures only (no numeric table)
  both  : table + figures
The model answers a per-constraint verdict (ok / warn_aim / reject_limit) and this fraction's metric values,
and the agreement rate and numeric error against the guard's deterministic result are reported. The model's
answers here are only the subject of evaluation and are not used for any decision.
"""

from __future__ import annotations

import base64

from ..budget import budget_table, fraction_goals
from ..guard import NOT_EVALUATED
from .orchestrator import check

MODES = ("text", "image", "both")
STATUSES = ["ok", "warn_aim", "reject_limit"]

SYSTEM = """당신은 자궁경부암 근접치료 계획을 검토하는 의학물리사입니다.
주어진 자료만 보고, 각 제약에 대해 이 계획이 남은 fraction에 반복될 때
EBRT+BT 총 EQD2 제약을 지키는지 판정하십시오.
  ok           aim과 limit을 모두 충족
  warn_aim     limit은 충족하지만 planning aim 미달/초과
  reject_limit limit 위반
value_gy에는 이번 fraction의 해당 지표값(물리선량 Gy)을 적으십시오.
자료에서 읽을 수 없으면 추측하지 말고 가장 가까운 판독값을 적으십시오."""


def _schema(keys: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "judgements": {"type": "array", "items": {
                "type": "object",
                "properties": {"constraint": {"type": "string", "enum": keys},
                               "status": {"type": "string", "enum": STATUSES},
                               "value_gy": {"type": "number"}},
                "required": ["constraint", "status", "value_gy"],
                "additionalProperties": False}},
            "overall": {"type": "string", "enum": ["pass", "pass_with_warnings", "reject"]},
        },
        "required": ["judgements", "overall"], "additionalProperties": False,
    }


def evaluate_plan_with_model(session, t, client, mode: str = "both",
                             use_schema: bool = True) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode는 {MODES} 중 하나")
    fr, cfg, course = session.fraction, session.cfg, session.course
    metrics, report = check(session, t)
    goals, rows = fraction_goals(cfg, course, session.basis, set(fr.ctx.masks))
    truth = {r.constraint.key: r for r in report.rows
             if r.status != NOT_EVALUATED and r.constraint.metric != "point_Gy"}
    keys = list(truth)

    text = (f"치료 경과: {course.describe()}\n\n"
            f"## 이번 fraction 기준선 (총 EQD2 제약을 fraction당 물리선량으로 환산)\n"
            f"{budget_table(rows)}\n\n판정할 제약: {', '.join(keys)}\n")
    if mode in ("text", "both"):
        text += "\n## 이번 fraction 지표 (물리선량 Gy)\n" + "\n".join(
            f"  {k}: {truth[k].projection.current_physical:.2f}" for k in keys)
    content: str | list = text
    if mode in ("image", "both"):
        from ..render import SliceRenderer, dvh_png
        pngs = [dvh_png(fr, t, goals), SliceRenderer(session).png(t)]
        content = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(p).decode("ascii")}}
            for p in pngs]
    if not use_schema:
        text_fmt = ('\n\nJSON 객체 하나만 출력: {"judgements": [{"constraint": "<제약>", '
                    '"status": "ok|warn_aim|reject_limit", "value_gy": <숫자>}], '
                    '"overall": "pass|pass_with_warnings|reject"}')
        if isinstance(content, list):
            content[0]["text"] += text_fmt
        else:
            content += text_fmt

    res = client.chat([{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": content}],
                      json_schema=_schema(keys) if use_schema else None,
                      schema_name="constraint_review")
    raw = res.json()
    answers = {j.get("constraint"): j for j in raw.get("judgements", []) if isinstance(j, dict)}

    items, n_ok, abs_err = [], 0, []
    tp = fp = fn = 0                                   # limit violation detection
    for k in keys:
        r = truth[k]
        a = answers.get(k)
        got = a.get("status") if a else None
        agree = got == r.status
        n_ok += agree
        if a and isinstance(a.get("value_gy"), (int, float)):
            abs_err.append(abs(float(a["value_gy"]) - r.projection.current_physical))
        t_rej, m_rej = r.status == "reject_limit", got == "reject_limit"
        tp += t_rej and m_rej
        fp += (not t_rej) and m_rej
        fn += t_rej and not m_rej
        items.append({"constraint": k, "truth": r.status, "model": got, "agree": bool(agree),
                      "truth_value_gy": round(r.projection.current_physical, 3),
                      "model_value_gy": a.get("value_gy") if a else None})
    return {
        "mode": mode, "model": res.model, "elapsed_s": round(res.elapsed_s, 1),
        "n_constraints": len(keys), "agreement": n_ok / len(keys) if keys else None,
        "value_mae_gy": (sum(abs_err) / len(abs_err)) if abs_err else None,
        "limit_violation": {"tp": int(tp), "fp": int(fp), "fn": int(fn)},
        "overall_truth": report.verdict, "overall_model": raw.get("overall"),
        "items": items,
    }
