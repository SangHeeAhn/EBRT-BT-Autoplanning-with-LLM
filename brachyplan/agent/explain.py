"""Scenario difference explanation — written by the LLM, falling back to template sentences on failure.

The explanation is only **reference text for the planner to read** and is not used in any calculation.
All numbers are values computed by the code; the LLM merely puts them into sentences.
"""

from __future__ import annotations

from .lm_client import LMStudioError

SYSTEM = (
    "당신은 근접치료 의학물리사를 돕는 보조자입니다. 아래는 같은 환자·같은 dwell "
    "위치에 대해 목적함수 설정만 달리한 치료계획 시나리오들의 DVH 지표입니다. "
    "플래너가 하나를 고를 수 있도록, 각 시나리오가 무엇을 우선하고 무엇을 "
    "희생하는지 한국어로 간결하게 설명하십시오. 규칙: 숫자는 주어진 값만 인용하고 "
    "새 숫자를 만들지 마십시오. 어느 시나리오를 추천한다고 말하지 마십시오. "
    "시나리오당 1~2문장, 전체 6문장 이내. 마크다운·제목 없이 문단으로만."
)


def _row(s: dict, target: str) -> str:
    m = s["metrics"]
    parts = [f"{s['key']} {s['name']}: score {s['score']:.1f}, "
             f"필수 {'충족' if s['hard_ok'] else '위반(' + '; '.join(s['hard_violations']) + ')'}"]
    if target in m and "D90_Gy" in m[target]:
        parts.append(f"{target} D90 {m[target]['D90_Gy']:.3f} Gy")
    for name, row in m.items():
        if "D2cm3_Gy" in row:
            parts.append(f"{name} D2cm3 {row['D2cm3_Gy']:.3f}")
    parts.append(f"총 {s['total_time_s']:.1f} s")
    return ", ".join(parts)


def template_explanation(scenarios: list[dict], target: str) -> str:
    """Fixed sentences used without an LLM."""
    txt = {
        "S1": "표적 커버리지를 임상 plan과 같게 두고 OAR만 낮춘 계획입니다.",
        "S2": "표적 D90을 프로토콜 필수 하한에 맞춰 OAR 선량을 가장 많이 줄인 계획입니다.",
        "S3": "모든 OAR 필수 상한을 지키는 범위에서 표적 D90을 최대로 올린 계획입니다. "
              "OAR 중 하나는 상한(limit)에 닿아 있을 수 있습니다.",
        "S5": "에이전트가 평가 점수를 기준으로 가중치를 반복 조정해 얻은 계획입니다.",
    }
    lines = []
    for s in scenarios:
        m = s["metrics"]
        d90 = (f" {target} D90 {m[target]['D90_Gy']:.2f} Gy,"
               if target in m and "D90_Gy" in m[target] else "")
        lines.append(f"{s['key']} {s['name']} —{d90} score {s['score']:.1f}, "
                     f"필수 목표 {'충족' if s['hard_ok'] else '위반'}. {txt.get(s['key'], '')}")
    return "\n".join(lines)


def explain_scenarios(client, scenarios: list[dict], target: str,
                      goals_text: str = "") -> tuple[str, str]:
    """(explanation, source) — source is 'llm' or 'template'."""
    if client is None:
        return template_explanation(scenarios, target), "template"
    user = "시나리오별 지표\n" + "\n".join(_row(s, target) for s in scenarios)
    if goals_text:
        user += "\n\n평가 목표 (fraction당)\n" + goals_text
    try:
        r = client.chat([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}])
        text = (r.content or "").strip()
        if len(text) < 20:
            raise LMStudioError("설명문이 너무 짧음")
        return text, "llm"
    except Exception:
        return template_explanation(scenarios, target), "template"
