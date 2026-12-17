"""숫자 환각 검사 — 모델이 쓴 선량 숫자를 도구가 계산한 값과 대조한다.

모델의 근거 설명에 나온 "NN Gy" 숫자가 프롬프트에 준 값 중 어느 것과도 맞지 않으면
지어낸 숫자로 센다. 계획 자체는 이 숫자를 쓰지 않지만 (dwell time은 최적화기가,
판정은 가드가 만든다), 의사에게 보이는 설명의 신뢰도 지표가 된다.
"""

from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s*(?:Gy|gy|GY|그레이)")


def known_values(*sources) -> list[float]:
    """dict/list/숫자가 섞인 자료에서 숫자를 모두 모은다."""
    out: list[float] = []

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            if x == x:
                out.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            out.extend(float(m) for m in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", x))
    for s in sources:
        walk(s)
    return out


def numeric_audit(text: str, known: list[float], tol_abs: float = 0.06,
                  tol_rel: float = 0.006) -> dict:
    """text의 Gy 숫자 중 known에 없는 것을 찾는다 (반올림 차이는 허용)."""
    claims = [float(m) for m in _NUM.findall(text or "")]
    unmatched = []
    for v in claims:
        tol = max(tol_abs, tol_rel * abs(v))
        if not any(abs(v - k) <= tol for k in known):
            unmatched.append(v)
    return {"n_numbers": len(claims), "n_unmatched": len(unmatched),
            "unmatched": unmatched,
            "hallucination_rate": (len(unmatched) / len(claims)) if claims else 0.0}
