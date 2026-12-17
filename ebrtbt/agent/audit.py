"""Numeric hallucination check — compare the dose numbers the model wrote with the values computed by the tools.

If an "NN Gy" number in the model's rationale matches none of the values given in the prompt,
it is counted as a made-up number. The plan itself does not use these numbers (dwell times come from the
optimizer, the verdict from the guard), but this serves as a reliability indicator for the explanation shown to the physician.
"""

from __future__ import annotations

import re

_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s*(?:Gy|gy|GY|그레이)")


def known_values(*sources) -> list[float]:
    """Collect all numbers from data mixing dicts/lists/numbers."""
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
    """Find Gy numbers in text that are not in known (rounding differences are allowed)."""
    claims = [float(m) for m in _NUM.findall(text or "")]
    unmatched = []
    for v in claims:
        tol = max(tol_abs, tol_rel * abs(v))
        if not any(abs(v - k) <= tol for k in known):
            unmatched.append(v)
    return {"n_numbers": len(claims), "n_unmatched": len(unmatched),
            "unmatched": unmatched,
            "hallucination_rate": (len(unmatched) / len(claims)) if claims else 0.0}
