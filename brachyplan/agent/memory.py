"""Memory — stores the parameter → result trajectory.

Recent history is put into the prompt so that the LLM does not repeat the same mistakes.
This structure is shared by GPT-RadPlan (arXiv:2406.15609) and DRL-based automated planning
(arXiv:2506.11957).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Step:
    iteration: int
    params: dict                       # full parameters used in this iteration
    score: float
    n_met: int
    n_goals: int
    hard_violations: list[str]
    key_metrics: dict                  # a few metrics for the summary
    reasoning: str = ""                # rationale that produced these parameters (the previous proposal)
    source: str = ""                   # llm | heuristic | initial
    t: list[float] = field(default_factory=list, repr=False)

    @property
    def acceptable_step(self) -> bool:
        """Whether this step satisfied all required goals."""
        return not self.hard_violations

    def summary(self) -> str:
        km = " ".join(f"{k}={v:.2f}" for k, v in self.key_metrics.items())
        flag = " [필수위반]" if self.hard_violations else ""
        return (f"#{self.iteration} score={self.score:.1f} "
                f"({self.n_met}/{self.n_goals}){flag}  {km}")


class Memory:
    def __init__(self, keep: int = 5):
        self.keep = keep
        self.steps: list[Step] = []

    def __len__(self) -> int:
        return len(self.steps)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def best(self) -> Step | None:
        if not self.steps:
            return None
        # Prefer plans that satisfy the required goals, and among them the one with the highest score
        ok = [s for s in self.steps if not s.hard_violations]
        pool = ok or self.steps
        return max(pool, key=lambda s: s.score)

    def improved(self, min_delta: float = 0.1) -> bool:
        """Whether the score rose significantly over the previous step."""
        if len(self.steps) < 2:
            return True
        return self.steps[-1].score > self.steps[-2].score + min_delta

    def stagnant_for(self, min_delta: float = 0.1) -> int:
        """Number of iterations elapsed without improvement since the best score."""
        if not self.steps:
            return 0
        best_i = max(range(len(self.steps)), key=lambda i: self.steps[i].score)
        return len(self.steps) - 1 - best_i

    # ------------------------------------------------------------------
    def prompt_text(self) -> str:
        """History summary for the LLM prompt."""
        if not self.steps:
            return "(아직 없음 — 첫 시도입니다)"
        recent = self.steps[-self.keep:]
        lines = []
        for s in recent:
            lines.append(s.summary())
            if s.reasoning:
                lines.append(f"    근거: {s.reasoning[:160]}")
            diff = self._param_diff(s)
            if diff:
                lines.append(f"    바꾼 것: {diff}")
        b = self.best
        if b and b is not recent[-1]:
            lines.append(f"최고 기록: #{b.iteration} score={b.score:.1f}")
        return "\n".join(lines)

    def _param_diff(self, step: Step) -> str:
        i = self.steps.index(step)
        if i == 0:
            return ""
        prev = self.steps[i - 1].params.get("structures", {})
        cur = step.params.get("structures", {})
        out = []
        for s, fields in cur.items():
            for f, v in fields.items():
                pv = (prev.get(s) or {}).get(f)
                if pv is None or v is None:
                    continue
                if abs(float(v) - float(pv)) > 1e-9:
                    out.append(f"{s}.{f} {pv:g}->{v:g}")
        return ", ".join(out[:6])

    # ------------------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps([asdict(s) for s in self.steps], ensure_ascii=False, indent=1)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.to_json())

    def score_curve(self) -> np.ndarray:
        return np.array([s.score for s in self.steps], dtype=float)
