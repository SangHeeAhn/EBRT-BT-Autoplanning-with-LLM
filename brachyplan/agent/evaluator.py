"""Clinical goal definitions, plan scoring, and generation of natural-language feedback for the LLM.

Score design
-----------
Each goal is converted to a partial score in 0-1 and combined as a weighted average (reported as a percentage).

  Minimum goal (target D90 >= limit)
      v >= limit           -> 1.0
      v <  limit           -> v / limit        (linear, 0 at 0)
  Maximum goal (OAR D2cc <= limit)
      v <= limit           -> 1.0
      limit < v <= 2*limit -> (2*limit - v)/limit
      v >  2*limit         -> 0.0

If a `hard=True` goal is violated, its partial score is multiplied by `HARD_VIOLATION_FACTOR` (0.25).

  Why this is needed — a problem confirmed by measurement
  ---------------------------------
  Without this term, a required goal that exceeds its limit by 1 % gets a partial score of 0.99, and
  the overall score comes out as 99.85. To the agent this looks like "almost done", so
  the incentive to fix the violation disappears. In an actual mock run, Bowel stayed 0.9 % over its limit,
  left untouched through all 8 iterations. A steep penalty on required-goal violations drops the score sharply, so
  the agent deals with them first.

  In addition, `PlanScore.acceptable` looks only at whether violations exist, regardless of the score.
  This prevents the LLM from trading away required constraints to raise the score.

Source of the numbers
---------
Specific EMBRACE-II D2cm3 values are not hard-coded here.
By default the **measured values of the clinical plan** are used as upper bounds (same policy as Phase 2);
to use an institutional protocol, pass a goals JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

TARGET_NAMES = ("GTV", "HR_CTV", "IR_CTV")

# Factor multiplied into the partial score when a required (hard) goal is violated. See the docstring above.
HARD_VIOLATION_FACTOR = 0.25


@dataclass
class Goal:
    structure: str
    metric: str            # "D90_Gy", "D98_Gy", "D2cm3_Gy", "V150_pct", ...
    kind: str              # "min" | "max"
    limit: float
    weight: float = 1.0
    hard: bool = False
    label: str = ""

    def describe(self) -> str:
        op = ">=" if self.kind == "min" else "<="
        tag = " [필수]" if self.hard else ""
        return f"{self.structure} {self.metric} {op} {self.limit:.3g}{tag}"

    def sub_score(self, value: float) -> float:
        s = self._raw_sub_score(value)
        if self.hard and not self.satisfied(value):
            s *= HARD_VIOLATION_FACTOR
        return s

    def _raw_sub_score(self, value: float) -> float:
        if value != value:                     # NaN
            return 0.0
        lim = self.limit
        if self.kind == "min":
            if lim <= 0:
                return 1.0
            return 1.0 if value >= lim else max(0.0, value / lim)
        if lim <= 0:
            return 1.0 if value <= 0 else 0.0
        if value <= lim:
            return 1.0
        return max(0.0, (2.0 * lim - value) / lim)

    def satisfied(self, value: float) -> bool:
        if value != value:
            return False
        return value >= self.limit if self.kind == "min" else value <= self.limit


@dataclass
class GoalResult:
    goal: Goal
    value: float
    sub_score: float
    ok: bool

    @property
    def margin_pct(self) -> float:
        """Margin (+) or excess (-) relative to the goal, as a ratio [%]."""
        if not self.goal.limit:
            return 0.0
        d = (self.value - self.goal.limit) / self.goal.limit * 100.0
        return d if self.goal.kind == "min" else -d


@dataclass
class PlanScore:
    total: float                  # 0~100
    results: list[GoalResult]
    hard_violations: list[str]

    @property
    def acceptable(self) -> bool:
        return not self.hard_violations

    @property
    def n_met(self) -> int:
        return sum(1 for r in self.results if r.ok)

    def table(self) -> str:
        lines = [f"{'목표':<34}{'값':>9}{'기준':>9}{'여유%':>8}{'점수':>7}  판정",
                 "-" * 76]
        for r in self.results:
            lines.append(
                f"{r.goal.describe():<34}{r.value:9.3f}{r.goal.limit:9.3f}"
                f"{r.margin_pct:8.1f}{r.sub_score:7.2f}  {'OK' if r.ok else 'MISS'}"
            )
        lines.append("-" * 76)
        lines.append(f"{'종합 점수':<34}{self.total:9.1f} / 100      "
                     f"({self.n_met}/{len(self.results)} 충족)")
        if self.hard_violations:
            lines.append(f"필수 목표 위반: {', '.join(self.hard_violations)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def score_plan(metrics: dict[str, dict[str, float]], goals: list[Goal]) -> PlanScore:
    results: list[GoalResult] = []
    hard_viol: list[str] = []
    wsum = 0.0
    acc = 0.0
    for g in goals:
        row = metrics.get(g.structure)
        if row is None or g.metric not in row:
            continue
        v = float(row[g.metric])
        s = g.sub_score(v)
        ok = g.satisfied(v)
        results.append(GoalResult(goal=g, value=v, sub_score=s, ok=ok))
        acc += s * g.weight
        wsum += g.weight
        if g.hard and not ok:
            hard_viol.append(g.describe())
    total = 100.0 * acc / wsum if wsum else 0.0
    return PlanScore(total=total, results=results, hard_violations=hard_viol)


# ---------------------------------------------------------------------------
def goals_from_clinical(
    clinical: dict[str, dict[str, float]],
    prescription_gy: float,
    target: str = "HR_CTV",
    secondary: str | None = "IR_CTV",
    oars: tuple[str, ...] = ("Bladder", "Rectum", "Sigmoid", "Bowel", "Urethra", "Anus"),
) -> list[Goal]:
    """Build a goal set based on the measured values of the clinical plan.

    - target D90 >= prescription dose           : required (actual clinical requirement)
    - target D90 >= clinical plan value         : bonus (whether equal or better)
    - OAR D2cm3 <= clinical plan value          : required (whether equal or lower)
    - secondary target D90 >= clinical plan value : bonus
    """
    goals: list[Goal] = [
        Goal(target, "D90_Gy", "min", prescription_gy, weight=3.0, hard=True),
    ]
    if target in clinical and "D90_Gy" in clinical[target]:
        goals.append(Goal(target, "D90_Gy", "min", clinical[target]["D90_Gy"], weight=2.0))
    if secondary and secondary in clinical and "D90_Gy" in clinical[secondary]:
        goals.append(Goal(secondary, "D90_Gy", "min",
                          clinical[secondary]["D90_Gy"], weight=1.0))
    for n in oars:
        row = clinical.get(n)
        if row and "D2cm3_Gy" in row:
            goals.append(Goal(n, "D2cm3_Gy", "max", row["D2cm3_Gy"],
                              weight=1.5, hard=True))
    return goals


def save_goals(goals: list[Goal], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([asdict(g) for g in goals], fh, indent=1, ensure_ascii=False)


def load_goals(path: str) -> list[Goal]:
    with open(path, encoding="utf-8") as fh:
        return [Goal(**d) for d in json.load(fh)]


# ---------------------------------------------------------------------------
def findings_text(score: PlanScore, metrics: dict[str, dict[str, float]],
                  max_items: int = 8) -> str:
    """Summary of the problems for the LLM to read. Sorted with the largest violations first."""
    misses = sorted((r for r in score.results if not r.ok),
                    key=lambda r: r.margin_pct)
    if not misses:
        lines = ["모든 임상 목표를 충족했습니다."]
        slack = sorted((r for r in score.results if r.goal.kind == "max"),
                       key=lambda r: -r.margin_pct)[:3]
        if slack:
            lines.append("여유가 가장 큰 OAR: " + ", ".join(
                f"{r.goal.structure} {r.margin_pct:+.0f}%" for r in slack))
        return "\n".join(lines)

    lines = ["미충족 목표 (초과가 큰 순):"]
    for r in misses[:max_items]:
        op = "미달" if r.goal.kind == "min" else "초과"
        lines.append(
            f"  - {r.goal.structure} {r.goal.metric} = {r.value:.3f} "
            f"(기준 {r.goal.limit:.3f}, {abs(r.margin_pct):.1f}% {op})"
            + (" [필수]" if r.goal.hard else "")
        )
    ok_slack = sorted((r for r in score.results if r.ok and r.goal.kind == "max"),
                      key=lambda r: -r.margin_pct)[:3]
    if ok_slack:
        lines.append("여유가 있는 OAR (가중치를 낮춰도 되는 후보): " + ", ".join(
            f"{r.goal.structure} {r.margin_pct:+.0f}%" for r in ok_slack))
    return "\n".join(lines)


def metrics_table(metrics: dict[str, dict[str, float]],
                  order: list[str] | None = None) -> str:
    """DVH table for the LLM prompt (only the needed columns, to save tokens)."""
    names = order or list(metrics)
    lines = [f"{'structure':<10}{'vol(cc)':>9}{'D90':>8}{'D98':>8}{'V150%':>8}{'D2cc':>8}"]
    for n in names:
        r = metrics.get(n)
        if not r:
            continue
        g = lambda k: r.get(k, float("nan"))  # noqa: E731
        lines.append(
            f"{n:<10}{r.get('volume_cm3', 0):9.1f}"
            f"{g('D90_Gy'):8.2f}{g('D98_Gy'):8.2f}"
            f"{g('V150_pct'):8.1f}{g('D2cm3_Gy'):8.2f}"
        )
    return "\n".join(lines).replace("nan", "  - ")
