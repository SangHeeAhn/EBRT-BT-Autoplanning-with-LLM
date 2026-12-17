"""Remaining dose budget -> physical dose goals for this fraction.

Subtract the EBRT term and the completed BT fractions from the cumulative EQD2 constraint, and compute the
physical dose per fraction when the remaining budget is split evenly over the remaining fractions. This value
becomes the goal (Goal) of the existing convex optimizer. Since the optimization is not done directly in
nonlinear EQD2 space, the optimizer stays convex and the global optimum is guaranteed.

    aim   -> soft goal        limit -> hard goal (mandatory)

A generalization of brachyplan.agent.embrace2.goals_from_embrace2 (which handles only uniform
EBRT 45 Gy/25 fx with no completed fractions).
"""

from __future__ import annotations

from brachyplan.agent.evaluator import Goal

from .accumulate import delivered_term, ebrt_term
from .config import Config
from .course import Course
from .eqd2 import physical_per_fraction

DVH_METRICS = ("D90_Gy", "D98_Gy", "D2cm3_Gy")
WEIGHTS = {"HR_CTV.D90_Gy": 3.0}


def fraction_goals(
    cfg: Config,
    course: Course,
    basis: str | None = None,
    available_structures: set[str] | None = None,
) -> tuple[list[Goal], list[dict]]:
    """Return the list of goals for this fraction and a table of the calculation basis."""
    basis = basis or cfg.get("ebrt", "basis", "prescription")
    margin = float(cfg.get("agent", "limit_margin_gy", 0.0) or 0.0)
    goals: list[Goal] = []
    rows: list[dict] = []

    # OAR reference points listed in agent.point_objectives (e.g. RV_point) are included in the optimization goals. Empty by default.
    # Included only when the caller puts that name in available_structures (when the plan has that point).
    points = set(cfg.get("agent", "point_objectives", None) or [])
    for c in cfg.constraints:
        if c.metric not in DVH_METRICS and not (
                c.metric == "point_Gy" and c.kind == "max" and c.structure in points
                and available_structures is not None and c.structure in available_structures):
            continue                      # other point metrics are not used as optimization goals (checked only by the guard)
        if available_structures is not None and c.structure not in available_structures:
            continue
        e, used = ebrt_term(c, course, basis)
        done, assumed = delivered_term(c, course, fallback_physical=0.0)
        # A completed fraction without the metric is added to the remaining count and assumed to have received the same dose
        # (the same assumption as the guard 'substituting this fraction's value').
        n = course.n_remaining + len(assumed)
        weight = WEIGHTS.get(c.key, 1.0 if c.type == "target" else 1.5)
        row = {"structure": c.structure, "metric": c.metric, "kind": c.kind,
               "ebrt_eqd2": round(e, 2), "ebrt_basis": used,
               "delivered_eqd2": round(done, 2), "n_fractions_left": n}

        for tag, total, hard in (("aim", c.aim, False), ("limit", c.limit, True)):
            if total is None:
                continue
            if hard:                       # a limit is pulled inward by the margin
                total = total + margin if c.kind == "min" else total - margin
            remaining = total - e - done
            d = float(physical_per_fraction(remaining, n, c.alpha_beta))
            row[f"{tag}_remaining_eqd2"] = round(remaining, 2)
            row[f"{tag}_per_fraction_gy"] = round(d, 3)
            if remaining <= 0 and c.kind == "min":
                row[f"{tag}_note"] = "이미 달성"
                continue
            if remaining <= 0:
                row[f"{tag}_note"] = "여유 소진"
            goals.append(Goal(structure=c.structure, metric=c.metric, kind=c.kind,
                              limit=round(d, 4), weight=weight, hard=hard,
                              label=f"총 EQD2 {'>' if c.kind == 'min' else '<'}{total:g} Gy [{tag}]"))
        rows.append(row)
    return goals, rows


def budget_table(rows: list[dict]) -> str:
    lines = [f"{'지표':<18}{'EBRT':>7}{'완료BT':>8}{'남은fx':>7}{'aim/fx':>9}{'limit/fx':>10}",
             "-" * 62]
    for r in rows:
        a = r.get("aim_per_fraction_gy")
        b = r.get("limit_per_fraction_gy")
        op = ">" if r["kind"] == "min" else "<"
        lines.append(
            f"{r['structure'] + ' ' + r['metric'].replace('_Gy', ''):<18}"
            f"{r['ebrt_eqd2']:7.1f}{r['delivered_eqd2']:8.1f}{r['n_fractions_left']:7d}"
            f"{(op + format(a, '.2f')) if a is not None else '-':>9}"
            f"{(op + format(b, '.2f')) if b is not None else '-':>10}"
            + "".join(f"  [{r[k]}]" for k in ("aim_note", "limit_note") if k in r))
    lines.append("단위: EBRT·완료BT는 EQD2 Gy, aim/fx·limit/fx는 이번 fraction 물리선량 Gy")
    return "\n".join(lines)
