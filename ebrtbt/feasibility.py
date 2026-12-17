"""Search for whether a plan satisfying all limits simultaneously exists.

For conflicts such as rectum exceeding its limit when the CTV-HR D90 limit is kept, the model does not decide what to
give up. This tool marks it "infeasible" and hands the two options to the physician.

Method: sweep the OAR weights at logarithmic spacing while solving the convex optimization, rescale each solution's dwell times
by a uniform factor to hit the target limit exactly, then check with the guard. D90 and D2cm3 are not convex
constraints, so this is not a rigorous proof of infeasibility — it means "not found within the search range".
"""

from __future__ import annotations

import numpy as np

from brachyplan.optim.objectives import objectives_from_goals
from brachyplan.optim.optimizer import optimize_dwell_times
from brachyplan.optim.pipeline import make_problem

from .guard import validate_plan


def _scale_to(metrics: dict, goals: list, kind: str) -> float | None:
    """Dwell time scale factor that exactly meets the hard goals (dose is linear in time)."""
    ratios = []
    for g in goals:
        if not g.hard or g.kind != kind:
            continue
        v = (metrics.get(g.structure) or {}).get(g.metric)
        if not v or v <= 0:
            continue
        if g.limit > 0:
            ratios.append(g.limit / v)
        elif kind == "max":
            ratios.append(0.0)              # margin already used up — no more dose can be given
    if not ratios:
        return None
    return max(ratios) * 1.001 if kind == "min" else max(min(ratios) * 0.999, 0.0)


def probe(session, goals: list, n_weights: int = 13) -> dict:
    fr, cfg, course = session.fraction, session.cfg, session.course
    bt = cfg.section("bt")
    available = set(fr.ctx.masks)
    quiet = dict(dwell_times=None, initial_dwell_times=None)   # institutional criteria are not considered here
    best = None
    for w in np.logspace(-2, 4, n_weights):
        objs = objectives_from_goals(goals, "HR_CTV", "IR_CTV", available=available,
                                     oar_weight=float(w))
        problem = make_problem(fr.ctx, objs, t_max=float(bt.get("t_max_s", 200.0)),
                               lam_smooth=float(bt.get("lam_smooth", 0.05)))
        t = optimize_dwell_times(problem).t
        s = _scale_to(fr.evaluate(t), goals, "min")
        if s is None:
            continue
        t_a = t * s
        rep = validate_plan(fr.evaluate(t_a), course, cfg, session.basis, **quiet)
        if rep.passed:
            return {"feasible": True, "oar_weight": float(w),
                    "dwell_times": [float(v) for v in t_a], "guard": rep.to_json()}
        excess = max((r.projection.total - r.constraint.limit
                      for r in rep.rows if r.status == "reject_limit" and r.projection is not None
                      and r.constraint.kind == "max"), default=0.0)
        if best is None or excess < best[0]:
            best = (excess, t_a, rep)

    if best is None:
        return {"feasible": False, "reason": "표적 limit 목표가 없어 탐색하지 못했습니다.", "options": []}
    _, t_a, rep_a = best
    s = _scale_to(fr.evaluate(t_a), goals, "max")
    t_b = t_a * s if s is not None else t_a
    rep_b = validate_plan(fr.evaluate(t_b), course, cfg, session.basis, **quiet)
    return {
        "feasible": False,
        "reason": "탐색 범위 안에서 모든 limit을 동시에 만족하는 계획을 찾지 못했습니다.",
        "options": [
            {"name": "표적 우선", "description": "표적 limit을 지키고 OAR limit 초과를 감수",
             "dwell_times": [float(v) for v in t_a], "guard": rep_a.to_json()},
            {"name": "OAR 우선", "description": "OAR limit을 지키고 표적 limit 미달을 감수",
             "dwell_times": [float(v) for v in t_b], "guard": rep_b.to_json()},
        ],
    }
