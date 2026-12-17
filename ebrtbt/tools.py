"""Deterministic tool functions — shared by the MCP server (mcp_server.py) and the scripts.

The only tools the model can call are **calculation and validation**. There is no tool that approves or exports
a plan. validate_dwell_times does not trust metric values supplied by the model; it recomputes
the metrics directly from the dwell times.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .budget import fraction_goals
from .case import Session, open_session
from .config import load_config
from .eqd2 import eqd2_fractionated, physical_per_fraction

_SESSIONS: dict[tuple, Session] = {}


def _session(case_dir: str, fraction: int | None, config_path: str | None = None) -> Session:
    key = (str(Path(case_dir).resolve()), fraction, config_path)
    if key not in _SESSIONS:
        _SESSIONS[key] = open_session(case_dir, load_config(config_path), fraction,
                                      registration="auto", log=lambda *a, **k: None)
    return _SESSIONS[key]


def eqd2_convert(total_dose_gy: float, fractions: int, alpha_beta: float) -> dict:
    """Convert a total dose and number of fractions to EQD2."""
    return {"eqd2_gy": round(float(eqd2_fractionated(total_dose_gy, fractions, alpha_beta)), 3),
            "dose_per_fraction_gy": round(total_dose_gy / fractions, 4)}


def per_fraction_dose(eqd2_budget_gy: float, fractions: int, alpha_beta: float) -> dict:
    """Physical dose per fraction that fills an EQD2 budget in n equal fractions."""
    return {"dose_per_fraction_gy":
            round(float(physical_per_fraction(eqd2_budget_gy, fractions, alpha_beta)), 4)}


def remaining_budget(case_dir: str, fraction: int | None = None,
                     config_path: str | None = None) -> dict:
    """Dose margin available for this fraction (per constraint: EBRT, completed BT, per-fraction limit)."""
    s = _session(case_dir, fraction, config_path)
    _, rows = fraction_goals(s.cfg, s.course, s.basis, set(s.fraction.ctx.masks))
    return {"course": s.course.describe(), "basis": s.basis,
            "config_version": s.cfg.version, "config_hash": s.cfg.constraint_hash,
            "rows": rows, "notes": s.notes}


def validate_dwell_times(case_dir: str, dwell_times_s: list[float] | None = None,
                         fraction: int | None = None, config_path: str | None = None) -> dict:
    """Recompute the metrics from the dwell times and check the EMBRACE constraints.

    If dwell_times_s is omitted, the initial plan received from the TPS is checked.
    """
    from .agent.orchestrator import check
    s = _session(case_dir, fraction, config_path)
    t0 = s.fraction.initial_t
    if dwell_times_s is None:
        t = t0
    else:
        t = np.asarray(dwell_times_s, dtype=float)
        if t.shape != t0.shape:
            return {"error": f"dwell time 개수가 다릅니다: {len(t)}개 (계획은 {len(t0)}개)"}
        if not np.all(np.isfinite(t)) or np.any(t < 0):
            return {"error": "dwell time은 0 이상의 유한한 값이어야 합니다"}
    metrics, report = check(s, t, t0)
    out = report.to_json()
    out["metrics_this_fraction_gy"] = metrics
    out["table"] = report.table()
    return out


# ---------------------------------------------------------------------------
# Plan query tools (expose the same calculations as the agent loop's plan_tools via MCP)
# ---------------------------------------------------------------------------
_TOOLBOXES: dict[tuple, object] = {}


def _toolbox(case_dir: str, fraction: int | None, config_path: str | None):
    from .agent.orchestrator import build_problem, goal_structures, target_normalizer
    from .agent.plan_tools import PlanToolbox
    key = (str(Path(case_dir).resolve()), fraction, config_path)
    if key not in _TOOLBOXES:
        s = _session(case_dir, fraction, config_path)
        goals, _ = fraction_goals(s.cfg, s.course, s.basis, goal_structures(s))
        problem = build_problem(s, goals, voxel_guided=False)
        _TOOLBOXES[key] = PlanToolbox(s, problem, goals, target_normalizer(s, goals))
    return _TOOLBOXES[key]


def _dwell_times(s: Session, dwell_times_s: list[float] | None):
    t0 = s.fraction.initial_t
    if dwell_times_s is None:
        return t0, None
    t = np.asarray(dwell_times_s, dtype=float)
    if t.shape != t0.shape:
        return None, f"dwell time 개수가 다릅니다: {len(t)}개 (계획은 {len(t0)}개)"
    if not np.all(np.isfinite(t)) or np.any(t < 0):
        return None, "dwell time은 0 이상의 유한한 값이어야 합니다"
    return t, None


def plan_key_points(case_dir: str, dwell_times_s: list[float] | None = None,
                    fraction: int | None = None, config_path: str | None = None) -> dict:
    """Key points of the plan: where each organ's high-dose 2 cm³ and the target's low-dose region are, and which channels / dwells produce them.

    If dwell_times_s is omitted, the initial plan received from the TPS is used. The protocol priority of the unmet items is given as well.
    """
    from .agent import plan_tools as pt
    s = _session(case_dir, fraction, config_path)
    t, err = _dwell_times(s, dwell_times_s)
    if err:
        return {"error": err}
    kp = pt.key_points(s, t)
    kp["priorities"] = pt.priority_order(pt.guard_of(s, t))
    kp["text"] = pt.key_points_text(kp)
    return kp


def plan_tradeoff(case_dir: str, dwell_times_s: list[float] | None = None,
                  fraction: int | None = None, config_path: str | None = None) -> dict:
    """How much each organ follows when the target D90 is raised by uniform scaling, and the violations when D90 is set to the limit / aim."""
    from .agent import plan_tools as pt
    s = _session(case_dir, fraction, config_path)
    t, err = _dwell_times(s, dwell_times_s)
    if err:
        return {"error": err}
    tr = pt.tradeoff(s, t)
    tr["text"] = pt.tradeoff_text(tr)
    return tr


def try_weights(case_dir: str, adjustments: list[dict], lam_smooth: float | None = None,
                fraction: int | None = None, config_path: str | None = None) -> dict:
    """Optimize with weight / target-dose adjustments, check the result with the guard and return it (starting from the default weights).

    adjustments: [{"structure": "Rectum", "field": "weight_over", "value": 20}, ...]
    field is weight_under | weight_over | dose_min | dose_max. The dwell_times_s in the result is not an approved plan.
    """
    from brachyplan.agent.planner import sanitize
    from .agent import plan_tools as pt
    tb = _toolbox(case_dir, fraction, config_path)
    raw = {"adjustments": adjustments or []}
    if lam_smooth is not None:
        raw["lam_smooth"] = lam_smooth
    params, notes = sanitize(raw, tb.structures)
    try:
        t, more = tb._solve(params)
    except (KeyError, ValueError) as e:
        return {"error": f"적용할 수 없는 조정입니다: {e}"}
    rep = pt.guard_of(tb.session, t)
    return {"verdict": rep.verdict, "reasons": rep.reasons, "totals_eqd2": pt.totals_of(rep),
            "priorities": pt.priority_order(rep), "safeguard_notes": notes + more,
            "dwell_times_s": [round(float(v), 3) for v in t], "table": rep.table()}


def weight_sensitivity(case_dir: str, fraction: int | None = None, config_path: str | None = None) -> dict:
    """How the guard table changes when each default weight is multiplied by 4, one at a time."""
    return {"text": _toolbox(case_dir, fraction, config_path).weight_sensitivity()}


def protocol_guidance(topic: str = "all", config_path: str | None = None) -> dict:
    """Planning principles of the EMBRACE II protocol. topic: all | priorities | constraints | target | vaginal | sigmoid_bowel"""
    from .agent.plan_tools import protocol_guidance as guide
    return {"text": guide(load_config(config_path), topic)}
