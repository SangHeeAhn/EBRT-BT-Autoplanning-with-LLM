"""결정론적 도구 함수 — MCP 서버(mcp_server.py)와 스크립트가 함께 쓴다.

모델이 호출할 수 있는 도구는 **계산과 검증**뿐이다. 계획을 승인하거나 내보내는
도구는 없다. validate_dwell_times는 모델이 준 지표값을 믿지 않고 dwell time에서
지표를 직접 다시 계산한다.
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
    """총선량과 분할수를 EQD2로 바꾼다."""
    return {"eqd2_gy": round(float(eqd2_fractionated(total_dose_gy, fractions, alpha_beta)), 3),
            "dose_per_fraction_gy": round(total_dose_gy / fractions, 4)}


def per_fraction_dose(eqd2_budget_gy: float, fractions: int, alpha_beta: float) -> dict:
    """EQD2 예산을 n회 균등 분할로 채우는 분할당 물리선량."""
    return {"dose_per_fraction_gy":
            round(float(physical_per_fraction(eqd2_budget_gy, fractions, alpha_beta)), 4)}


def remaining_budget(case_dir: str, fraction: int | None = None,
                     config_path: str | None = None) -> dict:
    """이번 fraction에 쓸 수 있는 선량 여유 (제약별 EBRT·완료 BT·fraction당 한계)."""
    s = _session(case_dir, fraction, config_path)
    _, rows = fraction_goals(s.cfg, s.course, s.basis, set(s.fraction.ctx.masks))
    return {"course": s.course.describe(), "basis": s.basis,
            "config_version": s.cfg.version, "config_hash": s.cfg.constraint_hash,
            "rows": rows, "notes": s.notes}


def validate_dwell_times(case_dir: str, dwell_times_s: list[float] | None = None,
                         fraction: int | None = None, config_path: str | None = None) -> dict:
    """dwell time에서 지표를 다시 계산해 EMBRACE 제약을 검사한다.

    dwell_times_s를 생략하면 TPS에서 넘어온 초기 계획을 검사한다.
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
# 계획 조회 도구 (에이전트 루프의 plan_tools와 같은 계산을 MCP로 내놓는다)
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
    """계획의 중요 지점: 장기별 고선량 2 cm³와 표적 저선량부가 어디에 있고 어느 채널·dwell이 만드는가.

    dwell_times_s를 생략하면 TPS에서 넘어온 초기 계획을 본다. 미충족 항목의 프로토콜 우선순위도 함께 준다.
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
    """표적 D90을 균일 배율로 올릴 때 각 장기가 따라 오르는 양과, D90을 limit·aim에 맞췄을 때의 위반."""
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
    """가중치·목표선량 조정으로 최적화한 결과를 가드로 검사해 돌려준다 (기본 가중치에서 출발).

    adjustments: [{"structure": "Rectum", "field": "weight_over", "value": 20}, ...]
    field는 weight_under | weight_over | dose_min | dose_max. 결과의 dwell_times_s는 승인된 계획이 아니다.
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
    """기본 가중치에서 하나씩 4배로 했을 때 가드 표가 어떻게 바뀌는가."""
    return {"text": _toolbox(case_dir, fraction, config_path).weight_sensitivity()}


def protocol_guidance(topic: str = "all", config_path: str | None = None) -> dict:
    """EMBRACE II 프로토콜의 계획 원칙. topic: all | priorities | constraints | target | vaginal | sigmoid_bowel"""
    from .agent.plan_tools import protocol_guidance as guide
    return {"text": guide(load_config(config_path), topic)}
