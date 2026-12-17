"""EMBRACE validation tool (guard) — deterministic.

An adjustment made by the VLM/LLM is shown to the physician only after passing this check. Enforcement happens
outside the model: the orchestrator **recomputes** the metrics from the dwell times and feeds them to this function.
Even if the model skips validation or misreads the result, a violating proposal cannot pass.

Verdict
  reject              limit violated, or validation impossible because a mandatory structure metric is missing
  pass_with_warnings  limits kept but a planning aim not reached
  pass                all met
The inequalities in the table are applied strictly (rectum D2cm3 = 75.0 Gy does not satisfy "< 75").

The calculation basis is the same as EMBRACE: TG-43 dose, simple summation of DVH metrics, and the predicted
total EQD2 including the remaining fractions. Voxel-accumulated values go into `reference` for reference only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .accumulate import Projection, project
from .config import Config, Constraint
from .course import Course

OK, WARN, REJECT, NOT_EVALUATED = "ok", "warn_aim", "reject_limit", "not_evaluated"


@dataclass
class CheckRow:
    constraint: Constraint
    status: str
    projection: Projection | None = None
    message: str = ""

    @property
    def value(self) -> float | None:
        return None if self.projection is None else self.projection.total

    def to_json(self) -> dict:
        c = self.constraint
        d = {"structure": c.structure, "metric": c.metric, "kind": c.kind,
             "aim": c.aim, "limit": c.limit, "aim_upper": c.aim_upper,
             "status": self.status, "message": self.message}
        if self.projection is not None:
            d.update(self.projection.to_json())
        return d


@dataclass
class GuardReport:
    verdict: str                              # pass | pass_with_warnings | reject
    rows: list[CheckRow]
    reasons: list[str]                        # rejection reasons (sentences to feed back to the model)
    warnings: list[str]
    basis: str
    config_version: str
    config_hash: str
    course_text: str
    institution: list[dict] = field(default_factory=list)
    reference: dict = field(default_factory=dict)     # reference values such as voxel accumulation

    @property
    def passed(self) -> bool:
        return self.verdict != "reject"

    def to_json(self) -> dict:
        return {"verdict": self.verdict, "basis": self.basis,
                "config_version": self.config_version, "config_hash": self.config_hash,
                "course": self.course_text, "reasons": self.reasons,
                "warnings": self.warnings, "rows": [r.to_json() for r in self.rows],
                "institution_checks": self.institution, "reference": self.reference}

    def table(self) -> str:
        head = (f"{'지표':<18}{'EBRT':>7}{'완료BT':>8}{'이번fx':>8}{'x남은':>6}"
                f"{'예측총량':>9}{'aim':>8}{'limit':>8}  판정")
        lines = [head, "-" * len(head.encode("utf-8"))]
        for r in self.rows:
            c = r.constraint
            op = ">" if c.kind == "min" else "<"
            aim = f"{op}{c.aim:g}" if c.aim is not None else "-"
            lim = f"{op}{c.limit:g}" if c.limit is not None else "-"
            if r.projection is None:
                lines.append(f"{c.label():<18}{'':>38}{aim:>8}{lim:>8}  {r.status}")
                continue
            p = r.projection
            lines.append(f"{c.label():<18}{p.ebrt:7.1f}{p.delivered:8.1f}{p.current_eqd2:8.1f}"
                         f"{p.n_remaining:6d}{p.total:9.1f}{aim:>8}{lim:>8}  {r.status}"
                         + (f" ({r.message})" if r.message else ""))
        lines.append(f"판정: {self.verdict}   [EBRT 기준 {self.basis}, 제약표 "
                     f"{self.config_version} #{self.config_hash}]  단위 EQD2 Gy")
        for x in self.reasons:
            lines.append(f"  거절: {x}")
        for x in self.warnings:
            lines.append(f"  경고: {x}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
def classify(c: Constraint, value: float) -> tuple[str, str]:
    """Check one total EQD2 value against a constraint. Inequalities are strict."""
    if c.kind == "min":
        if c.limit is not None and not value > c.limit:
            return REJECT, f"{value:.1f} Gy, limit >{c.limit:g} 미달"
        if c.aim is not None and not value > c.aim:
            return WARN, f"{value:.1f} Gy, aim >{c.aim:g} 미달"
        if c.aim_upper is not None and not value < c.aim_upper:
            return WARN, f"{value:.1f} Gy, aim 상한 <{c.aim_upper:g} 초과"
        return OK, ""
    if c.limit is not None and not value < c.limit:
        return REJECT, f"{value:.1f} Gy, limit <{c.limit:g} 초과"
    if c.aim is not None and not value < c.aim:
        return WARN, f"{value:.1f} Gy, aim <{c.aim:g} 초과"
    return OK, ""


def _institution_checks(cfg: Config, metrics: dict, t, t_initial) -> tuple[list[dict], list[str]]:
    """Organ criteria outside the EMBRACE table. Skipped when the setting is null."""
    ic = cfg.section("institution_checks")
    rows, reasons = [], []

    def add(name, value, limit, ok):
        rows.append({"check": name, "value": round(float(value), 3), "limit": limit, "ok": bool(ok)})
        if not ok:
            reasons.append(f"기관 기준 {name}: {value:.1f} (허용 {limit:g})")

    if t is not None:
        t = np.asarray(t, dtype=float)
        if ic.get("max_dwell_time_s") is not None:
            add("max_dwell_time_s", t.max() if len(t) else 0.0, ic["max_dwell_time_s"],
                (t.max() if len(t) else 0.0) <= ic["max_dwell_time_s"])
        if ic.get("max_total_time_change_pct") is not None and t_initial is not None:
            base = float(np.sum(t_initial))
            chg = abs(float(t.sum()) - base) / base * 100.0 if base > 0 else 0.0
            add("max_total_time_change_pct", chg, ic["max_total_time_change_pct"],
                chg <= ic["max_total_time_change_pct"])
    if ic.get("hr_ctv_v200_max_pct") is not None:
        v = (metrics.get("HR_CTV") or {}).get("V200_pct")
        if v is not None:
            add("hr_ctv_v200_max_pct", v, ic["hr_ctv_v200_max_pct"], v <= ic["hr_ctv_v200_max_pct"])
    return rows, reasons


def validate_plan(
    current_metrics: dict,
    course: Course,
    cfg: Config,
    basis: str | None = None,
    dwell_times=None,
    initial_dwell_times=None,
    reference: dict | None = None,
) -> GuardReport:
    """Take this fraction's metrics (physical dose [Gy]) and check the constraints against the predicted total EQD2."""
    basis = basis or cfg.get("ebrt", "basis", "prescription")
    rows: list[CheckRow] = []
    reasons: list[str] = []
    warnings: list[str] = []

    for c in cfg.constraints:
        p = project(c, course, current_metrics, basis)
        if p is None:
            raw = (current_metrics.get(c.structure) or {}).get(c.metric)
            if raw is not None and c.limit is not None:
                # A value is present but is not a number (NaN) = calculation failure. The limit cannot be checked, so do not let it pass.
                rows.append(CheckRow(c, REJECT, None, "지표 계산 실패 (NaN)"))
                reasons.append(f"{c.label()}: 지표를 계산하지 못해 limit을 확인할 수 없습니다")
            else:
                rows.append(CheckRow(c, NOT_EVALUATED, None, "지표 없음"))
            continue
        status, msg = classify(c, p.total)
        if p.assumed_fractions:
            msg = (msg + "; " if msg else "") + \
                f"fx {p.assumed_fractions} 지표 없음 — 이번 값으로 대신함"
        rows.append(CheckRow(c, status, p, msg))
        if status == REJECT:
            reasons.append(f"{c.label()}: 예측 총 EQD2 {msg}")
        elif status == WARN:
            warnings.append(f"{c.label()}: 예측 총 EQD2 {msg}")

    evaluated = {r.constraint.structure for r in rows if r.status != NOT_EVALUATED}
    for s in cfg.required_structures:
        if s not in evaluated:
            reasons.append(f"필수 구조물 {s}의 지표가 없어 검증할 수 없습니다")
            continue
        # Even if the structure was evaluated, if a metric carrying a limit is missing (e.g. only D98, no D90) it is not validated
        for r in rows:
            if r.constraint.structure == s and r.constraint.limit is not None and r.status == NOT_EVALUATED:
                reasons.append(f"필수 구조물 {s}의 {r.constraint.metric} 지표가 없어 limit을 검증할 수 없습니다")

    inst_rows, inst_reasons = _institution_checks(cfg, current_metrics, dwell_times,
                                                  initial_dwell_times)
    reasons += inst_reasons

    verdict = "reject" if reasons else ("pass_with_warnings" if warnings else "pass")
    return GuardReport(verdict=verdict, rows=rows, reasons=reasons, warnings=warnings,
                       basis=basis, config_version=cfg.version,
                       config_hash=cfg.constraint_hash, course_text=course.describe(),
                       institution=inst_rows, reference=reference or {})
