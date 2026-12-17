"""DVH-metric summation — decision path (EMBRACE standard).

    predicted total EQD2 = EBRT term + sum of completed BT fraction EQD2 + current plan EQD2 x remaining fractions

Two bases for the EBRT term
  prescription : assumes a uniform prescription dose. The standard approach presumed by the EMBRACE constraints.
  patient_dvh  : structure DVH metrics read from the patient's own EBRT plan (no DIR).
                 Corrects the underestimation of OARs by the uniform assumption in boost / SIB patients.
Voxel accumulation (DIR) is the auxiliary path in voxel.py and is not handled here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config, Constraint
from .course import Course
from .eqd2 import eqd2_fractionated, eqd2_single

BASES = ("prescription", "patient_dvh")


@dataclass
class Projection:
    constraint: Constraint
    ebrt: float                    # EBRT term EQD2 [Gy]
    ebrt_basis: str                # basis actually used
    delivered: float               # sum of completed-fraction EQD2 [Gy]
    n_delivered: int
    current_physical: float        # physical dose of this fraction's metric [Gy]
    current_eqd2: float            # EQD2 of this fraction alone [Gy]
    n_remaining: int               # including this fraction
    total: float                   # predicted total EQD2 [Gy]
    assumed_fractions: list[int] = field(default_factory=list)   # fractions whose metric was missing and replaced by the current value

    def to_json(self) -> dict:
        return {
            "structure": self.constraint.structure, "metric": self.constraint.metric,
            "ebrt_eqd2": round(self.ebrt, 3), "ebrt_basis": self.ebrt_basis,
            "delivered_eqd2": round(self.delivered, 3), "n_delivered": self.n_delivered,
            "current_fraction_physical_gy": round(self.current_physical, 3),
            "current_fraction_eqd2": round(self.current_eqd2, 3),
            "alpha_beta": float(self.constraint.alpha_beta),      # α/β used for the EQD2 conversion of this metric [Gy]
            "n_remaining": self.n_remaining, "total_eqd2": round(self.total, 3),
            "assumed_fractions": self.assumed_fractions,
        }


def prescription_eqd2(course: Course, alpha_beta: float) -> float:
    return float(sum(eqd2_fractionated(p.dose_gy, p.fractions, alpha_beta)
                     for p in course.ebrt.phases))


def ebrt_term(c: Constraint, course: Course, basis: str) -> tuple[float, str]:
    """EBRT term for one constraint. Falls back to the uniform-prescription assumption when there is no patient_dvh value."""
    if basis not in BASES:
        raise ValueError(f"basis는 {BASES} 중 하나: {basis}")
    if basis == "patient_dvh":
        v = (course.ebrt.metrics_eqd2.get(c.structure) or {}).get(c.metric)
        if v is not None:
            return float(v), "patient_dvh"
    return prescription_eqd2(course, c.alpha_beta), "prescription"


def delivered_term(c: Constraint, course: Course,
                   fallback_physical: float | None = None) -> tuple[float, list[int]]:
    """Sum of EQD2 of the completed fractions. Fractions without a metric are replaced by the fallback value and their numbers are returned."""
    total, assumed = 0.0, []
    for rec in course.delivered:
        v = (rec.metrics.get(c.structure) or {}).get(c.metric)
        if v is None:
            assumed.append(rec.index)
            v = fallback_physical if fallback_physical is not None else 0.0
        total += float(eqd2_single(v, c.alpha_beta))
    return total, assumed


def project(c: Constraint, course: Course, current_metrics: dict, basis: str) -> Projection | None:
    """Predict the total EQD2 assuming the current plan is repeated for the remaining fractions. None if the metric is missing."""
    cur = (current_metrics.get(c.structure) or {}).get(c.metric)
    if cur is None or cur != cur:
        return None
    cur = float(cur)
    e, used = ebrt_term(c, course, basis)
    d, assumed = delivered_term(c, course, fallback_physical=cur)
    cur_eqd2 = float(eqd2_single(cur, c.alpha_beta))
    n_rem = course.n_remaining
    return Projection(constraint=c, ebrt=e, ebrt_basis=used, delivered=d,
                      n_delivered=course.n_delivered, current_physical=cur,
                      current_eqd2=cur_eqd2, n_remaining=n_rem,
                      total=e + d + n_rem * cur_eqd2, assumed_fractions=assumed)


def project_all(cfg: Config, course: Course, current_metrics: dict,
                basis: str) -> dict[str, Projection]:
    out = {}
    for c in cfg.constraints:
        p = project(c, course, current_metrics, basis)
        if p is not None:
            out[c.key] = p
    return out


def compare_bases(cfg: Config, course: Course, current_metrics: dict) -> list[dict]:
    """Table placing the two summation bases side by side (the DIR-free part of research question 1)."""
    rows = []
    for c in cfg.constraints:
        a = project(c, course, current_metrics, "prescription")
        if a is None:
            continue
        b = project(c, course, current_metrics, "patient_dvh")
        rows.append({
            "structure": c.structure, "metric": c.metric,
            "uniform_total_eqd2": round(a.total, 2),
            "patient_dvh_total_eqd2": round(b.total, 2) if b.ebrt_basis == "patient_dvh" else None,
            "difference_gy": round(b.total - a.total, 2) if b.ebrt_basis == "patient_dvh" else None,
        })
    return rows
