"""DVH 지표 합산 — 결정 경로 (EMBRACE 표준).

    예측 총 EQD2 = EBRT 항 + 완료한 BT fraction EQD2 합 + 현재안 EQD2 x 남은 횟수

EBRT 항의 기준(basis) 두 가지
  prescription : 처방선량 균일 가정. EMBRACE 제약이 전제한 표준 방식.
  patient_dvh  : 환자별 EBRT 계획에서 읽은 구조물 DVH 지표 (DIR 없음).
                 boost·SIB 환자에서 균일 가정이 OAR을 과소평가하는 것을 보정한다.
voxel 누적(DIR)은 voxel.py의 보조 경로이며 여기서 다루지 않는다.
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
    ebrt: float                    # EBRT 항 EQD2 [Gy]
    ebrt_basis: str                # 실제로 쓴 기준
    delivered: float               # 완료 fraction EQD2 합 [Gy]
    n_delivered: int
    current_physical: float        # 이번 fraction 지표 물리선량 [Gy]
    current_eqd2: float            # 이번 fraction 단독 EQD2 [Gy]
    n_remaining: int               # 이번 fraction 포함
    total: float                   # 예측 총 EQD2 [Gy]
    assumed_fractions: list[int] = field(default_factory=list)   # 지표가 없어 현재값으로 대신한 fraction

    def to_json(self) -> dict:
        return {
            "structure": self.constraint.structure, "metric": self.constraint.metric,
            "ebrt_eqd2": round(self.ebrt, 3), "ebrt_basis": self.ebrt_basis,
            "delivered_eqd2": round(self.delivered, 3), "n_delivered": self.n_delivered,
            "current_fraction_physical_gy": round(self.current_physical, 3),
            "current_fraction_eqd2": round(self.current_eqd2, 3),
            "alpha_beta": float(self.constraint.alpha_beta),      # 이 지표의 EQD2 변환에 쓴 α/β [Gy]
            "n_remaining": self.n_remaining, "total_eqd2": round(self.total, 3),
            "assumed_fractions": self.assumed_fractions,
        }


def prescription_eqd2(course: Course, alpha_beta: float) -> float:
    return float(sum(eqd2_fractionated(p.dose_gy, p.fractions, alpha_beta)
                     for p in course.ebrt.phases))


def ebrt_term(c: Constraint, course: Course, basis: str) -> tuple[float, str]:
    """제약 하나에 대한 EBRT 항. patient_dvh 값이 없으면 처방 균일 가정으로 내려간다."""
    if basis not in BASES:
        raise ValueError(f"basis는 {BASES} 중 하나: {basis}")
    if basis == "patient_dvh":
        v = (course.ebrt.metrics_eqd2.get(c.structure) or {}).get(c.metric)
        if v is not None:
            return float(v), "patient_dvh"
    return prescription_eqd2(course, c.alpha_beta), "prescription"


def delivered_term(c: Constraint, course: Course,
                   fallback_physical: float | None = None) -> tuple[float, list[int]]:
    """완료 fraction의 EQD2 합. 지표가 없는 fraction은 fallback 값으로 대신하고 번호를 돌려준다."""
    total, assumed = 0.0, []
    for rec in course.delivered:
        v = (rec.metrics.get(c.structure) or {}).get(c.metric)
        if v is None:
            assumed.append(rec.index)
            v = fallback_physical if fallback_physical is not None else 0.0
        total += float(eqd2_single(v, c.alpha_beta))
    return total, assumed


def project(c: Constraint, course: Course, current_metrics: dict, basis: str) -> Projection | None:
    """현재안이 남은 fraction에 반복된다고 보고 총 EQD2를 예측한다. 지표가 없으면 None."""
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
    """두 합산 기준을 나란히 놓은 표 (연구 질문 1의 DIR 없는 부분)."""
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
