"""치료 경과 기록 — EBRT 처방과 지금까지 조사한 BT fraction의 지표.

가드와 예산 계산은 모두 이 기록에서 출발한다.
    예측 총 EQD2 = EBRT EQD2 + 완료한 BT fraction EQD2 합 + 현재안 EQD2 x 남은 횟수
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class EbrtPhaseRx:
    dose_gy: float
    fractions: int
    label: str = ""


@dataclass
class EbrtInfo:
    # **균일 가정에 쓰는 처방** (EMBRACE 표준 합산의 EBRT 항). 림프절 boost나 SIB의
    # 높은 처방은 여기 넣지 않는다 — 중심부 표적/OAR이 받는 골반 처방만 넣는다.
    phases: list[EbrtPhaseRx] = field(default_factory=list)
    # 환자별 EBRT DVH 지표 (EQD2 [Gy], 구조물별 α/β 적용). 없으면 처방 균일 가정만 가능.
    metrics_eqd2: dict[str, dict[str, float]] = field(default_factory=dict)

    def describe(self) -> str:
        return " + ".join(f"{p.dose_gy:g} Gy/{p.fractions} fx" for p in self.phases) or "없음"


@dataclass
class FractionRecord:
    index: int                                     # 1부터
    metrics: dict[str, dict[str, float]]           # 구조물 -> 지표 -> 물리선량 [Gy]
    label: str = ""


@dataclass
class Course:
    ebrt: EbrtInfo
    planned_fractions: int
    delivered: list[FractionRecord] = field(default_factory=list)

    @property
    def n_delivered(self) -> int:
        return len(self.delivered)

    @property
    def n_remaining(self) -> int:
        """현재 계획 중인 fraction을 포함한 남은 횟수 (최소 1)."""
        return max(self.planned_fractions - self.n_delivered, 1)

    @property
    def current_index(self) -> int:
        return self.n_delivered + 1

    def describe(self) -> str:
        # 한 계획으로 계획된 횟수를 모두 치료한다 (RTPLAN의 NumberOfFractionsPlanned)
        text = f"EBRT {self.ebrt.describe()}, BT 계획 {self.planned_fractions} fx"
        if self.n_delivered:
            text += (f" ({self.n_delivered} fx 완료, 이번 계획으로 남은 {self.n_remaining} fx 치료)")
        else:
            text += " (이 계획으로 전 회차 치료)"
        return text

    # ------------------------------------------------------------------
    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Course":
        e = d.get("ebrt") or {}
        return cls(
            ebrt=EbrtInfo(phases=[EbrtPhaseRx(**p) for p in e.get("phases", [])],
                          metrics_eqd2=e.get("metrics_eqd2", {})),
            planned_fractions=int(d["planned_fractions"]),
            delivered=[FractionRecord(**r) for r in d.get("delivered", [])],
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Course":
        with open(path, encoding="utf-8") as fh:
            return cls.from_json(json.load(fh))
