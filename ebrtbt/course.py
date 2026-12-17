"""Treatment course record — the EBRT prescription and the metrics of the BT fractions delivered so far.

The guard and the budget calculation both start from this record.
    predicted total EQD2 = EBRT EQD2 + sum of completed BT fraction EQD2 + current-plan EQD2 x remaining count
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
    # **Prescription used for the uniform assumption** (the EBRT term of the EMBRACE standard summation). The higher
    # prescription of a nodal boost or SIB does not go here — only the pelvic prescription received by the central target/OARs.
    phases: list[EbrtPhaseRx] = field(default_factory=list)
    # Per-patient EBRT DVH metrics (EQD2 [Gy], per-structure α/β applied). Without them only the uniform prescription assumption is possible.
    metrics_eqd2: dict[str, dict[str, float]] = field(default_factory=dict)

    def describe(self) -> str:
        return " + ".join(f"{p.dose_gy:g} Gy/{p.fractions} fx" for p in self.phases) or "없음"


@dataclass
class FractionRecord:
    index: int                                     # 1-based
    metrics: dict[str, dict[str, float]]           # structure -> metric -> physical dose [Gy]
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
        """Remaining count including the fraction currently being planned (minimum 1)."""
        return max(self.planned_fractions - self.n_delivered, 1)

    @property
    def current_index(self) -> int:
        return self.n_delivered + 1

    def describe(self) -> str:
        # all fractions planned with one plan are delivered (NumberOfFractionsPlanned of the RTPLAN)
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
