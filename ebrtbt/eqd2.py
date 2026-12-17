"""선형이차(LQ) 모델 EQD2 변환 — 스칼라와 numpy 배열 모두 받는다.

    EQD2 = D * (d + a/b) / (2 + a/b)        D: 총선량, d: 분할당 선량

가정: 불완전 회복·전체 치료기간(OTT) 보정 없음 (EMBRACE/GEC-ESTRO 관례).
"""

from __future__ import annotations

import numpy as np

AB_TARGET = 10.0
AB_OAR = 3.0


def eqd2(total_dose_gy, dose_per_fraction_gy, alpha_beta: float):
    """총선량 D, 분할당 선량 d -> EQD2 [Gy]."""
    D = np.asarray(total_dose_gy, dtype=float)
    d = np.asarray(dose_per_fraction_gy, dtype=float)
    out = D * (d + alpha_beta) / (2.0 + alpha_beta)
    return float(out) if out.ndim == 0 else out


def eqd2_fractionated(total_dose_gy, n_fractions: int, alpha_beta: float):
    """총선량을 n회 균등 분할로 받았을 때의 EQD2 (voxel별 d = D/n).

    EBRT에 쓴다. SIB처럼 voxel마다 총선량이 달라도 분할수는 같으므로 그대로 성립한다.
    """
    if n_fractions <= 0:
        raise ValueError("n_fractions는 1 이상이어야 합니다")
    D = np.asarray(total_dose_gy, dtype=float)
    return eqd2(D, D / float(n_fractions), alpha_beta)


def eqd2_single(dose_gy, alpha_beta: float):
    """1회 조사(BT 1 fraction)의 EQD2."""
    d = np.asarray(dose_gy, dtype=float)
    return eqd2(d, d, alpha_beta)


def physical_per_fraction(eqd2_budget_gy, n_fractions: int, alpha_beta: float):
    """EQD2 예산을 n회 균등 분할로 채우는 **분할당 물리선량** [Gy].

        n * d * (d + ab) / (2 + ab) = R
        => d = [-n*ab + sqrt((n*ab)^2 + 4*n*R*(2+ab))] / (2n)

    예산이 0 이하면 0을 반환한다 (여유 없음).
    """
    if n_fractions <= 0:
        raise ValueError("n_fractions는 1 이상이어야 합니다")
    R = np.maximum(np.asarray(eqd2_budget_gy, dtype=float), 0.0)
    n, ab = float(n_fractions), float(alpha_beta)
    out = (-n * ab + np.sqrt((n * ab) ** 2 + 4.0 * n * R * (2.0 + ab))) / (2.0 * n)
    return float(out) if out.ndim == 0 else out
