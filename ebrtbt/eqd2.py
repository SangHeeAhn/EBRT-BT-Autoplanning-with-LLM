"""Linear-quadratic (LQ) model EQD2 conversion — accepts both scalars and numpy arrays.

    EQD2 = D * (d + a/b) / (2 + a/b)        D: total dose, d: dose per fraction

Assumptions: no correction for incomplete repair or overall treatment time (OTT) (EMBRACE/GEC-ESTRO convention).
"""

from __future__ import annotations

import numpy as np

AB_TARGET = 10.0
AB_OAR = 3.0


def eqd2(total_dose_gy, dose_per_fraction_gy, alpha_beta: float):
    """Total dose D, dose per fraction d -> EQD2 [Gy]."""
    D = np.asarray(total_dose_gy, dtype=float)
    d = np.asarray(dose_per_fraction_gy, dtype=float)
    out = D * (d + alpha_beta) / (2.0 + alpha_beta)
    return float(out) if out.ndim == 0 else out


def eqd2_fractionated(total_dose_gy, n_fractions: int, alpha_beta: float):
    """EQD2 when the total dose is delivered in n equal fractions (per voxel d = D/n).

    Used for EBRT. Even if the total dose differs per voxel, as with SIB, the number of fractions is the same, so it still holds.
    """
    if n_fractions <= 0:
        raise ValueError("n_fractions는 1 이상이어야 합니다")
    D = np.asarray(total_dose_gy, dtype=float)
    return eqd2(D, D / float(n_fractions), alpha_beta)


def eqd2_single(dose_gy, alpha_beta: float):
    """EQD2 of a single irradiation (1 BT fraction)."""
    d = np.asarray(dose_gy, dtype=float)
    return eqd2(d, d, alpha_beta)


def physical_per_fraction(eqd2_budget_gy, n_fractions: int, alpha_beta: float):
    """**Physical dose per fraction** [Gy] that fills an EQD2 budget in n equal fractions.

        n * d * (d + ab) / (2 + ab) = R
        => d = [-n*ab + sqrt((n*ab)^2 + 4*n*R*(2+ab))] / (2n)

    Returns 0 if the budget is 0 or less (no margin).
    """
    if n_fractions <= 0:
        raise ValueError("n_fractions는 1 이상이어야 합니다")
    R = np.maximum(np.asarray(eqd2_budget_gy, dtype=float), 0.0)
    n, ab = float(n_fractions), float(alpha_beta)
    out = (-n * ab + np.sqrt((n * ab) ** 2 + 4.0 * n * R * (2.0 + ab))) / (2.0 * n)
    return float(out) if out.ndim == 0 else out
