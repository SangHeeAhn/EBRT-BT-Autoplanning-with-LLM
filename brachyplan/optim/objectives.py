"""Objective function for dwell-time inverse optimization.

Mathematical form
-----------
dose = A^T t   (A: (n_dwell, n_voxel) [Gy/s],  t: dwell time [s])

    J(t) = sum_s [ w_s^under * mean( max(0, Dmin_s - d_i)^2 )
                 + w_s^over  * mean( max(0, d_i - Dmax_s)^2 ) ]
         + lam_smooth * sum_over_channels sum_k (t_k - t_{k+1})^2
         + lam_total  * (sum_k t_k - T_ref)^2
    s.t.  0 <= t_k <= t_max

Properties
----
* max(0, ·)^2 is a convex, differentiable composition of an affine function, so **J is convex and C^1**.
  The box constraints are also convex, so a global optimum is guaranteed (no local minima).
* Hence any projected-gradient-type method converges to the same solution from any starting point.
  Even when the LLM changes the weights in Phase 3, a "bad plan because the optimization failed" cannot
  occur; everything reduces to the choice of weights — this is the core rationale for the design that
  uses the LLM only as a parameter tuner.

Meaning of the smoothness term
--------------------
A known drawback of IPSA is that it concentrates excessively long times on particular dwells
(Poder 2016, Yoshio 2018). A quadratic penalty on the difference between adjacent dwell times gives
a clinically smoother distribution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict

import numpy as np


# ---------------------------------------------------------------------------
@dataclass
class StructureObjective:
    """Dose objective for one structure.

    dose_min : penalize voxels below this value (target coverage)
    dose_max : penalize voxels above this value (OAR sparing / target hot-spot suppression)
    """

    name: str
    dose_min: float | None = None
    dose_max: float | None = None
    weight_under: float = 0.0
    weight_over: float = 0.0

    def validate(self) -> None:
        if self.dose_min is not None and self.dose_min < 0:
            raise ValueError(f"{self.name}: dose_min < 0")
        if self.dose_max is not None and self.dose_max < 0:
            raise ValueError(f"{self.name}: dose_max < 0")
        if (self.dose_min is not None and self.dose_max is not None
                and self.dose_min > self.dose_max):
            raise ValueError(f"{self.name}: dose_min > dose_max")
        if self.weight_under < 0 or self.weight_over < 0:
            raise ValueError(f"{self.name}: 가중치는 음수일 수 없습니다")


@dataclass
class OptimizationProblem:
    """Optimization problem bundling the per-structure kernels and objectives.

    kernels[name] : (n_dwell, n_voxel_s) [Gy/s]
    """

    kernels: dict[str, np.ndarray]
    objectives: list[StructureObjective]
    channel_of: np.ndarray                    # (n_dwell,) channel number
    t_max: float = 60.0                       # maximum time per dwell [s]
    lam_smooth: float = 0.0
    lam_total: float = 0.0
    total_time_ref: float | None = None       # T_ref [s]
    _obj_by_name: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        for o in self.objectives:
            o.validate()
            if o.name not in self.kernels:
                raise KeyError(f"목표 '{o.name}'에 해당하는 kernel이 없습니다")
        self._obj_by_name = {o.name: o for o in self.objectives}
        n = self.n_dwell
        for name, K in self.kernels.items():
            if K.shape[0] != n:
                raise ValueError(f"kernel '{name}'의 dwell 수 불일치: {K.shape[0]} != {n}")
        if len(self.channel_of) != n:
            raise ValueError("channel_of 길이가 dwell 수와 다릅니다")

    @property
    def n_dwell(self) -> int:
        return int(next(iter(self.kernels.values())).shape[0])

    # ------------------------------------------------------------------
    def _smooth_pairs(self) -> list[tuple[int, int]]:
        """Pairs of adjacent dwell indices within the same channel.

        Dwells are assumed to be stored in order, channel by channel
        (dicom_loader builds them that way).
        """
        pairs: list[tuple[int, int]] = []
        ch = np.asarray(self.channel_of)
        for c in np.unique(ch):
            idx = np.flatnonzero(ch == c)
            pairs.extend(zip(idx[:-1], idx[1:]))
        return pairs

    # ------------------------------------------------------------------
    def value_and_grad(self, t: np.ndarray) -> tuple[float, np.ndarray]:
        """Compute J(t) and dJ/dt together."""
        t = np.asarray(t, dtype=float)
        J = 0.0
        grad = np.zeros_like(t)

        for o in self.objectives:
            K = self.kernels[o.name]          # (n_dwell, n_vox)
            n_vox = K.shape[1]
            if n_vox == 0:
                continue
            d = K.T @ t                        # (n_vox,) [Gy]

            if o.dose_min is not None and o.weight_under > 0:
                short = np.maximum(0.0, o.dose_min - d)
                J += o.weight_under * float(np.mean(short ** 2))
                # dJ/dd = -2w/n * short
                grad += K @ (-2.0 * o.weight_under / n_vox * short)

            if o.dose_max is not None and o.weight_over > 0:
                over = np.maximum(0.0, d - o.dose_max)
                J += o.weight_over * float(np.mean(over ** 2))
                grad += K @ (2.0 * o.weight_over / n_vox * over)

        if self.lam_smooth > 0:
            for i, j in self._smooth_pairs():
                diff = t[i] - t[j]
                J += self.lam_smooth * diff ** 2
                grad[i] += 2.0 * self.lam_smooth * diff
                grad[j] -= 2.0 * self.lam_smooth * diff

        if self.lam_total > 0 and self.total_time_ref is not None:
            diff = float(np.sum(t)) - self.total_time_ref
            J += self.lam_total * diff ** 2
            grad += 2.0 * self.lam_total * diff

        return J, grad

    def value(self, t: np.ndarray) -> float:
        return self.value_and_grad(t)[0]

    # ------------------------------------------------------------------
    def set_weights(self, params: dict) -> None:
        """Apply the parameters produced by the LLM (Phase 3).

        Format:
            {"structures": {"HR_CTV": {"dose_min": 5.0, "weight_under": 100}, ...},
             "lam_smooth": 0.01, "lam_total": 0.0}
        Unknown keys are not ignored; an exception is raised (early detection of bad LLM output).
        """
        allowed_struct = {"dose_min", "dose_max", "weight_under", "weight_over"}
        allowed_top = {"structures", "lam_smooth", "lam_total", "total_time_ref"}

        unknown = set(params) - allowed_top
        if unknown:
            raise KeyError(f"알 수 없는 최상위 키: {sorted(unknown)}")

        for name, upd in (params.get("structures") or {}).items():
            if name not in self._obj_by_name:
                raise KeyError(f"알 수 없는 구조물: {name}")
            bad = set(upd) - allowed_struct
            if bad:
                raise KeyError(f"{name}: 알 수 없는 필드 {sorted(bad)}")
            o = self._obj_by_name[name]
            for k, v in upd.items():
                setattr(o, k, None if v is None else float(v))
            o.validate()

        for k in ("lam_smooth", "lam_total", "total_time_ref"):
            if k in params and params[k] is not None:
                v = float(params[k])
                if k != "total_time_ref" and v < 0:
                    raise ValueError(f"{k} < 0")
                setattr(self, k, v)

    def load_weights(self, full: dict) -> None:
        """Restore a get_weights() dump as a **full replacement**.

        set_weights() merges, so it cannot return to a previous state. Used to recover the best
        state when the agent has wrecked the plan with a bad proposal.
        """
        for name, vals in (full.get("structures") or {}).items():
            o = self._obj_by_name.get(name)
            if o is None:
                continue
            for k in ("dose_min", "dose_max", "weight_under", "weight_over"):
                if k in vals:
                    v = vals[k]
                    setattr(o, k, None if v is None else float(v))
            o.validate()
        for k in ("lam_smooth", "lam_total", "total_time_ref"):
            if k in full and full[k] is not None:
                setattr(self, k, float(full[k]))

    def get_weights(self) -> dict:
        return {
            "structures": {o.name: {
                "dose_min": o.dose_min, "dose_max": o.dose_max,
                "weight_under": o.weight_under, "weight_over": o.weight_over,
            } for o in self.objectives},
            "lam_smooth": self.lam_smooth,
            "lam_total": self.lam_total,
            "total_time_ref": self.total_time_ref,
        }


# ---------------------------------------------------------------------------
def default_objectives(
    prescription_gy: float,
    target_names: tuple[str, ...] = ("HR_CTV",),
    oar_limits: dict[str, float] | None = None,
    oar_weight: float = 1.0,
    target_weight_under: float = 100.0,
    target_weight_over: float = 1.0,
    hot_spot_factor: float | None = None,
) -> list[StructureObjective]:
    """Default objective set.

    Targets: dose_min = prescription dose. dose_max is **not set by default.**
    OAR : dose_max = oar_limits[name]  (clinical plan value or institutional protocol value)

    Why hot_spot_factor must not be applied (confirmed by measurement)
    ---------------------------------------------------
    In brachytherapy the source is **inside** the target, so high-dose regions are unavoidable.
    In the clinical plan of this case the HR-CTV has D50 = 8.0 Gy, V150 = 57 %, V200 = 29 %,
    Dmax = 771 Gy, so more than half of the target exceeds 150 % of the prescription. This is normal.

    Setting dose_max = prescription x 1.5 as in external beam radiotherapy (EBRT) makes the optimizer suppress
    the dwell times and D90 actually gets worse. Measured: hot_spot 1.5 -> D90 4.87 Gy (clinical 5.57),
    and all OARs worsen too. Removing hot_spot gives D90 5.70 Gy and improves most OARs.

    If hot spots really must be controlled, set a much higher value such as 400-600 % of the prescription
    with a weak weight (D90 still suffers).

    NOTE: Specific EMBRACE-II D2cm3 values are not hard-coded here.
          Check the protocol text and put them in the goals JSON, or use the clinical plan values as the reference.
    """
    objs = [
        StructureObjective(
            name=n,
            dose_min=prescription_gy,
            dose_max=(None if hot_spot_factor is None
                      else prescription_gy * hot_spot_factor),
            weight_under=target_weight_under,
            weight_over=(0.0 if hot_spot_factor is None else target_weight_over),
        )
        for n in target_names
    ]
    for name, limit in (oar_limits or {}).items():
        objs.append(StructureObjective(name=name, dose_max=float(limit),
                                       weight_over=oar_weight))
    return objs


def objectives_from_goals(
    goals,
    primary_target: str,
    secondary_target: str | None = None,
    available: set[str] | None = None,
    target_weight_under: float = 100.0,
    secondary_weight_under: float = 50.0,
    oar_weight: float = 1.0,
) -> list[StructureObjective]:
    """Derive the optimization parameters from the evaluation goals.

    Why this is needed
    -----------
    Previously the goals came from the EMBRACE-II protocol while the optimizer's OAR upper bounds came from the
    **measured D2cm3 of the clinical plan**. Because the sources were mixed,

      * it could not be applied to new patients (where the clinical plan's dwell times are not yet meaningful), and
      * "what the optimization was based on" could not be explained in one line.

    Measured: in the same case, replacing only the upper bounds with uniform-time plan values instead of the clinical
    values moved HR_CTV D90 from 6.81 to 7.51 Gy. That is, the clinical dwell times directly affect
    the result. Deriving from the goals removes this path, and the dependence on the clinical plan
    is reduced to **geometry (dwell positions) + source + prescription** only.

    Rules
    ----
    Collect the goals per structure and set
      dose_min = max(limit of min-type goals)   (strictest lower bound = planning aim)
      dose_max = min(limit of max-type goals)   (strictest upper bound = planning aim)
    The weights are
      primary target   -> weight_under = target_weight_under
      secondary target -> weight_under = secondary_weight_under
      other targets (e.g. GTV) -> 0  (a 'knob' the agent can raise)
      structures with an upper bound -> weight_over = oar_weight

    The principle of not setting dose_max on targets is unchanged (see default_objectives).
    """
    by_name: dict[str, dict[str, list[float]]] = {}
    for g in goals:
        if available is not None and g.structure not in available:
            continue
        slot = by_name.setdefault(g.structure, {"min": [], "max": []})
        if g.kind in slot:
            slot[g.kind].append(float(g.limit))

    objs: list[StructureObjective] = []
    for name, lim in by_name.items():
        dose_min = max(lim["min"]) if lim["min"] else None
        dose_max = min(lim["max"]) if lim["max"] else None
        if name == primary_target:
            w_under = target_weight_under
        elif secondary_target and name == secondary_target:
            w_under = secondary_weight_under
        else:
            w_under = 0.0
        if dose_min is None:
            w_under = 0.0
        w_over = oar_weight if dose_max is not None else 0.0
        # no upper bound on targets (brachytherapy hot spots are normal)
        if dose_min is not None and dose_max is not None:
            dose_max, w_over = None, 0.0
        objs.append(StructureObjective(name=name, dose_min=dose_min,
                                       dose_max=dose_max,
                                       weight_under=w_under, weight_over=w_over))
    objs.sort(key=lambda o: (o.name != primary_target, o.name))
    return objs


def save_objectives(objs: list[StructureObjective], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([asdict(o) for o in objs], fh, indent=1, ensure_ascii=False)


def load_objectives(path: str) -> list[StructureObjective]:
    with open(path, encoding="utf-8") as fh:
        return [StructureObjective(**d) for d in json.load(fh)]
