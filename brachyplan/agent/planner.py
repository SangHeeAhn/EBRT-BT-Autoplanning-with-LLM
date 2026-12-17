"""Planner — the LLM proposes the next optimization parameters. + safety guards.

Design principles
---------
The LLM **never produces dwell times directly.** It only adjusts human-readable
optimization parameters (weights, target doses, smoothing coefficient), and the
actual dwell times are computed by a deterministic convex optimizer. Therefore
  (a) physical validity is guaranteed by code,
  (b) the objective is convex, so the optimization cannot fail, and
  (c) why the LLM did what it did can be audited as text.

Output format
---------
Instead of using structure names as dynamic keys, it takes an **enum-restricted list of adjustments**.
This is far more stable under grammar-based sampling (structured output), and small models
follow it well too. Unknown structures/fields cannot be generated in the first place.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .evaluator import PlanScore, findings_text, metrics_table
from .lm_client import LMStudioClient, LMStudioError

FIELDS = ("weight_under", "weight_over", "dose_min", "dose_max")

# Safe ranges — whatever the LLM outputs is clipped to these ranges
LIMITS = {
    "weight_under": (0.0, 1.0e6),
    "weight_over": (0.0, 1.0e6),
    "dose_min": (0.0, 100.0),
    "dose_max": (0.0, 500.0),
}
LAM_SMOOTH_LIMITS = (0.0, 10.0)


def build_schema(structures: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "reasoning": {
                "type": "string",
                "description": "한국어로만 2~3문장. 문제가 된 지표, 바꾼 것, 그렇게 바꾼 이유(필수)",
            },
            "adjustments": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "structure": {"type": "string", "enum": structures},
                        "field": {"type": "string", "enum": list(FIELDS)},
                        "value": {"type": "number"},
                    },
                    "required": ["structure", "field", "value"],
                    "additionalProperties": False,
                },
            },
            "lam_smooth": {
                "type": "number",
                "description": "dwell time 평활 계수. 바꾸지 않으려면 현재 값을 그대로",
            },
        },
        "required": ["reasoning", "adjustments"],
        "additionalProperties": False,
    }


SYSTEM_PROMPT = """당신은 자궁경부암 HDR 근접치료 계획을 담당하는 의학물리사입니다.

역할: 역최적화기의 **파라미터만** 조정합니다. dwell time을 직접 정하지 않습니다.
최적화기는 볼록 문제를 전역 최적으로 풉니다. 따라서 결과가 나쁘다면 그것은
최적화 실패가 아니라 **당신이 준 가중치/목표선량이 잘못된 것**입니다.

목적함수:
  J(t) = sum_s [ w_under_s * mean(max(0, dose_min_s - d)^2)
               + w_over_s  * mean(max(0, d - dose_max_s)^2) ]
       + lam_smooth * sum(인접 dwell time 차이^2)
  제약: 0 <= t <= t_max

**가중치는 구조물 크기에 따라 의미가 다릅니다 (매우 중요):**
벌점이 구조물 **전체 복셀의 평균**이라, D2cm3 목표처럼 상위 2 cm^3 만
문제인 경우 큰 구조물일수록 심하게 희석됩니다.
  예) Bladder 376 cm^3 에서 2 cm^3 는 전체의 0.5 %
      Rectum   30 cm^3 에서 2 cm^3 는 전체의 6.7 %
즉 같은 정도로 초과했더라도 Bladder는 Rectum보다 **10배 이상 큰 가중치**가
필요합니다. 큰 OAR(100 cm^3 이상)이 계속 초과하면 2배가 아니라
10~100배로 과감하게 올리십시오.

조정 규칙:
- 표적이 미달이면 그 표적의 weight_under를 올리거나, 여유가 있는 OAR의
  weight_over를 낮춥니다.
- OAR이 초과하면 그 OAR의 weight_over를 올립니다.
- 가중치는 배수로 움직이십시오. 1.05배 같은 미세 조정은 무의미합니다.
- [필수] 표시된 목표를 위반하면 점수가 크게 깎입니다. 그것부터 해결하십시오.
- 반대로 목표에 거의 닿았는데(1~2 % 이내) 계속 못 넘기면, 가중치를 더 키우기보다
  경쟁하는 다른 항목의 가중치를 낮추는 편이 나을 수 있습니다.

**변경 폭 규칙 (중요):**
- 필수 목표를 **위반 중**일 때는 과감하게 (10~100배) 움직여도 됩니다.
- 필수 목표를 **모두 충족한 상태**라면 **한 번에 2배 이내**로만 움직이십시오.
  이때는 이미 좋은 plan을 손에 쥐고 있는 상태입니다. 여러 OAR의 가중치를
  동시에 10배씩 낮추면 필수 목표가 한꺼번에 깨져 처음으로 되돌아갑니다.
  소프트 목표(표적 D90 가점)를 조금 더 얻으려다 필수 목표를 잃지 마십시오.
- 한 번에 조정할 항목은 **1~3개**로 좁히십시오. 여러 개를 동시에 바꾸면
  어느 것이 효과가 있었는지 알 수 없습니다.
- **표적에 dose_max를 걸지 마십시오.** 근접치료는 선원이 표적 안에 있어
  V150이 50~60%인 것이 정상입니다. 표적 dose_max를 걸면 커버리지가 무너집니다.
- lam_smooth가 0이면 dwell time이 몇 곳에 몰립니다. 0.01~0.2가 적정합니다.
- 한 번에 8개 이하만 조정하십시오. 모든 것을 동시에 바꾸면 원인을 알 수 없습니다.

절대 하지 말 것:
- 이력에서 이미 시도해 실패한 방향을 반복하지 마십시오.
- 필수([필수] 표시) 목표를 희생해 점수를 올리려 하지 마십시오."""


@dataclass
class Proposal:
    reasoning: str
    params: dict                      # OptimizationProblem.set_weights() format
    raw: dict = field(default_factory=dict, repr=False)
    clipped: list[str] = field(default_factory=list)
    source: str = "llm"               # "llm" | "heuristic"
    # --- Instrumentation ------------------------------------------------
    # Time actually spent obtaining this proposal. With the LLM enabled this is almost
    # all of the pipeline's total time (the optimization itself is about 0.2 s per
    # iteration). If it is not visible it gets mistaken for "the optimization is slow", so always record it.
    elapsed_s: float = 0.0
    n_calls: int = 0                  # number of LLM calls spent on this proposal (including retries)


# ---------------------------------------------------------------------------
def sanitize(raw: dict, valid_structures: list[str]) -> tuple[dict, list[str]]:
    """Convert the LLM output to the set_weights() format and enforce the ranges.

    Even with structured output the model can stray from the schema
    (especially small quantized models), so we defend once more here.
    """
    notes: list[str] = []
    structures: dict[str, dict] = {}

    for item in raw.get("adjustments") or []:
        if not isinstance(item, dict):
            notes.append("adjustments 항목이 객체가 아님 — 무시")
            continue
        s = item.get("structure")
        f = item.get("field")
        v = item.get("value")
        if s not in valid_structures:
            notes.append(f"알 수 없는 구조물 '{s}' — 무시")
            continue
        if f not in FIELDS:
            notes.append(f"알 수 없는 필드 '{f}' — 무시")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            notes.append(f"{s}.{f} 값이 숫자가 아님 ({v!r}) — 무시")
            continue
        if v != v or v in (float("inf"), float("-inf")):
            notes.append(f"{s}.{f} 값이 NaN/Inf — 무시")
            continue
        lo, hi = LIMITS[f]
        if not (lo <= v <= hi):
            notes.append(f"{s}.{f} {v:g} -> {min(max(v, lo), hi):g} 로 clip")
            v = min(max(v, lo), hi)
        structures.setdefault(s, {})[f] = v

    out: dict = {}
    if structures:
        out["structures"] = structures

    if "lam_smooth" in raw and raw["lam_smooth"] is not None:
        try:
            v = float(raw["lam_smooth"])
            lo, hi = LAM_SMOOTH_LIMITS
            if v != v:
                notes.append("lam_smooth가 NaN — 무시")
            else:
                if not (lo <= v <= hi):
                    notes.append(f"lam_smooth {v:g} -> {min(max(v, lo), hi):g} 로 clip")
                    v = min(max(v, lo), hi)
                out["lam_smooth"] = v
        except (TypeError, ValueError):
            notes.append(f"lam_smooth가 숫자가 아님 ({raw['lam_smooth']!r}) — 무시")

    return out, notes


def apply_trust_region(
    params: dict,
    current: dict,
    max_factor: float,
) -> list[str]:
    """Limit the weight change to [1/f, f] times the current value (in-place modification).

    Why this is needed — a problem confirmed by measurement
    ---------------------------------
    In a real LLM run (qwen3.6-35b), right after obtaining a plan that met every mandatory goal (score 99.0),
    it reasoned "the OARs have margin, so let's push the target harder" and **lowered the weights of 6 OARs
    by 10x at once.** The direction of the judgment was right, but the step was too large and the mandatory goals
    all broke at once (69.4), and the next 4 iterations were wasted on recovery (152 s per call).

    So once the mandatory goals are met, the change size is narrowed by code.
    While still in violation, it is left wide open (large weights are actually needed).
    """
    notes: list[str] = []
    if max_factor <= 0:
        return notes
    cur_s = current.get("structures", {})
    for name, fields in (params.get("structures") or {}).items():
        for f in ("weight_under", "weight_over"):
            if f not in fields:
                continue
            base = (cur_s.get(name) or {}).get(f)
            if base is None:
                continue
            base = float(base)
            if base <= 0:
                continue
            lo, hi = base / max_factor, base * max_factor
            v = float(fields[f])
            if not (lo <= v <= hi):
                clipped = min(max(v, lo), hi)
                notes.append(
                    f"{name}.{f} {v:g} -> {clipped:g} "
                    f"(필수 목표 충족 상태이므로 {max_factor:g}배 이내로 제한)"
                )
                fields[f] = clipped
    return notes


def limit_adjustment_count(params: dict, current: dict, max_items: int) -> list[str]:
    """Limit the number of adjustment items. Keep those with the largest change (in-place modification).

    Moving **several OARs at once** while the mandatory goals are met breaks them
    all at once. Measured: lowering 6 OAR weights simultaneously gave 99.0 -> 69.4.
    Changing one or two at a time also shows which one had the effect.
    """
    notes: list[str] = []
    structs = params.get("structures") or {}
    flat: list[tuple[float, str, str, float]] = []
    cur_s = current.get("structures", {})
    for name, fields in structs.items():
        for f, v in fields.items():
            base = (cur_s.get(name) or {}).get(f)
            if base and float(base) > 0:
                ratio = abs(np.log(max(float(v), 1e-12) / float(base)))
            else:
                ratio = float("inf")
            flat.append((ratio, name, f, v))
    if len(flat) <= max_items:
        return notes

    flat.sort(key=lambda x: -x[0])
    keep = flat[:max_items]
    dropped = flat[max_items:]
    new_structs: dict[str, dict] = {}
    for _, name, f, v in keep:
        new_structs.setdefault(name, {})[f] = v
    params["structures"] = new_structs
    notes.append(
        f"조정 {len(flat)}건 -> {max_items}건으로 축소 "
        f"(동시 변경 과다). 보류: "
        + ", ".join(f"{n}.{f}" for _, n, f, _ in dropped[:5])
    )
    return notes


def enforce_no_target_dose_max(params: dict, target_names: tuple[str, ...]) -> list[str]:
    """Block proposals that put dose_max on a target (a pitfall confirmed by measurement in Phase 2)."""
    notes = []
    for s in list(params.get("structures", {})):
        if s in target_names and "dose_max" in params["structures"][s]:
            del params["structures"][s]["dose_max"]
            notes.append(f"{s}.dose_max 제안 차단 (표적 hot spot 제약은 커버리지를 무너뜨림)")
            if not params["structures"][s]:
                del params["structures"][s]
    return notes


# ---------------------------------------------------------------------------
def build_user_message(
    score: PlanScore,
    metrics: dict,
    current_params: dict,
    goals_text: str,
    history_text: str,
    iteration: int,
    max_iter: int,
    status_note: str = "",
) -> str:
    head = f"[반복 {iteration}/{max_iter}]"
    if status_note:
        head += f"\n\n>>> {status_note}"
    return f"""{head}

## 임상 목표
{goals_text}

## 현재 plan의 DVH
{metrics_table(metrics)}

## 목표 달성 현황
{score.table()}

## 문제점
{findings_text(score, metrics)}

## 현재 최적화 파라미터
{json.dumps(current_params, ensure_ascii=False, indent=1)}

## 지금까지의 시도
{history_text}

위를 근거로 다음에 시도할 파라미터 조정을 제안하십시오."""


class Planner:
    """LLM-based parameter proposer. Falls back to a heuristic when LM Studio is unavailable."""

    def __init__(
        self,
        client: LMStudioClient | None,
        structures: list[str],
        target_names: tuple[str, ...] = ("GTV", "HR_CTV", "IR_CTV"),
        seed: int | None = 0,
        use_schema: bool = True,
    ):
        self.client = client
        self.structures = list(structures)
        self.target_names = target_names
        self.schema = build_schema(self.structures)
        self.seed = seed
        self.use_schema = use_schema
        self.failures = 0
        self.consecutive_failures = 0
        self.max_consecutive_failures = 2   # after this many consecutive failures the remaining iterations use the heuristic
        self.llm_disabled = False
        self.schema_disabled = False   # whether the schema has been turned off to work around #1773
        self.notes: list[str] = []

    # ------------------------------------------------------------------
    def _schema_instruction(self) -> str:
        """Specify the format through the prompt when the schema is not used."""
        return (
            "\n\n---\n**반드시 아래 형식의 JSON 객체 하나만** 출력하십시오. "
            "설명이나 코드펜스 없이 JSON만.\n"
            "{\n"
            '  "reasoning": "한국어로만 2~3문장: 문제가 된 지표, 바꾼 것, 그렇게 바꾼 이유",\n'
            '  "adjustments": [\n'
            '    {"structure": "<구조물>", "field": "<필드>", "value": <숫자>}\n'
            "  ],\n"
            '  "lam_smooth": <숫자>\n'
            "}\n"
            f"structure 는 다음 중 하나: {', '.join(self.structures)}\n"
            f"field 는 다음 중 하나: {', '.join(FIELDS)}\n"
            "adjustments 는 8개 이하."
        )

    def _call(self, msg: str, with_schema: bool):
        user = msg if with_schema else msg + self._schema_instruction()
        return self.client.chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": user}],
            json_schema=self.schema if with_schema else None,
            schema_name="plan_adjustment",
            seed=self.seed,
        )

    # ------------------------------------------------------------------
    def propose(self, max_change_factor: float = 0.0,
                max_adjustments: int = 0, **kw) -> Proposal:
        """Propose the next parameters.

        If max_change_factor > 0, the weight change is limited to within that multiple of
        the current value (used when the mandatory goals are already met).
        """
        current = kw.get("current_params", {})
        if self.client is None or self.llm_disabled:
            p = self._heuristic(**kw)
            if self.llm_disabled:
                p.reasoning = "[LLM 비활성 — 연속 실패 후 휴리스틱으로 진행] " + p.reasoning
            p.clipped += apply_trust_region(p.params, current, max_change_factor)
            if max_adjustments:
                p.clipped += limit_adjustment_count(p.params, current, max_adjustments)
            return p

        msg = build_user_message(**kw)
        attempts: list[bool] = []
        if self.use_schema and not self.schema_disabled:
            attempts.append(True)
        attempts.append(False)      # prompt only, without the schema (workaround for reasoning models)

        raw = None
        errors: list[str] = []
        used_schema = None
        from_reasoning = False
        spent = 0.0          # total time spent including retries [s]
        n_calls = 0
        for with_schema in attempts:
            t_call = time.perf_counter()
            n_calls += 1
            try:
                res = self._call(msg, with_schema)
                raw = res.json()
                used_schema = with_schema
                from_reasoning = res.from_reasoning
                spent += time.perf_counter() - t_call
                break
            except (LMStudioError, ValueError) as e:
                spent += time.perf_counter() - t_call
                errors.append(f"{'스키마 사용' if with_schema else '스키마 없이'}: {e}")
                if with_schema:
                    # if structured output fails, do not try it in later iterations
                    # (LM Studio issue #1773 — common with reasoning models)
                    #
                    # This first failure **throws away an entire call.** With reasoning
                    # models a call takes around 150 s, so that alone costs 2-3 minutes.
                    # Tell the user it can be skipped with --no-schema on the next run.
                    self.schema_disabled = True
                    self.notes.append(
                        f"structured output 실패 -> 이후 스키마 없이 진행합니다 "
                        f"(LM Studio 이슈 #1773 회피). 이 시도에 "
                        f"{time.perf_counter() - t_call:.0f}초를 버렸습니다 — "
                        f"이 모델을 계속 쓴다면 다음부터 --no-schema 를 주십시오"
                    )

        if raw is None:
            self.failures += 1
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_consecutive_failures:
                # Waiting for the timeout every iteration would take hours over 12 iterations. Consecutive failures
                # mean the model cannot answer with this setup, so the remaining iterations use the heuristic.
                self.llm_disabled = True
                self.notes.append(
                    f"LLM 연속 {self.consecutive_failures}회 실패 -> 남은 반복은 휴리스틱으로 "
                    f"진행합니다. 원인 확인: python run_phase3.py --check "
                    f"(응답 시간 측정), --no-think / --max-tokens 축소 / 작은 모델")
            p = self._heuristic(**kw)
            p.reasoning = "[LLM 실패 -> 휴리스틱 폴백]\n" + "\n".join(errors) + \
                          "\n" + p.reasoning
            p.elapsed_s, p.n_calls = spent, n_calls
            return p
        self.consecutive_failures = 0

        params, notes = sanitize(raw, self.structures)
        notes += enforce_no_target_dose_max(params, self.target_names)
        notes += apply_trust_region(params, current, max_change_factor)
        if max_adjustments:
            notes += limit_adjustment_count(params, current, max_adjustments)
        if used_schema is False and self.use_schema:
            notes.insert(0, "스키마 없이 프롬프트 지시로 응답 받음")
        if from_reasoning:
            notes.insert(0, "content가 비어 reasoning_content에서 JSON을 회수함")

        if not params:
            self.failures += 1
            p = self._heuristic(**kw)
            p.reasoning = ("[LLM이 유효한 조정을 내놓지 못함 -> 휴리스틱 폴백] "
                           + str(raw.get("reasoning", ""))[:200] + "\n" + p.reasoning)
            p.clipped = notes
            p.elapsed_s, p.n_calls = spent, n_calls
            return p
        return Proposal(reasoning=str(raw.get("reasoning", "")).strip(),
                        params=params, raw=raw, clipped=notes, source="llm",
                        elapsed_s=spent, n_calls=n_calls)

    # ------------------------------------------------------------------
    def _heuristic(self, score: PlanScore, current_params: dict,
                   metrics: dict | None = None, **_) -> Proposal:  # noqa: D401
        """Rule-based fallback that works without an LLM.

        Raises the weights of unmet goals. The raise is **corrected by structure volume** —
        because the penalty is the mean over all voxels, so the larger the structure the more a
        D2cm3 excess is diluted (in a 376 cm^3 Bladder, 2 cm^3 is only 0.5 %).
        Mandatory-goal violations are moved more strongly.
        """
        cur = current_params.get("structures", {})
        metrics = metrics or {}
        adj: dict[str, dict] = {}
        lines = []

        def dilution(name: str) -> float:
            """Inverse of the fraction of the total volume that 2 cm^3 takes up for a D2cm3 goal."""
            vol = float((metrics.get(name) or {}).get("volume_cm3", 0.0))
            return max(1.0, vol / 2.0 / 15.0)   # normalized to 30 cm^3

        misses = [r for r in score.results if not r.ok]
        for r in sorted(misses, key=lambda r: (not r.goal.hard, r.margin_pct))[:4]:
            s = r.goal.structure
            if s not in self.structures:
                continue
            base = 2.0 if abs(r.margin_pct) < 10 else 4.0
            if r.goal.hard:
                base *= 2.0
            if r.goal.kind == "max":
                factor = base * dilution(s)
                w = float(cur.get(s, {}).get("weight_over", 1.0) or 1.0)
                adj.setdefault(s, {})["weight_over"] = min(w * factor, LIMITS["weight_over"][1])
                lines.append(f"{s} 초과 {abs(r.margin_pct):.1f}% -> weight_over x{factor:.1f}")
            else:
                w = float(cur.get(s, {}).get("weight_under", 1.0) or 1.0)
                adj.setdefault(s, {})["weight_under"] = min(w * base,
                                                            LIMITS["weight_under"][1])
                lines.append(f"{s} 미달 {abs(r.margin_pct):.1f}% -> weight_under x{base:g}")

        if not adj:  # all met — lower the pressure on OARs with large margin to push the target further
            slack = sorted((r for r in score.results if r.ok and r.goal.kind == "max"),
                           key=lambda r: -r.margin_pct)[:2]
            for r in slack:
                s = r.goal.structure
                if s not in self.structures:
                    continue
                w = float(cur.get(s, {}).get("weight_over", 1.0) or 1.0)
                adj.setdefault(s, {})["weight_over"] = max(w * 0.5, 1e-3)
                lines.append(f"{s} 여유 {r.margin_pct:.0f}% -> weight_over x0.5")

        return Proposal(
            reasoning="휴리스틱: " + ("; ".join(lines) if lines else "조정 없음"),
            params={"structures": adj} if adj else {},
            source="heuristic",
        )
