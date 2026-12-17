"""Plan query tools — let the model look up the key points of a plan itself while adjusting it (MCP style).

Until now the model received only the metric table (plus figures in vlm). That alone cannot tell it "which part
of which organ is high because of which catheter" or "what actually moves, and by how much, if this weight is
raised", so it moved weights by guesswork. This module provides tools that answer those questions **by deterministic calculation**.

  plan_key_points     : key points — where each organ's high-dose 2 cm³ and the target's low-dose region are,
                        and which catheters / dwell positions produce that dose
  tradeoff            : how much each organ rises when the target D90 is raised (uniform scaling, exact values)
  weight_sensitivity  : how the guard table changes when the weights are moved one at a time
  try_adjustment      : run an adjustment in advance before committing it (what-if). Does not change state
  protocol_guidance   : planning principles and priorities of the EMBRACE II protocol

Supporting literature
  - Shen et al. PMB 2019 (weight-tuning policy): adjust by observing how the metrics respond to weight changes
    -> weight_sensitivity
  - GPT-RadPlan (arXiv:2406.15609), Wei et al. Radiat Oncol 2025: feed evaluation results back and adjust iteratively
    -> evaluate in advance within a single call via try_adjustment
  - Oud 2020 / Rossi 2025 (BiCycle wish-list): solve the constraints in priority order
    -> priority_order
  - EMBRACE II protocol section 10.6: limits first, lowering the vaginal dose, handling of mobile bowel
    -> protocol_guidance

Relation to the research direction: the tools only **read and pre-compute**. The principle that the model does not
set dwell times directly is unchanged — the model still outputs only weights and target doses, the convex optimizer computes the dwell times,
and the final pass/fail is decided by the guard, which recomputes the metrics from the dwell times.
"""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager

import numpy as np

from brachyplan.agent.planner import apply_trust_region, enforce_no_target_dose_max, limit_adjustment_count, sanitize
from brachyplan.optim.optimizer import optimize_dwell_times

from ..guard import NOT_EVALUATED, OK, REJECT, WARN, validate_plan

TARGETS = ("GTV", "HR_CTV", "IR_CTV", "PointA")
MOBILE = ("Sigmoid", "Bowel")


# ---------------------------------------------------------------------------
# Shared calculations
# ---------------------------------------------------------------------------
@contextmanager
def _keep_last_t(fr):
    """fraction.evaluate() remembers the last dwell times (so the figures follow). Keep queries from changing that."""
    saved = None if fr.last_t is None else fr.last_t.copy()
    try:
        yield
    finally:
        fr.last_t = saved


def guard_of(session, t, with_institution: bool = True):
    """Recompute the metrics from the dwell times and feed them to the guard (the reference voxel accumulation is not computed)."""
    fr = session.fraction
    with _keep_last_t(fr):
        metrics = fr.evaluate(t)
    return validate_plan(metrics, session.course, session.cfg, session.basis,
                         dwell_times=t if with_institution else None,
                         initial_dwell_times=fr.initial_t if with_institution else None)


def totals_of(report) -> dict[str, dict]:
    """Guard report -> {constraint key: predicted total EQD2, aim, limit, verdict}."""
    out = {}
    for r in report.rows:
        if r.status == NOT_EVALUATED or r.projection is None:
            continue
        c = r.constraint
        out[c.key] = {"label": c.label(), "structure": c.structure, "kind": c.kind, "type": c.type,
                      "total": round(float(r.projection.total), 2),
                      "this_fraction_gy": round(float(r.projection.current_physical), 3),
                      "aim": c.aim, "aim_upper": c.aim_upper, "limit": c.limit, "status": r.status}
    return out


def _level(row: dict) -> int | None:
    """Protocol priority (smaller = earlier). None for items that are met."""
    s, name, target = row["status"], row["structure"], row["type"] == "target"
    if s == REJECT:
        if target:
            return 1                                  # target limit
        return 3 if name in MOBILE else 2             # OAR limit (mobile bowel comes after)
    if s == WARN:
        if name == "RV_point":
            return 4                                  # vaginal dose: the protocol's first-priority aim
        if name == "HR_CTV" and row["label"].endswith("D90"):
            return 5
        if target:
            return 6
        return 8 if name in MOBILE else 7
    return None


LEVEL_NAME = {1: "표적 limit", 2: "장기 limit", 3: "장기 limit (움직이는 장)", 4: "질 선량 aim (RV point)",
              5: "CTV-HR D90 aim", 6: "그 밖의 표적 aim", 7: "장기 aim", 8: "장기 aim (움직이는 장)"}


def priority_order(report) -> list[dict]:
    """Unmet items in protocol priority order (wish-list). The first one is what to solve first now."""
    rows = []
    for key, row in totals_of(report).items():
        lv = _level(row)
        if lv is None:
            continue
        ref = row["limit"] if row["status"] == REJECT else (
            row["aim_upper"] if row["kind"] == "min" and row["aim"] is not None
            and row["total"] >= row["aim"] else row["aim"])
        gap = abs(row["total"] - ref) if ref is not None else 0.0
        rows.append({"key": key, "label": row["label"], "level": lv, "level_name": LEVEL_NAME[lv],
                     "total": row["total"], "reference": ref, "gap_gy": round(gap, 2)})
    return sorted(rows, key=lambda r: (r["level"], -r["gap_gy"]))


def _direction(v: np.ndarray) -> str:
    """Patient-coordinate vector [mm] in words (x: patient left +, y: posterior +, z: cranial +)."""
    names = (("오른쪽", "왼쪽"), ("앞", "뒤"), ("발 쪽", "머리 쪽"))
    parts = [f"{names[i][int(v[i] > 0)]} {abs(v[i]):.0f} mm" for i in np.argsort(-np.abs(v)) if abs(v[i]) >= 2.0]
    return ", ".join(parts[:2]) or "선원 중심과 거의 같은 위치"


def _contributors(K: np.ndarray, t: np.ndarray, channel_of: np.ndarray, top: int) -> tuple[list, list]:
    """Per-channel and per-dwell contribution fractions to the mean dose of a region of interest. K: (n_dwell, n_points)."""
    c = np.asarray(t, dtype=float) * K.mean(axis=1)
    total = float(c.sum()) or 1.0
    channels = [{"channel": int(ch), "share_pct": round(100.0 * float(c[channel_of == ch].sum()) / total, 1)}
                for ch in np.unique(channel_of)]
    channels.sort(key=lambda x: -x["share_pct"])
    order = {int(ch): np.flatnonzero(channel_of == ch) for ch in np.unique(channel_of)}
    dwells = []
    for j in np.argsort(-c)[:top]:
        ch = int(channel_of[j])
        dwells.append({"channel": ch, "position_in_channel": int(np.flatnonzero(order[ch] == j)[0]) + 1,
                       "n_positions": int(len(order[ch])), "time_s": round(float(t[j]), 1),
                       "share_pct": round(100.0 * float(c[j]) / total, 1)})
    return channels, dwells


def key_points(session, t, top: int = 3) -> dict:
    """Key points of the plan: each organ's high-dose 2 cm³, the target's low-dose region, reference points. Together with what produces that dose."""
    fr, cfg = session.fraction, session.cfg
    ctx = fr.ctx
    t = np.asarray(t, dtype=float)
    channel_of = ctx.channel_of
    pos = np.asarray([d.position for d in ctx.plan.dwells], dtype=float)
    loaded = t > 0
    center = np.average(pos, axis=0, weights=t) if t.sum() > 0 else pos.mean(axis=0)
    vv = float(ctx.grid.voxel_volume_cm3)
    totals = totals_of(guard_of(session, t, with_institution=False))
    out = {"organs": [], "targets": [], "points": [], "channels": []}

    def where(points: np.ndarray) -> dict:
        c = points.mean(axis=0)
        d = np.linalg.norm(pos - c, axis=1)
        j = int(np.argmin(np.where(loaded, d, np.inf))) if loaded.any() else int(np.argmin(d))
        return {"from_source_center": _direction(c - center),
                "nearest_loaded_dwell": {"channel": int(channel_of[j]), "distance_mm": round(float(d[j]), 1),
                                         "time_s": round(float(t[j]), 1)}}

    seen = set()
    for c in cfg.constraints:
        name = c.structure
        row = totals.get(c.key)
        if row is None or (name, c.type) in seen:
            continue
        K = None if c.metric == "point_Gy" else ctx.kernels.get(name)
        if K is not None and K.shape[1]:
            d = K.T @ t
            if c.type == "oar" and c.metric == "D2cm3_Gy":
                k = min(len(d), max(1, int(np.ceil(2.0 / vv))))
                idx = np.argpartition(-d, k - 1)[:k]
                item = {"structure": name, "region": "가장 선량이 높은 2 cm³"}
            elif c.type == "target" and c.metric == "D90_Gy":
                k = max(1, int(round(0.10 * len(d))))
                idx = np.argpartition(d, k - 1)[:k]
                item = {"structure": name, "region": "선량이 가장 낮은 10 % (D90을 정하는 부분)"}
            else:
                continue
            seen.add((name, c.type))
            ch, dw = _contributors(K[:, idx], t, channel_of, top)
            item.update({"total_eqd2": row["total"], "aim": row["aim"], "limit": row["limit"],
                         "status": row["status"], "dose_this_fraction_gy": row["this_fraction_gy"],
                         **where(ctx.grid.points_at(ctx.voxel_index[name][idx])),
                         "channel_share": ch[:top], "top_dwells": dw})
            out["organs" if c.type == "oar" else "targets"].append(item)
        elif c.metric == "point_Gy" and name in fr._points:
            Kp = fr._points[name]
            if name != "PointA":                       # for OAR reference points, the highest point
                Kp = Kp[:, [int(np.argmax(Kp.T @ t))]]
            ch, dw = _contributors(Kp, t, channel_of, top)
            out["points"].append({"point": name, "total_eqd2": row["total"], "aim": row["aim"],
                                  "limit": row["limit"], "status": row["status"],
                                  "channel_share": ch[:top], "top_dwells": dw})

    total_t = float(t.sum()) or 1.0
    for chn in np.unique(channel_of):
        sel = channel_of == chn
        out["channels"].append({"channel": int(chn), "n_positions": int(sel.sum()),
                                "time_s": round(float(t[sel].sum()), 1),
                                "share_pct": round(100.0 * float(t[sel].sum()) / total_t, 1)})
    return out


def tradeoff(session, t) -> dict:
    """How much each metric follows when the target D90 is raised by uniform scaling. Exact, because dose is linear in dwell time."""
    t = np.asarray(t, dtype=float)
    base = totals_of(guard_of(session, t, with_institution=False))
    key = "HR_CTV.D90_Gy"
    if key not in base:
        return {"error": "HR_CTV D90이 평가되지 않았습니다"}

    def at(scale: float) -> dict:
        return totals_of(guard_of(session, t * scale, with_institution=False))

    up = at(1.02)
    step = up[key]["total"] - base[key]["total"]
    per_gy = {} if step <= 0 else {
        k: round((up[k]["total"] - v["total"]) / step, 2) for k, v in base.items() if k != key}

    def scale_for(target_total: float) -> float | None:
        lo, hi = 0.3, 3.0
        if at(lo)[key]["total"] > target_total or at(hi)[key]["total"] < target_total:
            return None
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if at(mid)[key]["total"] < target_total:
                lo = mid
            else:
                hi = mid
        return hi

    scenarios = []
    row = base[key]
    for tag, goal in (("limit", row["limit"]), ("aim", row["aim"])):
        if goal is None:
            continue
        s = scale_for(float(goal))
        if s is None:
            continue
        tot = at(s)
        broken = [f"{v['label']} {v['total']:.1f} (limit {v['limit']:g})" for k, v in tot.items()
                  if v["status"] == REJECT and k != key]
        scenarios.append({"name": f"dwell time 전체를 {s:.3f}배로 해 D90을 {tag} {goal:g} Gy에 맞추면",
                          "scale": round(s, 3), "limits_broken": broken,
                          "totals": {v["label"]: v["total"] for v in tot.values()}})
    return {"d90_total_now": row["total"], "per_1gy_d90": per_gy, "uniform_scaling": scenarios}


def protocol_guidance(cfg, topic: str = "all") -> str:
    """Planning principles of the EMBRACE II protocol (section 10.6) and the priorities used in this study."""
    p = cfg.raw.get("protocol") or {}
    v = p.get("vaginal_dose_control") or {}
    rows = []
    for c in cfg.constraints:
        op = ">" if c.kind == "min" else "<"
        rows.append(f"  {c.label()}: aim {op}{c.aim:g}" + (f"~{c.aim_upper:g}" if c.aim_upper else "")
                    + (f", limit {op}{c.limit:g}" if c.limit is not None else ", limit 없음")
                    + (f"  ({c.note})" if c.note else ""))
    parts = {
        "priorities": "## 우선순위 (위에서부터 먼저 푼다)\n" + "\n".join(
            f"  {k}. {name}" for k, name in LEVEL_NAME.items()) +
            "\n  위 단계의 항목이 미충족이면 아래 단계를 얻으려고 그것을 양보하지 않는다.\n"
            "  limit끼리 동시에 만족할 수 없으면 무엇을 포기할지 정하지 말고 reasoning에 충돌을 적는다.",
        "constraints": "## 총 EQD2 제약 (Table 10.1, 표적 α/β 10, 장기 α/β 3)\n" + "\n".join(rows),
        "target": "## 표적\n"
                  "  CTV-HR D90은 90~95 Gy가 목표다. 95 Gy를 넘겨 더 올리지 않는다.\n"
                  "  표적이 매우 작을 때 선량을 과하게 줄이지 않도록 Point A 65 Gy가 안전 기준이다.\n"
                  f"  CTV-HR 위쪽 약 {p.get('cranial_margin_above_ctv_hr_mm', 10):g} mm는 불확실성 여유다. "
                  "장기 목표가 충족되면 그쪽 선량을 모양에 맞추려고 일부러 줄이지 않는다.",
        "vaginal": "## 질 선량 낮추기 (10.6.5)\n"
                   f"  ICRU recto-vaginal point {v.get('rv_point_eqd2_max_gy', 65):g} Gy 미만이 1순위다.\n"
                   f"  질 쪽 선원(ovoid/ring)의 TRAK 비율: 목표 {100 * v.get('vaginal_trak_ratio_aim', 0.3):.0f} % 이하, "
                   f"상한 {100 * v.get('vaginal_trak_ratio_max', 0.4):.0f} %.\n"
                   "  표적 선량을 유지하면서 질 쪽 선원 비중을 줄이고 tandem·needle 쪽을 늘린다. "
                   "이 시스템에서는 Rectum·RV 쪽 가중치를 올리면 최적화기가 그쪽에 가까운 dwell 시간을 줄인다.",
        "sigmoid_bowel": "## Sigmoid·Bowel\n"
                         "  이 두 제약은 장이 움직이지 않아 같은 부위가 반복 조사될 때만 유효하다.\n"
                         "  이 두 구조물 때문에 표적 limit을 포기하지 않는다. 충돌하면 reasoning에 적는다.",
    }
    topic = (topic or "all").strip().lower()
    if topic in parts:
        return parts[topic]
    return "\n\n".join(parts.values())


# ---------------------------------------------------------------------------
# Rendering as text (the format given to the model)
# ---------------------------------------------------------------------------
def _dwell_text(d: dict) -> str:
    return f"채널 {d['channel']}의 {d['position_in_channel']}/{d['n_positions']}번째 ({d['time_s']:g} s, {d['share_pct']:g} %)"


def key_points_text(kp: dict) -> str:
    lines = []
    for title, rows in (("장기 — 가장 선량이 높은 2 cm³", kp["organs"]),
                        ("표적 — 선량이 가장 낮은 10 %", kp["targets"])):
        if rows:
            lines.append(f"[{title}]")
        for r in rows:
            n = r["nearest_loaded_dwell"]
            lines.append(
                f"  {r['structure']} (예측 총 EQD2 {r['total_eqd2']:.1f} Gy, {r['status']}): "
                f"선원 중심에서 {r['from_source_center']}. 가장 가까운 dwell은 채널 {n['channel']} "
                f"({n['distance_mm']:g} mm, {n['time_s']:g} s). 채널별 기여 "
                + ", ".join(f"채널 {c['channel']} {c['share_pct']:g} %" for c in r["channel_share"])
                + ". 기여가 큰 dwell: " + "; ".join(_dwell_text(d) for d in r["top_dwells"]))
    if kp["points"]:
        lines.append("[기준점]")
    for r in kp["points"]:
        lines.append(f"  {r['point']} (예측 총 EQD2 {r['total_eqd2']:.1f} Gy, {r['status']}): 채널별 기여 "
                     + ", ".join(f"채널 {c['channel']} {c['share_pct']:g} %" for c in r["channel_share"])
                     + ". 기여가 큰 dwell: " + "; ".join(_dwell_text(d) for d in r["top_dwells"]))
    lines.append("[채널별 시간] " + ", ".join(
        f"채널 {c['channel']}: {c['time_s']:g} s ({c['share_pct']:g} %, {c['n_positions']}곳)" for c in kp["channels"]))
    return "\n".join(lines)


def tradeoff_text(tr: dict) -> str:
    if "error" in tr:
        return tr["error"]
    lines = [f"HR_CTV D90 예측 총 EQD2 = {tr['d90_total_now']:.1f} Gy. dwell time 전체를 같은 비율로 늘려 "
             "D90을 1 Gy 올리면 함께 오르는 양 [Gy]:",
             "  " + ", ".join(f"{k.replace('_Gy', '').replace('.', ' ')} +{v:g}" for k, v in tr["per_1gy_d90"].items())]
    for s in tr["uniform_scaling"]:
        lines.append(f"  {s['name']}: " + ("모든 limit 충족" if not s["limits_broken"]
                                           else "limit 위반 — " + "; ".join(s["limits_broken"])))
    lines.append("  균일 배율로 풀리지 않는 부분은 선량 분포의 모양을 바꿔야 한다 (가중치 조정).")
    return "\n".join(lines)


def priority_text(report) -> str:
    rows = priority_order(report)
    if not rows:
        return "미충족 항목 없음 (모든 aim과 limit 충족)."
    lines = [f"  {i}. [{r['level_name']}] {r['label']}: {r['total']:.1f} Gy"
             + (f" (기준 {r['reference']:g}, 차이 {r['gap_gy']:g})" if r["reference"] is not None else "")
             for i, r in enumerate(rows, 1)]
    return "지금 먼저 풀 것부터:\n" + "\n".join(lines)


def _diff_text(before: dict, after: dict, verdict: str) -> str:
    cells = []
    for k, a in after.items():
        b = before.get(k)
        d = "" if b is None else f" ({a['total'] - b['total']:+.1f})"
        mark = {REJECT: " limit위반", WARN: " aim미충족", OK: ""}.get(a["status"], "")
        cells.append(f"{a['label']} {a['total']:.1f}{d}{mark}")
    return f"판정 {verdict} | " + ", ".join(cells)


# ---------------------------------------------------------------------------
# Toolbox attached to a live plan (for the agent loop)
# ---------------------------------------------------------------------------
class PlanToolbox:
    """Tools the model calls inside the agent loop. They look at the current plan and the optimization problem."""

    def __init__(self, session, problem, goals, normalizer=None, target_names=("GTV", "HR_CTV", "IR_CTV")):
        self.session, self.problem, self.goals = session, problem, goals
        self.normalizer = normalizer
        self.target_names = target_names
        self.structures = [o.name for o in problem.objectives]
        self.max_change_factor = 0.0          # limit on the change size while the required goals are met (set by the loop)
        self.max_adjustments = 0
        self.log: list[dict] = []             # record of the tools the model called (for the UI and audit)
        self._cache: dict = {}

    # -- State -----------------------------------------------------------------
    def current_t(self) -> np.ndarray:
        fr = self.session.fraction
        return fr.last_t if fr.last_t is not None else fr.initial_t

    def _solve(self, params: dict) -> tuple[np.ndarray, list[str]]:
        """Temporarily change the weights, optimize, then restore. Goes through the same safeguards as at confirmation."""
        saved = copy.deepcopy(self.problem.get_weights())
        notes = enforce_no_target_dose_max(params, self.target_names)
        notes += apply_trust_region(params, saved, self.max_change_factor)
        if self.max_adjustments:
            notes += limit_adjustment_count(params, saved, self.max_adjustments)
        try:
            self.problem.set_weights(params)
            t = optimize_dwell_times(self.problem).t
            if self.normalizer is not None:
                t = np.asarray(self.normalizer(t), dtype=float)
        finally:
            self.problem.load_weights(saved)
        return t, notes

    # -- Tools -----------------------------------------------------------------
    def plan_key_points(self) -> str:
        kp = key_points(self.session, self.current_t())
        text = key_points_text(kp)
        free = [p["point"] for p in kp["points"] if p["point"] not in self.structures]
        if free:
            text += ("\n(" + ", ".join(free) + "에는 가중치가 없다. 가까운 장기의 가중치와 표적 선량으로만 움직인다 — "
                     "RV_point는 Rectum, PointA는 HR_CTV)")
        return text

    def tradeoff(self) -> str:
        text = tradeoff_text(tradeoff(self.session, self.current_t()))
        # Tell the model which knob actually moves the target dose (D90 follows dose_min)
        cur = (self.problem.get_weights()["structures"].get("HR_CTV") or {}).get("dose_min")
        lim = next((g.limit for g in self.goals if g.structure == "HR_CTV" and g.metric == "D90_Gy"
                    and g.kind == "min" and g.hard), None)
        aim = next((g.limit for g in self.goals if g.structure == "HR_CTV" and g.metric == "D90_Gy"
                    and g.kind == "min" and not g.hard), None)
        if cur is not None and lim is not None:
            text += (f"\n  표적 선량을 낮추거나 올리려면 HR_CTV.dose_min을 움직인다 (이번 fraction 물리선량 Gy). "
                     f"지금 {cur:.2f}, D90 limit에 해당하는 값 {lim:.2f}"
                     + (f", aim에 해당하는 값 {aim:.2f}" if aim is not None else "") + ". "
                     "장기 limit을 풀 수 없으면 D90을 aim에서 limit 쪽으로 낮추는 것이 프로토콜상 허용된다 "
                     "(limit 아래로는 안 된다).")
        return text

    def priorities(self) -> str:
        return priority_text(guard_of(self.session, self.current_t()))

    def protocol_guidance(self, topic: str = "all") -> str:
        return protocol_guidance(self.session.cfg, topic)

    def weight_sensitivity(self) -> str:
        """Result of moving the weights one at a time. Compared against values re-optimized at the current weights."""
        key = json.dumps(self.problem.get_weights(), sort_keys=True, default=str) + f"|{self.max_change_factor}"
        if key in self._cache:
            return self._cache[key]
        factor = self.max_change_factor if self.max_change_factor > 0 else 4.0
        t0, _ = self._solve({})
        before = totals_of(guard_of(self.session, t0))
        cur = self.problem.get_weights()["structures"]
        lines = [f"각 가중치를 하나만 {factor:g}배로 했을 때의 예측 총 EQD2 [Gy] (괄호는 현재 대비 변화):"]
        for name in self.structures:
            field = "weight_under" if name in self.target_names else "weight_over"
            if cur[name].get("dose_max" if field == "weight_over" else "dose_min") is None:
                continue                      # for items with no upper / lower bound, moving the weight has no effect
            w = float(cur[name].get(field) or 0.0)
            new = w * factor if w > 0 else 1.0
            try:
                t, _ = self._solve({"structures": {name: {field: new}}})
            except (KeyError, ValueError):
                continue
            rep = guard_of(self.session, t)
            lines.append(f"  {name}.{field} {w:g} -> {new:g}: " + _diff_text(before, totals_of(rep), rep.verdict))
        self._cache = {key: "\n".join(lines)}
        return self._cache[key]

    def try_adjustment(self, adjustments: list | None = None, lam_smooth: float | None = None) -> str:
        """Run an adjustment in advance without committing it. Takes adjustments in the same format as the final answer."""
        raw = {"adjustments": adjustments or []}
        if lam_smooth is not None:
            raw["lam_smooth"] = lam_smooth
        params, notes = sanitize(raw, self.structures)
        if not params:
            return "유효한 조정이 없습니다: " + ("; ".join(notes) or "adjustments가 비어 있음")
        t_now, _ = self._solve({})
        before = totals_of(guard_of(self.session, t_now))
        try:
            t, more = self._solve(params)
        except (KeyError, ValueError) as e:
            return f"적용할 수 없는 조정입니다: {e}"
        rep = guard_of(self.session, t)
        text = "이 조정으로 다시 최적화하면: " + _diff_text(before, totals_of(rep), rep.verdict)
        if rep.reasons:
            text += "\n거절 사유: " + "; ".join(rep.reasons)
        if notes + more:
            text += "\n안전장치가 바꾼 것: " + "; ".join(notes + more)
        text += "\n" + priority_text(rep)
        return text

    # -- Tool list announced to the model (OpenAI function-calling format) -------------------------
    def specs(self) -> list[dict]:
        adj = {"type": "array", "maxItems": 8, "items": {
            "type": "object",
            "properties": {"structure": {"type": "string", "enum": self.structures},
                           "field": {"type": "string",
                                     "enum": ["weight_under", "weight_over", "dose_min", "dose_max"]},
                           "value": {"type": "number"}},
            "required": ["structure", "field", "value"]}}

        def fn(name, desc, props=None, required=()):
            return {"type": "function", "function": {
                "name": name, "description": desc,
                "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}}
        return [
            fn("try_adjustment",
               "조정안을 확정하기 전에 미리 최적화해 가드 결과(예측 총 EQD2, 판정)를 본다. 상태는 바뀌지 않는다. "
               "최종 답을 내기 전에 후보를 확인할 때 쓴다.",
               {"adjustments": adj, "lam_smooth": {"type": "number"}}, ["adjustments"]),
            fn("plan_key_points",
               "현재 계획의 중요 지점: 장기별 고선량 2 cm³와 표적 저선량부의 위치, 그 선량을 만드는 채널과 dwell."),
            fn("weight_sensitivity", "가중치를 하나씩 움직였을 때 각 지표가 어떻게 바뀌는지 표로 본다."),
            fn("tradeoff", "표적 D90을 균일 배율로 올릴 때 각 장기 선량이 얼마나 따라 오르는지 본다."),
            fn("protocol_guidance", "EMBRACE II 프로토콜의 계획 원칙과 우선순위.",
               {"topic": {"type": "string",
                          "enum": ["all", "priorities", "constraints", "target", "vaginal", "sigmoid_bowel"]}}),
        ]

    def call(self, name: str, args: dict | str | None) -> str:
        """Run one tool. Never raises on any input; answers in text."""
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                return f"인자를 JSON으로 읽을 수 없습니다: {args[:120]}"
        args = args if isinstance(args, dict) else {}
        table = {"try_adjustment": self.try_adjustment, "plan_key_points": self.plan_key_points,
                 "weight_sensitivity": self.weight_sensitivity, "tradeoff": self.tradeoff,
                 "protocol_guidance": self.protocol_guidance}
        if name not in table:
            result = f"없는 도구입니다: {name}. 쓸 수 있는 도구: {', '.join(table)}"
        else:
            try:
                result = table[name](**args)
            except TypeError as e:
                result = f"인자가 맞지 않습니다: {e}"
            except Exception as e:                       # keep a tool error from stopping the planning process
                result = f"도구 실행 오류: {type(e).__name__}: {e}"
        self.log.append({"tool": name, "arguments": args, "result": result})
        return result

    def digest(self) -> str:
        """Lookup results injected into every call up front — the model sees the key points even without calling a tool."""
        return ("## 도구가 미리 조회한 결과 (결정론적 계산)\n"
                "### 우선순위\n" + self.priorities() +
                "\n\n### 중요 지점 — 어디가 왜 높은가 / 낮은가\n" + self.plan_key_points() +
                "\n\n### 표적과 장기의 맞교환\n" + self.tradeoff() +
                "\n\n### 가중치 민감도\n" + self.weight_sensitivity())
