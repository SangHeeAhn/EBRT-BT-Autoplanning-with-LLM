"""남은 선량 여유 -> 이번 fraction의 물리선량 목표.

누적 EQD2 제약에서 EBRT 항과 완료한 BT fraction을 빼고, 남은 여유를 남은 횟수로
균등 분할했을 때의 fraction당 물리선량을 구한다. 이 값이 기존 볼록 최적화기의
목표(Goal)가 된다. 비선형 EQD2 공간에서 직접 최적화하지 않으므로 최적화기는
그대로 볼록이고 전역 최적이 보장된다.

    aim   -> soft goal        limit -> hard goal (필수)

brachyplan.agent.embrace2.goals_from_embrace2 의 일반화다 (그쪽은 EBRT 45 Gy/25 fx
균일, 완료 fraction 없음만 다룬다).
"""

from __future__ import annotations

from brachyplan.agent.evaluator import Goal

from .accumulate import delivered_term, ebrt_term
from .config import Config
from .course import Course
from .eqd2 import physical_per_fraction

DVH_METRICS = ("D90_Gy", "D98_Gy", "D2cm3_Gy")
WEIGHTS = {"HR_CTV.D90_Gy": 3.0}


def fraction_goals(
    cfg: Config,
    course: Course,
    basis: str | None = None,
    available_structures: set[str] | None = None,
) -> tuple[list[Goal], list[dict]]:
    """이번 fraction의 목표 목록과 계산 근거 표를 돌려준다."""
    basis = basis or cfg.get("ebrt", "basis", "prescription")
    margin = float(cfg.get("agent", "limit_margin_gy", 0.0) or 0.0)
    goals: list[Goal] = []
    rows: list[dict] = []

    # agent.point_objectives에 적은 OAR 기준점(예: RV_point)은 최적화 목표에 넣는다. 기본은 비어 있다.
    # 호출부가 available_structures에 그 이름을 넣어 줄 때만 들어간다 (계획에 그 점이 있을 때).
    points = set(cfg.get("agent", "point_objectives", None) or [])
    for c in cfg.constraints:
        if c.metric not in DVH_METRICS and not (
                c.metric == "point_Gy" and c.kind == "max" and c.structure in points
                and available_structures is not None and c.structure in available_structures):
            continue                      # 그 밖의 point 지표는 최적화 목표로 쓰지 않는다 (가드에서만 검사)
        if available_structures is not None and c.structure not in available_structures:
            continue
        e, used = ebrt_term(c, course, basis)
        done, assumed = delivered_term(c, course, fallback_physical=0.0)
        # 지표가 없는 완료 fraction은 남은 횟수에 더해 같은 선량을 받았다고 본다
        # (가드가 '이번 값으로 대신'하는 것과 같은 가정).
        n = course.n_remaining + len(assumed)
        weight = WEIGHTS.get(c.key, 1.0 if c.type == "target" else 1.5)
        row = {"structure": c.structure, "metric": c.metric, "kind": c.kind,
               "ebrt_eqd2": round(e, 2), "ebrt_basis": used,
               "delivered_eqd2": round(done, 2), "n_fractions_left": n}

        for tag, total, hard in (("aim", c.aim, False), ("limit", c.limit, True)):
            if total is None:
                continue
            if hard:                       # limit은 안쪽으로 margin만큼 당긴다
                total = total + margin if c.kind == "min" else total - margin
            remaining = total - e - done
            d = float(physical_per_fraction(remaining, n, c.alpha_beta))
            row[f"{tag}_remaining_eqd2"] = round(remaining, 2)
            row[f"{tag}_per_fraction_gy"] = round(d, 3)
            if remaining <= 0 and c.kind == "min":
                row[f"{tag}_note"] = "이미 달성"
                continue
            if remaining <= 0:
                row[f"{tag}_note"] = "여유 소진"
            goals.append(Goal(structure=c.structure, metric=c.metric, kind=c.kind,
                              limit=round(d, 4), weight=weight, hard=hard,
                              label=f"총 EQD2 {'>' if c.kind == 'min' else '<'}{total:g} Gy [{tag}]"))
        rows.append(row)
    return goals, rows


def budget_table(rows: list[dict]) -> str:
    lines = [f"{'지표':<18}{'EBRT':>7}{'완료BT':>8}{'남은fx':>7}{'aim/fx':>9}{'limit/fx':>10}",
             "-" * 62]
    for r in rows:
        a = r.get("aim_per_fraction_gy")
        b = r.get("limit_per_fraction_gy")
        op = ">" if r["kind"] == "min" else "<"
        lines.append(
            f"{r['structure'] + ' ' + r['metric'].replace('_Gy', ''):<18}"
            f"{r['ebrt_eqd2']:7.1f}{r['delivered_eqd2']:8.1f}{r['n_fractions_left']:7d}"
            f"{(op + format(a, '.2f')) if a is not None else '-':>9}"
            f"{(op + format(b, '.2f')) if b is not None else '-':>10}"
            + "".join(f"  [{r[k]}]" for k in ("aim_note", "limit_note") if k in r))
    lines.append("단위: EBRT·완료BT는 EQD2 Gy, aim/fx·limit/fx는 이번 fraction 물리선량 Gy")
    return "\n".join(lines)
