#!/usr/bin/env python3
"""Cumulative EQD2 pipeline (research stage 2) — runs without an LLM.

For the initial plan of one BT fraction it computes
  1) the guard verdict with the standard summation (uniform prescription assumption)
  2) the difference from the per-patient EBRT DVH summation
  3) DIR voxel accumulation with the registration uncertainty range, and registration validation metrics
and writes them to the screen and to output/<case>/fx<k>_accumulation.json.

    python run_accumulate.py --case data/SYN001 --fraction 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ebrtbt.agent.orchestrator import check  # noqa: E402
from ebrtbt.case import open_session  # noqa: E402
from ebrtbt.config import load_config  # noqa: E402


def comparison_table(report) -> str:
    """Put the three summation methods side by side (unit: EQD2 Gy)."""
    vox = (report.reference.get("voxel") or {}).get("metrics_eqd2", {})
    lines = [f"{'지표':<18}{'(1)균일':>9}{'(2)환자DVH':>11}{'(3)voxel':>10}{'voxel 범위':>16}{'(3)-(1)':>9}",
             "-" * 78]
    for b in report.reference.get("dvh_bases", []):
        v = vox.get(b["structure"], {})
        m = b["metric"]
        p = b["patient_dvh_total_eqd2"]
        x = v.get(m)
        rng = f"{v[m + '_lo']:.1f}~{v[m + '_hi']:.1f}" if x is not None else "-"
        lines.append(
            f"{b['structure'] + ' ' + m.replace('_Gy', ''):<18}{b['uniform_total_eqd2']:9.1f}"
            f"{p if p is not None else float('nan'):11.1f}"
            f"{x if x is not None else float('nan'):10.1f}{rng:>16}"
            f"{(x - b['uniform_total_eqd2']) if x is not None else float('nan'):9.1f}")
    return "\n".join(lines).replace("nan", "  -")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--case", required=True, help="케이스 폴더 (data/<이름>)")
    ap.add_argument("--fraction", type=int, default=None, help="BT fraction 번호 (기본: 마지막)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--registration", default="auto",
                    choices=["auto", "dir", "rigid", "identity", "none"])
    ap.add_argument("--out", default=None, help="출력 폴더 (기본 output/<case>)")
    ap.add_argument("--figures", action="store_true", help="선량 단면·DVH 그림 저장")
    a = ap.parse_args()

    cfg = load_config(a.config)
    work = Path(a.out) if a.out else Path("output") / Path(a.case).name
    s = open_session(a.case, cfg, a.fraction, registration=a.registration, work_dir=work)
    k = s.fraction.index
    t = s.fraction.initial_t
    metrics, report = check(s, t)

    print(f"\n[경과] {s.course.describe()}")
    print("\n[가드 — 표준 합산(결정 경로)]\n" + report.table())
    print("\n[합산 방식 비교 — 예측 총 EQD2]\n" + comparison_table(report))
    v = report.reference.get("voxel")
    if v:
        print(f"  voxel 방식: {v['mode']}, 정합: {v['mapping']}, "
              f"범위는 정합 오차 ±{v['uncertainty_sigma_mm']:g} mm 가정")
    for n in s.notes:
        print(f"[주의] {n}")

    work.mkdir(parents=True, exist_ok=True)
    from ebrtbt.version import code_version
    out = {"case": s.layout.name, "fraction": k, "code": code_version(), "course": s.course.to_json(),
           "metrics_this_fraction": metrics, "guard": report.to_json(),
           "registration": s.registration, "notes": s.notes,
           "ebrt_phases": s.ebrt_plan.summary() if s.ebrt_plan else []}
    path = work / f"fx{k}_accumulation.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n저장: {path}")
    if a.figures:
        from ebrtbt.budget import fraction_goals
        from ebrtbt.render import SliceRenderer, dvh_png
        goals, _ = fraction_goals(cfg, s.course, s.basis, set(s.fraction.ctx.masks))
        (work / f"fx{k}_initial_slices.png").write_bytes(SliceRenderer(s).png(t, "Initial plan."))
        (work / f"fx{k}_initial_dvh.png").write_bytes(dvh_png(s.fraction, t, goals, "Initial plan."))
        print(f"그림: {work}/fx{k}_initial_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
