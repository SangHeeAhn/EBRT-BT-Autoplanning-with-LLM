#!/usr/bin/env python3
"""BT fraction plan adjustment (research stage 5) — comparison of rule / text LLM / VLM.

    python run_plan.py --case data/SYN001 --fraction 2 --arm rule
    python run_plan.py --case data/SYN001 --fraction 2 --arm vlm --model qwen/qwen3.8-27b
    python run_plan.py --case data/SYN001 --fraction 2 --arm all       # compare the three arms

The three arms share the same goals, optimizer and safeguards; only who sets the optimization conditions differs.
An adjusted plan reaches the 'proposed' state only if it passes the guard. If it does not pass, only the initial plan remains.
Output: output/<case>/fx<k>_<arm>.json, figures, and (with --export) an UNAPPROVED RTPLAN.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ebrtbt.agent import ARMS, plan_fraction  # noqa: E402
from ebrtbt.case import open_session, scan_dicom  # noqa: E402
from ebrtbt.config import load_config  # noqa: E402

KEYS = [("HR_CTV", "D90_Gy"), ("HR_CTV", "D98_Gy"), ("Bladder", "D2cm3_Gy"),
        ("Rectum", "D2cm3_Gy"), ("Sigmoid", "D2cm3_Gy"), ("Bowel", "D2cm3_Gy")]


def totals(guard) -> dict:
    return {r.constraint.key: r.projection.total for r in guard.rows if r.projection is not None}


def summary(outcomes: dict) -> str:
    first = next(iter(outcomes.values()))
    cols = [("초기안", totals(first.initial_guard), first.initial_guard.verdict)]
    for arm, o in outcomes.items():
        if o.proposed_guard is not None:
            cols.append((arm, totals(o.proposed_guard), o.proposed_guard.verdict))
        else:
            cols.append((arm, {}, o.status))
    lines = [f"{'예측 총 EQD2 [Gy]':<20}" + "".join(f"{c[0]:>20}" for c in cols), "-" * (20 + 20 * len(cols))]
    for s, m in KEYS:
        key = f"{s}.{m}"
        if not any(key in c[1] for c in cols):
            continue
        lines.append(f"{s + ' ' + m.replace('_Gy', ''):<20}" + "".join(
            f"{c[1][key]:20.1f}" if key in c[1] else f"{'-':>20}" for c in cols))
    lines.append(f"{'가드 판정':<20}" + "".join(f"{c[2]:>20}" for c in cols))
    lines.append(f"{'소요 시간 [s]':<20}{'':>20}" + "".join(
        f"{o.timing.get('total_s', 0):20.1f}" for o in outcomes.values()))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--fraction", type=int, default=None)
    ap.add_argument("--arm", default="rule", choices=list(ARMS) + ["all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--base-url", default=None, help="LLM endpoint (OpenAI 호환)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-schema", action="store_true", help="structured output 미사용")
    ap.add_argument("--no-think", action="store_true", help="reasoning 모델의 사고 모드 끄기 시도")
    ap.add_argument("--tools", action="store_true", help="계획 조회 도구(MCP 형태)를 켠다 (text·vlm)")
    ap.add_argument("--registration", default="auto",
                    choices=["auto", "dir", "rigid", "identity", "none"])
    ap.add_argument("--voxel-guided", action="store_true",
                    help="OAR 상한을 voxel 누적(DIR)에서 복셀별로 유도 (실험적)")
    ap.add_argument("--context", default=None, help="임상 맥락 텍스트 파일 (없으면 case.json의 clinical_context)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--export", action="store_true", help="조정안을 UNAPPROVED RTPLAN으로 저장")
    a = ap.parse_args()

    over = {"llm": {}}
    if a.base_url:
        over["llm"]["base_url"] = a.base_url
    if a.model:
        over["llm"]["model"] = a.model
    if a.no_schema:
        over["llm"]["use_schema"] = False
    if a.no_think:
        over["llm"]["disable_thinking"] = True
    if a.tools:
        over["agent"] = {"tools": True}
    cfg = load_config(a.config, over)
    work = Path(a.out) if a.out else Path("output") / Path(a.case).name
    work.mkdir(parents=True, exist_ok=True)

    s = open_session(a.case, cfg, a.fraction, registration=a.registration, work_dir=work)
    k = s.fraction.index
    context = (Path(a.context).read_text(encoding="utf-8") if a.context
               else str(s.layout.meta.get("clinical_context", "")))

    outcomes = {}
    for arm in (ARMS if a.arm == "all" else (a.arm,)):
        print("\n" + "=" * 78 + f"\n arm = {arm}\n" + "=" * 78)
        o = plan_fraction(s, arm=arm, clinical_context=context, voxel_guided=a.voxel_guided)
        outcomes[arm] = o
        if o.proposed_guard is not None:
            print("\n[조정안 검증]\n" + o.proposed_guard.table())
        elif o.status == "infeasible":
            print("\n[실현 불가] " + o.feasibility.get("reason", ""))
            for opt in o.feasibility.get("options", []):
                print(f"  선택지 '{opt['name']}': {opt['description']} — "
                      + "; ".join(opt["guard"]["reasons"]))
        else:
            print("\n[결과] 가드를 통과한 조정안이 없어 초기안만 제시합니다.")
        if o.audit:
            print(f"[숫자 대조] 근거 설명의 선량 숫자 {o.audit['n_numbers']}개 중 "
                  f"출처 없는 것 {o.audit['n_unmatched']}개")
        for n in o.notes:
            print(f"[주의] {n}")

        (work / f"fx{k}_{arm}.json").write_text(
            json.dumps(o.to_json(), indent=1, ensure_ascii=False), encoding="utf-8")
        for name, png in o.images.items():
            (work / f"fx{k}_{arm}_{name}.png").write_bytes(png)
        if o.proposed_t is not None:
            np.save(work / f"fx{k}_{arm}_dwell.npy", o.proposed_t)
            if a.export:
                from brachyplan.io.rtplan_writer import write_rtplan
                src = scan_dicom(s.fraction.folder, recursive=False)["RTPLAN"][0]
                dst = work / f"fx{k}_{arm}_RTPLAN_UNAPPROVED.dcm"
                rep = write_rtplan(src, str(dst), o.proposed_t,
                                   description="ebrtbt adjusted (RESEARCH, NOT FOR TREATMENT)")
                print(f"[export] {dst}  ({rep})")
                # Re-read the saved file to check it (same check as confirmation in the web UI). If it does not match, the file is not kept
                from ebrtbt import safety
                res = float(getattr(rep, "time_resolution_s", 0) or 0)      # values are rounded to this unit in the file
                expected = [round(float(v) / res) * res for v in o.proposed_t] if res > 0 else o.proposed_t
                rb = safety.readback(src, str(dst), expected)
                for m in rb["messages"]:
                    print(f"[export 확인] {m}")
                if not rb["ok"]:
                    dst.unlink(missing_ok=True)
                    print("[export 확인] 되읽기 검사에 실패해 파일을 지웠습니다.")
                    return 1

    print("\n" + "=" * 78 + "\n 요약\n" + "=" * 78)
    print(summary(outcomes))
    print(f"\n저장: {work}/fx{k}_<arm>.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
