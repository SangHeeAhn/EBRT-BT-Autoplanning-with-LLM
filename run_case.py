#!/usr/bin/env python3
"""한 번에 실행 — DICOM 분류 -> 정합 -> 누적 EQD2 -> dwell time 조정.

    python run_case.py --source incoming/환자폴더          # 뒤섞인 DICOM 폴더에서 시작
    python run_case.py --case data/<케이스>                # 이미 정리된 케이스
    python run_case.py --source ... --arm vlm --model medgemma-2-26b-a4b-it

--source를 주면 DICOM 태그로 EBRT / BT fraction을 분류해 data/<케이스>/ 로 복사한 뒤
가장 마지막 BT fraction을 계산한다. 결과는 output/<케이스>/ 에 저장된다.
웹 화면(app_server.py)에서 같은 케이스를 열면 저장된 정합 결과를 그대로 쓴다.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", help="뒤섞인 DICOM이 든 폴더 (하위 폴더 포함)")
    ap.add_argument("--case", help="정리된 케이스 폴더 (data/<케이스>)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--fraction", type=int, default=None, help="기본: 마지막 fraction")
    ap.add_argument("--arm", default="vlm", choices=["rule", "text", "vlm", "all"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--registration", default="auto")
    ap.add_argument("--skip-plan", action="store_true", help="EQD2 분석까지만")
    ap.add_argument("--one-patient", action="store_true",
                    help="EBRT와 BT의 PatientID가 달라도 한 환자로 묶는다")
    a = ap.parse_args()

    from ebrtbt.case import find_case
    cases: list[Path] = []
    if a.source:
        from ebrtbt.ingest import ingest
        reports = ingest(a.source, ROOT / a.data, merge_patients=a.one_patient)
        if not reports:
            print(f"[분류] {a.source} 에서 CT/MR/RTSTRUCT/RTPLAN/RTDOSE를 찾지 못했습니다.")
            return 1
        if len(reports) > 1:
            print(f"[주의] PatientID가 {len(reports)}가지입니다. EBRT와 BT가 다른 ID로 내보내진 "
                  f"한 환자라면 --one-patient 를 붙여 다시 실행하십시오.")
        for r in reports:
            print(f"[분류] {r.case_id}: 파일 {r.added}개 추가 (중복 {r.skipped}), EBRT {r.ebrt_files}개, "
                  f"BT fraction {sorted(r.fractions)}")
            for w in r.warnings:
                print(f"  [주의] {w}")
            cases.append(ROOT / a.data / r.case_id)
    elif a.case:
        cases.append(Path(a.case))
    else:
        ap.error("--source 또는 --case 중 하나가 필요합니다")

    rc = 0
    for case in cases:
        try:
            lay = find_case(case)
        except FileNotFoundError as e:
            print(f"[건너뜀] {case.name}: {e}")
            rc = 1
            continue
        fx = a.fraction or max(lay.fractions)
        common = ["--case", str(case), "--fraction", str(fx)]
        steps = [[sys.executable, str(ROOT / "run_accumulate.py"), *common,
                  "--registration", a.registration, "--figures"]]
        if not a.skip_plan:
            cmd = [sys.executable, str(ROOT / "run_plan.py"), *common, "--arm", a.arm, "--export"]
            if a.model:
                cmd += ["--model", a.model]
            steps.append(cmd)
        for cmd in steps:
            print("\n" + "=" * 78 + f"\n$ {Path(cmd[1]).name} {' '.join(cmd[2:])}\n" + "=" * 78, flush=True)
            r = subprocess.run(cmd, cwd=str(ROOT))
            if r.returncode:
                rc = r.returncode
                break
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
