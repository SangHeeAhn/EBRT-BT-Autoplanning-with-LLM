#!/usr/bin/env python3
"""VLM evaluator experiment (research stage 4) — compare the model's constraint judgments with the guard.

The same plan is queried with three inputs, text / image / both, to obtain the agreement rate and numeric error.
If image mode does not do as well as text mode, one cannot claim that it "reads the picture".

    python run_vlm_eval.py --case data/SYN001 --fraction 2 --model medgemma-2-26b-a4b-it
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

from ebrtbt.agent.planners import make_client  # noqa: E402
from ebrtbt.agent.vlm_eval import MODES, evaluate_plan_with_model  # noqa: E402
from ebrtbt.case import open_session  # noqa: E402
from ebrtbt.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--case", required=True)
    ap.add_argument("--fraction", type=int, default=None)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--plan", default=None, help="평가할 dwell time (.npy). 기본: 초기 계획")
    ap.add_argument("--config", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-schema", action="store_true")
    ap.add_argument("--registration", default="auto",
                    choices=["auto", "dir", "rigid", "identity", "none"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    over = {"llm": {k: v for k, v in (("base_url", a.base_url), ("model", a.model)) if v}}
    cfg = load_config(a.config, over)
    work = Path(a.out) if a.out else Path("output") / Path(a.case).name
    work.mkdir(parents=True, exist_ok=True)
    s = open_session(a.case, cfg, a.fraction, registration=a.registration, work_dir=work)
    client = make_client(cfg)
    if not client.available():
        print(f"LLM 서버에 연결할 수 없습니다: {client.base_url}")
        return 1
    if a.plan:
        import numpy as np
        t = np.load(a.plan)
    else:
        t = s.fraction.initial_t

    results = []
    for mode in a.modes:
        try:
            r = evaluate_plan_with_model(s, t, client, mode=mode, use_schema=not a.no_schema)
        except Exception as e:
            print(f"[{mode}] 실패: {str(e)[:300]}")
            continue
        results.append(r)
        mae = r["value_mae_gy"]
        print(f"[{mode:<5}] 판정 일치 {r['agreement'] * 100:5.1f}%  "
              f"지표값 평균오차 {mae if mae is not None else float('nan'):.2f} Gy  "
              f"limit 위반 탐지 TP/FP/FN = {r['limit_violation']['tp']}/"
              f"{r['limit_violation']['fp']}/{r['limit_violation']['fn']}  "
              f"종합 {r['overall_model']} (정답 {r['overall_truth']})  {r['elapsed_s']}s")
        for it in r["items"]:
            if not it["agree"]:
                print(f"         불일치 {it['constraint']}: 모델 {it['model']} / 정답 {it['truth']}")
    from ebrtbt.version import code_version
    for r in results:
        r["code"] = code_version()
    path = work / f"fx{s.fraction.index}_vlm_eval.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
