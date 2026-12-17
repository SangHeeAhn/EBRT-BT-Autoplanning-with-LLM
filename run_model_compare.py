#!/usr/bin/env python3
"""LLM model comparison — adjust the same cases with 2 or more models and see which produces the better plan.

    python run_model_compare.py --list                                  # show the models loaded in LM Studio
    python run_model_compare.py --models qwen/qwen3.8-27b medgemma-2-26b-a4b-it
    python run_model_compare.py --models A B C --cases data/SYN001 --arm text --repeat 3

If --cases is omitted, the last fraction of every case under data/ is used.
Results are saved to output/model_compare/ and can also be viewed under "Model comparison" in the web UI.
Models are called only through the local LM Studio (localhost). Patient data never leaves the machine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[], help="비교할 모델 id (2개 이상)")
    ap.add_argument("--list", action="store_true", help="서버에 올라온 모델만 보여 주고 끝낸다")
    ap.add_argument("--cases", nargs="*", default=None, help="케이스 폴더들 (기본: data/ 전체)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--arm", default="vlm", choices=["vlm", "text", "both"], help="both: 영상 있는 방식과 없는 방식을 모두 돌린다")
    ap.add_argument("--pick", nargs="*", type=int, default=None, help="케이스 번호만 골라 돌린다 (예: --pick 2 3 4)")
    ap.add_argument("--vary", action="store_true",
                    help="반복 3회째부터 temperature 0.5와 다른 seed를 쓴다 (1·2회째는 설정값 그대로: 재현성 확인)")
    ap.add_argument("--repeat", type=int, default=1, help="모델마다 반복 횟수 (우연을 줄이려면 3 이상)")
    ap.add_argument("--no-think", action="store_true", help="사고(reasoning) 모드 끄기를 요청한다 (모델·서버가 무시할 수 있다)")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--tools", action="store_true",
                    help="계획 조회 도구(MCP 형태)를 켠다: 중요 지점·민감도를 미리 조회해 주고 모델이 도구를 부를 수 있다")
    ap.add_argument("--point-objectives", nargs="*", default=None, metavar="POINT",
                    help="최적화 목표에 넣을 OAR 기준점 (예: RV_point). 규칙 기반을 포함한 모든 방식에 적용된다")
    ap.add_argument("--tool-rounds", type=int, default=None, help="호출 한 번에 허용하는 도구 왕복 수 (기본 2)")
    ap.add_argument("--load-context", nargs="*", default=[], metavar="MODEL=N",
                    help="이 모델은 호출 전에 컨텍스트 길이 N으로 직접 올린다 (기본 설정으로는 로드가 실패하는 큰 모델용).\n"
                         "LM Studio의 lms 명령을 쓴다. 예: --load-context qwen/qwen4-35b-a3b=32768")
    ap.add_argument("--registration", default="rigid", choices=["rigid", "auto", "identity", "none"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--no-baseline", action="store_true", help="규칙 기반 기준선을 돌리지 않는다")
    ap.add_argument("--out", default="output/model_compare")
    a = ap.parse_args()

    from brachyplan.agent.lm_client import LMStudioClient
    from ebrtbt import model_compare as mc
    from ebrtbt.case import find_case, open_session
    from ebrtbt.config import load_config

    load_ctx = dict(x.rsplit("=", 1) for x in a.load_context)

    def preload(model):
        """Load a model that does not load with default settings using the specified context length. If it is already loaded that way, leave it as is."""
        import subprocess
        ps = subprocess.run(["lms", "ps"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        if any(model in ln and f" {load_ctx[model]} " in ln for ln in ps.splitlines()):
            return
        subprocess.run(["lms", "unload", "--all"], capture_output=True)
        r = subprocess.run(["lms", "load", model, "-y", "--context-length", load_ctx[model]],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(f"[모델 올리기 실패] {model}: {(r.stdout + r.stderr).strip()[-200:]}", flush=True)

    def make_cfg(model=None, rep=0):
        if model in load_ctx:
            preload(model)
        llm = {k: v for k, v in (("base_url", a.base_url), ("model", model)) if v}
        if a.no_think:
            llm["disable_thinking"] = True
        if a.max_tokens:
            llm["max_tokens"] = a.max_tokens
        if a.vary and rep >= 2:
            llm.update(temperature=0.5, seed=rep)
        over = {"llm": llm}
        if a.tools:
            over["agent"] = {"tools": True, **({"tool_rounds": a.tool_rounds} if a.tool_rounds is not None else {})}
        if a.point_objectives:
            over.setdefault("agent", {})["point_objectives"] = list(a.point_objectives)
        return load_config(a.config, over)

    cfg = make_cfg()
    available = [m for m in LMStudioClient(base_url=cfg.get("llm", "base_url"), timeout_s=5.0).list_models()
                 if "embed" not in m.lower()]
    if a.list or len(a.models) < 2:
        print("LM Studio에 올라온 모델:")
        for m in available:
            print("  " + m)
        if not a.list:
            print("\n--models 로 2개 이상 지정하십시오.")
        return 0 if a.list else 2
    missing = [m for m in a.models if m not in available]
    if missing:
        print(f"서버에 없는 모델: {missing}\n올라온 모델: {available}")
        return 2

    folders = [Path(c) for c in a.cases] if a.cases else sorted(p for p in (ROOT / a.data).iterdir() if p.is_dir())
    sessions, numbers, k = [], [], 0
    for d in folders:
        try:
            lay = find_case(d)
        except FileNotFoundError:
            continue
        if not lay.fractions:
            continue
        k += 1
        if a.pick and k not in a.pick:
            continue
        numbers.append(k)
        print(f"[준비] 케이스 {k}: fx{max(lay.fractions)}", flush=True)
        sessions.append(open_session(d, cfg, max(lay.fractions), registration=a.registration,
                                     work_dir=Path("output") / lay.name, log=lambda *x, **k: None))
    if not sessions:
        print("케이스가 없습니다.")
        return 1

    import json
    part = ROOT / a.out / "partial.json"
    part.parent.mkdir(parents=True, exist_ok=True)
    result = mc.compare(sessions, a.models, make_cfg, repeat=max(1, a.repeat),
                        arms=["vlm", "text"] if a.arm == "both" else [a.arm], case_numbers=numbers,
                        checkpoint=lambda rows: part.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8"),
                        baseline=not a.no_baseline, log=lambda s: print(s, flush=True))
    # Model specs (size, quantization). Used to see differences by model size. It is an LM Studio-only endpoint, so skip if absent.
    try:
        import urllib.request
        base = cfg.get("llm", "base_url").rstrip("/").removesuffix("/v1")
        with urllib.request.urlopen(base + "/api/v0/models", timeout=5) as resp:
            info = {m["id"]: {k: m.get(k) for k in ("type", "publisher", "arch", "quantization", "max_context_length")}
                    for m in json.loads(resp.read().decode("utf-8")).get("data", [])}
        result["model_info"] = {m: info[m] for m in a.models if m in info}
    except Exception:
        pass
    result["agent_settings"] = {k: make_cfg().get("agent", k) for k in ("tools", "tool_rounds", "point_objectives", "max_iter", "max_guard_retries")}
    result["llm_settings"] = {k: make_cfg().get("llm", k) for k in ("max_tokens", "temperature", "seed", "timeout_s", "use_schema", "disable_thinking")}
    result["llm_settings"].update(vary=a.vary, load_context=load_ctx, pick=a.pick)
    path = mc.save(result, ROOT / a.out)
    print("\n" + mc.format_table(result))
    print(f"\n저장: {path}")
    print(f"코드 버전: {result['code']['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
