#!/usr/bin/env python3
"""Mock LM Studio server for testing.

Verifies the whole HTTP path (request format, structured output, response parsing,
error handling) **without a real LM Studio**. Model inference quality is not verified.

Modes
  good        : reads the prompt and returns a plausible adjustment (verifies loop convergence)
  sloppy      : ```json fence + junk text before/after + out-of-range values (verifies defensive code)
  broken      : wrong structure names/fields/NaN (verifies safety mechanisms)

  --- reproduces reasoning-model failure modes (problems actually encountered) ---
  think_tags  : mixes <think>...</think> into content
  reasoning   : content is empty and the JSON is only in reasoning_content  (LM Studio issue #1602)
  schema_dead : empty response when json_schema is given, normal without it (LM Studio issue #1773)
  length      : the reasoning uses up all tokens -> empty response + finish=length (issue #1990)

  --- reproduces LLM judgement failure modes ---
  overshoot   : once every goal is met, lowers all OAR weights 10x and wrecks the plan
                (what the real qwen3.6-35b did, collapsing from 99.0 at #4 to 69.4 at #5)

Usage:
    python tools/mock_lmstudio.py --port 1234 --mode good
    python tools/mock_lmstudio.py --self-test        # only checks response generation, without a server
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL_ID = "mock-qwen2.5-7b-instruct"


# ---------------------------------------------------------------------------
def _parse_findings(prompt: str) -> list[tuple[str, str, float, bool]]:
    """Extract (structure, kind, excess ratio, mandatory flag) from the 'problems' section of the prompt."""
    out = []
    for m in re.finditer(
        r"- (\w+) (\w+) = ([\d.]+) \(기준 ([\d.]+), ([\d.]+)% (미달|초과)\)( \[필수\])?", prompt
    ):
        struct, _metric, _v, _lim, pct, kind, hard = m.groups()
        out.append((struct, "max" if kind == "초과" else "min", float(pct), bool(hard)))
    return out


def _volume_of(prompt: str, struct: str) -> float:
    """Read the structure volumes from the DVH table (to correct for weight dilution)."""
    m = re.search(rf"^{re.escape(struct)}\s+([\d.]+)", prompt, re.M)
    return float(m.group(1)) if m else 0.0


def _current_weight(prompt: str, struct: str, field: str) -> float:
    """Read a value from the 'current optimization parameters' JSON in the prompt."""
    m = re.search(r"## 현재 최적화 파라미터\n(\{.*?\n\})\n", prompt, re.S)
    if not m:
        return 1.0
    try:
        p = json.loads(m.group(1))
        v = (p.get("structures", {}).get(struct) or {}).get(field)
        return float(v) if v is not None else 1.0
    except (json.JSONDecodeError, TypeError, ValueError):
        return 1.0


def make_reply(prompt: str, mode: str) -> str:
    """Build the response string from the prompt."""
    findings = _parse_findings(prompt)

    if mode == "broken":
        return json.dumps({
            "reasoning": "고의로 잘못된 출력 (안전장치 검증용)",
            "adjustments": [
                {"structure": "BLADDER_TYPO", "field": "weight_over", "value": 5},
                {"structure": "Bladder", "field": "learning_rate", "value": 0.1},
                {"structure": "Bladder", "field": "weight_over", "value": 1e12},
                {"structure": "HR_CTV", "field": "dose_max", "value": 7.5},
                {"structure": "Rectum", "field": "weight_over", "value": 4.0},
            ],
            "lam_smooth": -3.0,
        }, ensure_ascii=False)

    adjustments = []
    # mandatory goals first, then by largest excess
    findings.sort(key=lambda f: (not f[3], -f[2]))
    for struct, kind, pct, hard in findings[:4]:
        field = "weight_over" if kind == "max" else "weight_under"
        cur = _current_weight(prompt, struct, field)
        factor = 2.0 if pct < 10 else 4.0
        if hard:
            factor *= 2.0
        if kind == "max":
            # the penalty is averaged over all voxels, so the larger the structure, the more a D2cm3 excess is diluted
            vol = _volume_of(prompt, struct)
            factor *= max(1.0, vol / 2.0 / 15.0)
        adjustments.append({"structure": struct, "field": field,
                            "value": round(max(cur, 1e-3) * factor, 4)})

    if not adjustments:
        # all met — lower the pressure on OARs with large margins to push the target further
        drop = 0.1 if mode == "overshoot" else 0.5   # overshoot: lowered 10x
        n_take = 6 if mode == "overshoot" else 2
        m = re.search(r"여유가 (?:가장 )?큰 OAR[^:]*: (.+)", prompt)
        names = ([t.strip().split()[0] for t in m.group(1).split(",")] if m else [])
        if mode == "overshoot" and not names:
            names = re.findall(r"^(\w+)\s+[\d.]+.*?\n", prompt, re.M)
        for name in names[:n_take]:
            cur = _current_weight(prompt, name, "weight_over")
            adjustments.append({"structure": name, "field": "weight_over",
                                "value": round(max(cur, 1e-3) * drop, 6)})

    body = {
        "reasoning": ("미충족 목표의 가중치를 초과 정도에 비례해 올렸습니다."
                      if findings else
                      "모든 목표를 충족하여 여유 있는 OAR의 압력을 낮춰 봅니다."),
        "adjustments": adjustments,
    }

    if mode == "sloppy":
        # code fence + junk text before/after + out-of-range values
        body["lam_smooth"] = 99.0
        if body["adjustments"]:
            body["adjustments"][0]["value"] = 1e9
        return ("생각해보니 이렇게 조정하는 게 좋겠습니다.\n\n```json\n"
                + json.dumps(body, ensure_ascii=False, indent=1)
                + "\n```\n추가 설명은 생략합니다.")
    return json.dumps(body, ensure_ascii=False)


# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    mode = "good"
    calls: list[dict] = []

    def log_message(self, *a):    # quiet
        pass

    def _send(self, code: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list",
                             "data": [{"id": MODEL_ID, "object": "model"}]})
        else:
            self._send(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": {"message": "invalid json"}})
            return

        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return

        Handler.calls.append(req)

        # mimic the checks LM Studio performs
        if "model" not in req or "messages" not in req:
            self._send(400, {"error": {"message": "model, messages 필수"}})
            return
        rf = req.get("response_format")
        if rf is not None and rf.get("type") != "json_schema":
            self._send(400, {"error": {"message": "unsupported response_format"}})
            return

        prompt = "\n".join(m.get("content", "") for m in req["messages"])
        mode = Handler.mode
        has_schema = rf is not None
        max_tokens = int(req.get("max_tokens", 1200))

        message = {"role": "assistant"}
        finish = "stop"
        comp_tokens = 0

        if mode == "length":
            # the reasoning used up the token limit (issue #1990)
            message["content"] = ""
            message["reasoning_content"] = "생각 중... " * 50
            finish = "length"
            comp_tokens = max_tokens

        elif mode == "reasoning":
            # content is empty and the final JSON is only in reasoning_content (issue #1602)
            message["content"] = ""
            message["reasoning_content"] = make_reply(prompt, "good")
            comp_tokens = 400

        elif mode == "schema_dead":
            # with json_schema the constraint lands on the reasoning stream and content comes back empty (issue #1773)
            if has_schema:
                message["content"] = ""
                message["reasoning_content"] = ""
                finish = "stop"
                comp_tokens = 3
            else:
                message["content"] = make_reply(prompt, "good")
                comp_tokens = 200

        elif mode == "think_tags":
            body = make_reply(prompt, "good")
            message["content"] = ("<think>\n사용자가 무엇을 원하는지 보자. "
                                  "Bladder가 초과했으니 가중치를 올려야겠다.\n</think>\n" + body)
            comp_tokens = 300

        else:
            message["content"] = make_reply(prompt, mode)
            comp_tokens = len(message["content"]) // 4

        self._send(200, {
            "id": "chatcmpl-mock", "object": "chat.completion",
            "model": req["model"],
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": len(prompt) // 4,
                      "completion_tokens": comp_tokens,
                      "total_tokens": len(prompt) // 4 + comp_tokens},
        })


class MockServer:
    """Test server used as a with statement."""

    def __init__(self, mode: str = "good", port: int = 0):
        Handler.mode = mode
        Handler.calls = []
        self.httpd = HTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def requests(self) -> list[dict]:
        return Handler.calls

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--mode", default="good",
                    choices=["good", "sloppy", "broken", "think_tags",
                             "reasoning", "schema_dead", "length", "overshoot"])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        prompt = """## 문제점
미충족 목표 (초과가 큰 순):
  - Bladder D2cm3_Gy = 5.100 (기준 4.330, 17.8% 초과) [필수]
  - HR_CTV D90_Gy = 4.800 (기준 5.000, 4.0% 미달) [필수]

## 현재 최적화 파라미터
{
 "structures": {"Bladder": {"weight_over": 2.0}, "HR_CTV": {"weight_under": 100.0}}
}
"""
        for m in ("good", "sloppy", "broken"):
            print(f"--- {m} ---")
            print(make_reply(prompt, m)[:400])
            print()
        return 0

    Handler.mode = args.mode
    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Mock LM Studio: http://127.0.0.1:{args.port}/v1  (mode={args.mode})")
    print("Ctrl+C 로 종료")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
