"""LM Studio client (OpenAI-compatible endpoint).

Uses only the standard library — so the `openai` package need not be installed on the clinical PC.

LM Studio setup
--------------
1. Launch LM Studio → Developer tab → **Start Server** (default port 1234)
2. Load one model (7B or larger recommended because Structured Output is used.
   LM Studio docs: models below 7B are weak at complex structured output)
3. Check the connection with `python run_phase3.py --check`

See:  https://lmstudio.ai/docs/developer/openai-compat
      https://lmstudio.ai/docs/developer/openai-compat/structured-output
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "http://localhost:1234/v1"

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_OPEN_THINK_RE = re.compile(r"<think>.*\Z", re.S | re.I)


class LMStudioError(RuntimeError):
    pass


class LMStudioTimeout(LMStudioError):
    """Response timeout. Not retried — the server is still generating that request, so a retry
    only queues up behind it (measured: 300 s x 3 retries x 2 modes = 30 min per iteration)."""


class EmptyContentError(LMStudioError):
    """The model returned empty content. A common failure mode of reasoning models."""


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks. An unclosed <think> is cut off too."""
    if not text:
        return ""
    return _OPEN_THINK_RE.sub("", _THINK_RE.sub("", text)).strip()


@dataclass
class ChatResult:
    content: str
    model: str
    raw: dict = field(default_factory=dict, repr=False)
    elapsed_s: float = 0.0
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)
    from_reasoning: bool = False   # whether it was recovered from reasoning_content
    tool_calls: list = field(default_factory=list)   # tool calls requested by the model (OpenAI format)

    def json(self) -> dict:
        """Parse content as JSON. Recovers even with code fences or stray text before/after.

        With structured output enabled, pure JSON usually arrives, but depending on the model and
        quantization a ```json fence or an explanation is sometimes added.
        """
        return parse_json_loose(self.content)


def parse_json_loose(text: str) -> dict:
    """Lenient JSON parsing. Raises LMStudioError on failure."""
    s = (text or "").strip()
    if not s:
        raise LMStudioError("빈 응답")

    # remove the ```json ... ``` fence
    if s.startswith("```"):
        s = s.split("\n", 1)[-1] if "\n" in s else s
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
        s = s.strip()

    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        pass
    else:
        if not isinstance(d, dict):        # arrays, strings, etc.: callers use .get(), so filter them out here
            raise LMStudioError(f"JSON 객체가 아님: {text[:200]!r}")
        return d

    # cut from the first '{' to the balanced '}' (ignoring braces inside strings)
    start = s.find("{")
    if start < 0:
        raise LMStudioError(f"JSON을 찾을 수 없음: {text[:200]!r}")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start:i + 1])
                except json.JSONDecodeError as e:
                    raise LMStudioError(f"JSON 파싱 실패: {e}") from e
    raise LMStudioError(f"JSON 괄호가 닫히지 않음: {text[:200]!r}")


class LMStudioClient:
    """Client for LM Studio's OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str | None = None,
        timeout_s: float = 300.0,
        temperature: float = 0.0,
        # Reasoning models spend a large number of tokens on thinking. If there are too few, content
        # comes back completely empty (LM Studio issue #1990). Set it generously.
        max_tokens: int = 6000,
        api_key: str | None = None,
        retries: int = 2,
        disable_thinking: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.retries = retries
        self.disable_thinking = disable_thinking
        self.n_calls = 0
        self.total_s = 0.0
        self.n_from_reasoning = 0

    # ------------------------------------------------------------------
    def _request(self, path: str, payload: dict | None = None,
                 timeout: float | None = None) -> dict:
        url = f"{self.base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            raise LMStudioError(f"HTTP {e.code} {url}\n{body}") from e
        except urllib.error.URLError as e:
            raise LMStudioError(
                f"LM Studio에 연결할 수 없습니다: {url}\n"
                f"  원인: {e.reason}\n"
                f"  확인: LM Studio > Developer 탭 > Start Server (포트 1234), "
                f"모델이 로드되어 있는지"
            ) from e
        except TimeoutError as e:
            raise LMStudioTimeout(f"응답 시간 초과 ({timeout or self.timeout_s}s): {url}") from e

    # ------------------------------------------------------------------
    def list_models(self) -> list[str]:
        d = self._request("/models", timeout=15.0)
        return [m.get("id", "") for m in d.get("data", [])]

    def available(self) -> bool:
        """True if the server is up and has at least one model. Does not raise."""
        try:
            return len(self.list_models()) > 0
        except LMStudioError:
            return False

    def resolve_model(self) -> str:
        """If model is not specified, use the first loaded model."""
        if self.model:
            self._ensure_loaded(self.model)
            return self.model
        # Embedding models cannot answer chat requests: skip them. Prefer a model that is already loaded.
        models = [m for m in self.list_models() if "embed" not in m.lower()]
        if not models:
            raise LMStudioError("LM Studio에 로드된 모델이 없습니다. 모델을 하나 로드하십시오.")
        loaded = [m for m in self._loaded_models() if m in models]
        self.model = (loaded or models)[0]
        self._ensure_loaded(self.model)
        return self.model

    def _ensure_loaded(self, model: str) -> None:
        """Ask LM Studio to load the model when nothing is in memory (once per client).

        LM Studio answers HTTP 400 "No models loaded" when just-in-time loading is off, so the model is
        loaded here through the native API (POST /api/v1/models/load). Other servers are left alone.
        """
        if getattr(self, "_load_checked", False):
            return
        self._load_checked = True
        root = self.base_url.rstrip("/").rsplit("/v1", 1)[0]
        try:
            with urllib.request.urlopen(root + "/api/v0/models", timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8")).get("data", [])
        except Exception:
            return                                            # not LM Studio (or an old version): nothing to do
        if not any("state" in m for m in data):
            return                                            # no load state reported: not LM Studio
        if any(m.get("id") == model and m.get("state") == "loaded" for m in data):
            return
        print(f"      LM Studio에 모델 로드 요청: {model} (수 분 걸릴 수 있습니다)", flush=True)
        req = urllib.request.Request(root + "/api/v1/models/load", data=json.dumps({"model": model}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=900.0) as resp:
                resp.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            raise LMStudioError(f"LM Studio가 모델 {model}을(를) 로드하지 못했습니다 (HTTP {e.code}). "
                                f"LM Studio에서 모델을 직접 로드하십시오.\n{body}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LMStudioError(f"LM Studio 모델 로드 실패: {model} ({e}). LM Studio에서 모델을 직접 로드하십시오.") from e

    def _loaded_models(self) -> list[str]:
        """Ids of the models LM Studio has in memory (native /api/v0/models). Empty if unknown."""
        try:
            url = self.base_url.rstrip("/").rsplit("/v1", 1)[0] + "/api/v0/models"
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8")).get("data", [])
            return [m.get("id", "") for m in data if m.get("state") == "loaded"]
        except Exception:
            return []

    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        json_schema: dict | None = None,
        schema_name: str = "response",
        temperature: float | None = None,
        seed: int | None = None,
        tools: list | None = None,
        tool_choice: str | None = None,
    ) -> ChatResult:
        """Call chat completion.

        If json_schema is given, LM Studio's structured output (grammar-based sampling) is used.

        Handling reasoning models
        -------------------
        Reasoning models such as the Qwen3 family show the following failure modes in LM Studio.
          * thinking exhausts max_tokens and content is empty (issue #1990)
          * 200 response with only reasoning_content filled and content empty (issue #1602)
          * the json_schema constraint is applied to the reasoning stream and the JSON is generated there (#1773)
        So if content is empty it is recovered from reasoning_content, and <think> blocks are
        removed. If it is still empty, an exception that identifies the cause is raised.
        """
        payload = {
            "model": self.resolve_model(),
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.disable_thinking:
            # May be ignored depending on the server/template (issue #1990). Harmless, so it is sent along.
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
        if tools:
            # [ebrtbt addition] Tool calls. When the model calls a tool, only tool_calls arrive, without content.
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True,
                                "schema": json_schema},
            }

        last: Exception | None = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                d = self._request("/chat/completions", payload)
            except LMStudioTimeout:
                raise                      # timeouts are not retried (see the docstring above)
            except LMStudioError as e:
                last = e
                if attempt < self.retries:
                    time.sleep(1.0 + attempt)
                    continue
                raise
            dt = time.time() - t0
            self.n_calls += 1
            self.total_s += dt

            try:
                choice = d["choices"][0]
                msg = choice["message"]
            except (KeyError, IndexError) as e:
                raise LMStudioError(f"예상과 다른 응답 형식: {str(d)[:300]}") from e

            finish = str(choice.get("finish_reason", ""))
            usage = d.get("usage", {}) or {}
            content = strip_think(msg.get("content") or "")
            from_reasoning = False
            calls = msg.get("tool_calls") or []
            if calls:                      # tool-call response: empty content is normal
                return ChatResult(content=content, model=d.get("model", payload["model"]),
                                  raw=d, elapsed_s=dt, finish_reason=finish, usage=usage,
                                  tool_calls=calls)

            if not content:
                reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "")
                reasoning = strip_think(reasoning) or (reasoning or "").strip()
                # Recover only when JSON is actually present. Passing truncated thinking text
                # through as is turns it into a "no JSON" error, and the real cause
                # information such as finish_reason is lost.
                if "{" in reasoning and "}" in reasoning:
                    content = reasoning
                    from_reasoning = True
                    self.n_from_reasoning += 1

            if not content:
                raise EmptyContentError(
                    self._empty_diagnosis(finish, usage, json_schema)
                )

            return ChatResult(content=content, model=d.get("model", payload["model"]),
                              raw=d, elapsed_s=dt, finish_reason=finish,
                              usage=usage, from_reasoning=from_reasoning)
        raise last if last else LMStudioError("알 수 없는 오류")

    # ------------------------------------------------------------------
    def _empty_diagnosis(self, finish: str, usage: dict, json_schema) -> str:
        comp = usage.get("completion_tokens")
        lines = ["모델이 빈 응답을 반환했습니다.",
                 f"  finish_reason = {finish or '(없음)'}"]
        if comp is not None:
            lines.append(f"  completion_tokens = {comp} / max_tokens = {self.max_tokens}")
        lines.append("")
        if finish == "length" or (comp is not None and comp >= self.max_tokens * 0.95):
            lines += [
                "원인: 사고 과정(reasoning)이 토큰 한도를 다 써서 최종 답이 나오지 못했습니다.",
                "  -> --max-tokens 를 더 올리거나 (예: 12000)",
                "  -> --no-think 로 사고 모드를 끄거나",
                "  -> 비-reasoning 모델(예: qwen2.5-instruct 계열)을 쓰십시오.",
            ]
        elif json_schema is not None:
            lines += [
                "원인 추정: reasoning 모델 + structured output 조합 문제입니다.",
                "  LM Studio에서 json_schema 제약이 reasoning 스트림에 적용되어",
                "  최종 content가 비는 사례가 보고돼 있습니다.",
                "  -> --no-schema 로 스키마 없이(프롬프트로만) 시도하거나",
                "  -> --no-think 로 사고 모드를 끄십시오.",
            ]
        else:
            lines.append("원인 불명. LM Studio 로그를 확인하십시오.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def diagnose(self) -> str:
        """Human-readable summary of the connection status."""
        lines = [f"base_url : {self.base_url}"]
        try:
            models = self.list_models()
        except LMStudioError as e:
            return "\n".join(lines + [f"상태     : 연결 실패", f"{e}"])
        if not models:
            return "\n".join(lines + ["상태     : 서버는 응답하지만 로드된 모델이 없음"])
        lines.append(f"상태     : 정상 ({len(models)}개 모델)")
        for m in models:
            mark = " <- 사용" if (self.model or models[0]) == m else ""
            lines.append(f"           {m}{mark}")
        return "\n".join(lines)
