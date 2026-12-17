"""Three agents (arms) — they differ only in the part that sets the optimization conditions.

  rule : rule-based (heuristics of the brachyplan Planner)
  text : text LLM — sees only the numeric tables
  vlm  : VLM — the same tables + cumulative dose slice images + DVH image

All three arms use the same goals, the same convex optimizer and the same safeguards (range clip, trust region,
blocking dose_max on targets). text and vlm also share the same prompt wording and differ only in whether images are included.
That is what lets a comparison experiment isolate "the value of image input".

The model produces neither dwell times nor dose numbers. It only adjusts weights and goal doses.
"""

from __future__ import annotations

import base64

from brachyplan.agent.lm_client import EmptyContentError, LMStudioClient, LMStudioError, LMStudioTimeout
from brachyplan.agent.planner import SYSTEM_PROMPT, Planner

from .audit import known_values

ARMS = ("rule", "text", "vlm")

COMBO_PROMPT = SYSTEM_PROMPT + """

## 복합치료(EBRT + BT) 맥락
- 목표값은 EMBRACE-II의 **EBRT+BT 총 EQD2 제약**에서 EBRT 선량과 이미 조사한 BT
  fraction을 빼고, 남은 여유를 남은 fraction 수로 나눈 **이번 fraction의 물리선량**입니다.
- 매 반복마다 결정론적 검증 도구가 계산한 "예측 총 EQD2" 표가 주어집니다. 그 표의
  숫자만 사실로 취급하십시오. 표에 없는 선량 숫자를 만들어 쓰지 마십시오.
- limit(필수)을 넘는 계획은 검증 도구가 거절하며 의사에게 전달되지 않습니다.
- 여러 limit이 서로 충돌해 동시에 만족할 수 없어 보이면, 무엇을 포기할지 스스로
  정하지 말고 reasoning에 그 충돌을 적으십시오. 선택은 의사가 합니다.
- 임상 맥락(병기, 종양 크기, 의사 메모)이 주어지면 soft 목표 사이의 우선순위를
  정할 때 반영하고, reasoning에 어떤 맥락을 어떻게 반영했는지 한 문장으로 적으십시오.

## EMBRACE II 프로토콜의 계획 원칙 (10.6절)
- limit(필수)은 거의 모든 환자에서 지켜야 하고, aim은 환자 상황에 따라 벗어날 수 있습니다.
  limit을 모두 지킨 뒤에 aim을 맞추십시오. aim을 맞추려고 limit 여유를 줄이지 마십시오.
- CTV-HR D90은 90~95 Gy 범위가 목표입니다. 95 Gy를 넘겨 더 올릴 이유는 없습니다.
- 질 선량 낮추기: ICRU recto-vaginal point 65 Gy 미만이 1순위입니다. 표적 선량을 유지하면서
  Rectum·RV point 쪽 선량을 낮추는 방향(질 쪽 선원 비중을 줄이고 tandem·needle 쪽을 늘림)을
  우선 검토하십시오.
- Sigmoid·Bowel 제약은 장이 움직이지 않아 같은 부위가 반복 조사될 때만 유효합니다.
  이 두 구조물 때문에 표적 limit을 포기하지 마십시오. 충돌하면 reasoning에 적으십시오.
- 표적이 매우 작을 때 선량을 과하게 줄이지 않도록 Point A 65 Gy가 안전 기준으로 있습니다.
- CTV-HR 위쪽(머리 쪽) 약 1 cm는 불확실성 여유입니다. OAR 목표가 충족된다면 그쪽 선량을
  모양을 맞추려고 일부러 줄이지 않습니다.

## reasoning 작성 규칙
- **한국어로만** 씁니다. 구조물 이름(HR_CTV 등), 지표 이름(D90, D2cm³), 단위(Gy)만 영문을 씁니다.
- 2~3문장으로, 중요한 것만 씁니다: (1) 어느 지표가 문제였는지, (2) 무엇을 어떻게 바꿨는지,
  (3) **왜 그렇게 바꿨는지**. (3)은 반드시 포함합니다.
- 문제가 없는 지표를 나열하거나 표의 숫자를 되풀이하지 않습니다."""

IMAGE_NOTE = """

## 첨부 그림
1. 예상 총 EQD2 지도(α/β=3): 표적을 지나는 단면. 색 = EBRT + 현재안×전체 BT 횟수,
   흰 등선량선 65/75/90 Gy, 색 윤곽 = 구조물. OAR의 어느 부분이 고선량 영역에
   닿아 있는지, EBRT 고선량 영역과 BT 고선량 영역이 겹치는지 보십시오.
2. 이번 fraction의 DVH: 세로 점선 = aim, 실선 = limit.
그림은 공간적 판단에만 쓰고, 수치는 표의 값을 쓰십시오."""

TOOL_NOTE = """

## 계획 조회 도구
메시지 끝의 "도구가 미리 조회한 결과"는 결정론적 계산입니다. 표와 같은 수준의 사실로 쓰십시오.
- **우선순위** 맨 위 항목부터 푸십시오. 위 단계가 미충족이면 아래 단계를 얻으려고 양보하지 않습니다.
- **중요 지점**은 어느 장기의 어느 부분이 어느 채널 때문에 높은지 알려 줍니다. 문제가 된 장기의
  고선량부를 만드는 채널이 표적 저선량부에도 필요한 채널인지 보고, 충돌하는지 판단하십시오.
- **가중치 민감도**는 가중치를 하나씩 움직인 실제 결과입니다. 원하는 방향으로 움직이고 다른 limit을
  깨지 않는 가중치를 고르십시오. 민감도 표에 효과가 없다고 나온 방향을 고르지 마십시오.
- 더 확인하고 싶으면 도구를 부를 수 있습니다. 특히 `try_adjustment`로 후보를 미리 돌려 보고,
  결과가 limit을 깨면 값을 고쳐 다시 시도한 뒤에 최종 답을 내십시오. 도구는 호출당 한두 번이면 충분합니다.
- 도구 확인이 끝나면 지시된 JSON 형식으로 최종 조정을 내십시오. 확인한 조정과 같은 값을 내야 합니다."""


class ComboPlanner(Planner):
    """Planner shared by text / vlm. With images=True the images are sent along."""

    def __init__(self, client: LMStudioClient | None, structures: list[str],
                 images: bool = False, context_provider=None, image_provider=None,
                 toolbox=None, tool_rounds: int = 2, **kw):
        super().__init__(client, structures, **kw)
        self.toolbox = toolbox                       # PlanToolbox | None — plan query tools
        self.tool_rounds = int(tool_rounds)          # number of tool round trips allowed per call
        self.tools_unsupported = False               # did the server/model refuse tool calls?
        self.n_tool_calls = 0
        self.images = images
        self.context_provider = context_provider     # () -> str  (guard table, clinical context)
        self.image_provider = image_provider         # () -> list[png bytes]
        self.feedback = ""                           # guard rejection reason (filled in on retry)
        self.n_images_sent = 0
        self.last_prompt = ""
        self.known: list[float] = []                 # every number given in the prompts so far

    def propose(self, max_change_factor: float = 0.0, max_adjustments: int = 0, **kw):
        if self.toolbox is not None:                 # make dry runs use the same safeguards as the confirmed run
            self.toolbox.max_change_factor = max_change_factor
            self.toolbox.max_adjustments = max_adjustments
        return super().propose(max_change_factor=max_change_factor, max_adjustments=max_adjustments, **kw)

    def _chat_with_tools(self, messages: list, with_schema: bool):
        """Run the tool round trips, then get the final answer. If tools do not work, ask once without tools."""
        final = dict(json_schema=self.schema if with_schema else None,
                     schema_name="plan_adjustment", seed=self.seed)
        if self.tools_unsupported or self.tool_rounds <= 0:
            return self.client.chat(messages, **final)
        specs = self.toolbox.specs()
        for _ in range(self.tool_rounds):
            try:
                res = self.client.chat(messages, seed=self.seed, tools=specs)
            except LMStudioError as e:
                if isinstance(e, (LMStudioTimeout, EmptyContentError)):
                    raise
                self.tools_unsupported = True
                self.notes.append("이 모델·서버는 도구 호출을 받지 않아, 미리 조회한 결과만 주고 진행했습니다.")
                return self.client.chat(messages, **final)
            calls = getattr(res, "tool_calls", None) or []
            if not calls:
                return res                               # answered directly without tools
            messages.append({"role": "assistant", "content": res.content or "", "tool_calls": calls})
            for c in calls:
                f = c.get("function") or {}
                result = self.toolbox.call(str(f.get("name", "")), f.get("arguments"))
                self.n_tool_calls += 1
                self.known += known_values(result)
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": result})
        messages.append({"role": "user", "content": "도구 확인은 여기까지입니다. 이제 지시된 JSON 형식으로 최종 조정을 내십시오."})
        return self.client.chat(messages, **final)

    def _call(self, msg: str, with_schema: bool):
        text = msg
        if self.context_provider is not None:
            text += "\n\n" + self.context_provider()
        if self.toolbox is not None:
            text += "\n\n" + self.toolbox.digest()
        if self.feedback:
            text += ("\n\n## 검증 도구가 직전 조정안을 거절했습니다\n" + self.feedback +
                     "\n위 limit 위반을 먼저 해소하십시오.")
        if not with_schema or self.toolbox is not None:
            text += self._schema_instruction()       # a schema cannot be enforced during tool round trips, so instruct in text as well
        self.last_prompt = text
        self.known += known_values(text)

        system = COMBO_PROMPT + (TOOL_NOTE if self.toolbox is not None else "")
        content: str | list = text
        if self.images and self.image_provider is not None:
            pngs = self.image_provider()
            if pngs:
                system += IMAGE_NOTE
                content = [{"type": "text", "text": text}]
                for png in pngs:
                    b64 = base64.b64encode(png).decode("ascii")
                    content.append({"type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"}})
                self.n_images_sent += len(pngs)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        if self.toolbox is not None:
            return self._chat_with_tools(messages, with_schema)
        return self.client.chat(
            messages, json_schema=self.schema if with_schema else None,
            schema_name="plan_adjustment", seed=self.seed)


class TrackedClient(LMStudioClient):
    """Client that counts call outcomes — instrumentation to see "did the model actually answer" in model comparison.

    From the plan result alone, a case solved by the rules because the model failed cannot be told apart from one the model solved.
    Failure types (timeout, empty response, other), responses truncated at the token limit, and reasoning tokens are counted separately.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.stats = {"requests": 0, "ok": 0, "timeout": 0, "empty": 0, "error": 0, "truncated": 0,
                      "from_reasoning": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "reasoning_tokens": 0, "errors": []}

    def chat(self, messages, **kw):
        st = self.stats
        st["requests"] += 1
        try:
            r = super().chat(messages, **kw)
        except LMStudioError as e:
            kind = ("timeout" if isinstance(e, LMStudioTimeout)
                    else "empty" if isinstance(e, EmptyContentError) else "error")
            st[kind] += 1
            if kind == "empty" and "finish_reason = length" in str(e):
                st["truncated"] += 1
            if len(st["errors"]) < 5:
                # For HTTP errors the second line is the reason given by the server (e.g. the cause of a 400). Keep it too
                st["errors"].append(f"{type(e).__name__}: " + " | ".join(x.strip() for x in str(e).splitlines() if x.strip())[:400])
            raise
        st["ok"] += 1
        u = r.usage or {}
        st["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        st["completion_tokens"] += int(u.get("completion_tokens") or 0)
        st["reasoning_tokens"] += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        st["truncated"] += r.finish_reason == "length"
        st["from_reasoning"] += bool(r.from_reasoning)
        return r


def make_client(cfg) -> LMStudioClient:
    llm = cfg.section("llm")
    return TrackedClient(
        base_url=llm.get("base_url", "http://localhost:1234/v1"), model=llm.get("model"),
        timeout_s=float(llm.get("timeout_s", 300.0)),
        temperature=float(llm.get("temperature", 0.0)),
        max_tokens=int(llm.get("max_tokens", 6000)), api_key=llm.get("api_key"),
        disable_thinking=bool(llm.get("disable_thinking", False)))
