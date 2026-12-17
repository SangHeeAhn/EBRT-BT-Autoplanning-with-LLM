#!/usr/bin/env python3
"""EMBRACE 검증 도구 MCP 서버 (선택 사항) — `pip install mcp` 필요.

MCP를 지원하는 클라이언트(LM Studio, Claude Code 등)에서 모델이 스스로 계산·검증
도구를 호출할 수 있게 한다. 도구는 모두 읽기 전용 계산이다.

웹 화면·run_plan.py·run_model_compare.py의 에이전트 루프는 이 서버 없이 같은 도구를
직접 쓴다 (설정 agent.tools 또는 --tools). 이 서버는 MCP 클라이언트에서 따로 쓸 때 필요하다.

    python mcp_server.py            # stdio 전송

주의: 이 서버는 모델의 자기 점검용이다. 조정안의 최종 통과 여부는 run_plan.py의
오케스트레이터가 같은 함수로 다시 검사해 정한다. 모델이 이 도구를 부르지 않거나
결과를 잘못 읽어도 위반안은 의사에게 가지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ebrtbt import tools  # noqa: E402

try:                                   # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:
    try:                               # mcp 1.x
        from mcp.server.fastmcp import FastMCP as _Server
    except ImportError:  # pragma: no cover
        sys.exit("mcp 패키지가 없습니다: pip install mcp")

server = _Server("ebrtbt-guard")
for _fn in (tools.eqd2_convert, tools.per_fraction_dose, tools.remaining_budget,
            tools.validate_dwell_times,
            # 계획 조회: 중요 지점, 맞교환, 가중치 미리 돌려 보기, 민감도, 프로토콜 원칙
            tools.plan_key_points, tools.plan_tradeoff, tools.try_weights,
            tools.weight_sensitivity, tools.protocol_guidance):
    server.tool()(_fn)

if __name__ == "__main__":
    server.run()
