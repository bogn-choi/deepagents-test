"""NVIDIA-style DeepAgent Weather System
deepagents 라이브러리의 create_deep_agent를 활용한 멀티 서브에이전트 날씨 분석 예시.
"""

from langchain_core.tools import tool
from langchain.agents.middleware import wrap_tool_call
from deepagents import create_deep_agent

from ollama_cloud import OllamaCloudChat


# -----------------------------
# Tools
# -----------------------------

@tool
def get_weather(city: str) -> dict:
    """도시의 날씨 데이터를 조회하여 JSON 형태로 반환합니다.

    Args:
        city: 도시 이름 (예: 'seoul', 'tokyo', 'new york')

    Returns:
        날씨 정보 dict (cond, temp, unit)
    """
    weather_data = {
        "seoul": {"cond": "맑음", "temp": 18, "unit": "C"},
        "tokyo": {"cond": "흐림", "temp": 22, "unit": "C"},
        "new york": {"cond": "비", "temp": 59, "unit": "F"},
    }
    return weather_data.get(city.lower(), {"error": "not_found"})


@tool
def convert_to_celsius(temp: float, unit: str) -> float:
    """온도를 섭씨로 변환합니다.

    Args:
        temp: 변환할 온도값
        unit: 원래 단위 ('C' 또는 'F')

    Returns:
        섭씨 온도
    """
    if unit == "F":
        return round((temp - 32) * 5 / 9, 1)
    return temp


@tool
def compare_weather(data: list) -> str:
    """여러 도시의 섭씨 온도를 비교하여 가장 따뜻한 도시를 반환합니다.

    Args:
        data: [{"city": "...", "temp_c": ..., "cond": "..."}] 형태의 리스트

    Returns:
        가장 따뜻한 도시 정보 문자열
    """
    sorted_data = sorted(data, key=lambda x: x["temp_c"], reverse=True)
    top = sorted_data[0]
    return f"{top['city']}가 가장 따뜻합니다 ({top['temp_c']}°C)"


# -----------------------------
# Middleware
# -----------------------------

# task 도구의 실제 파라미터: description (str), subagent_type (str)
# Ollama 모델이 subagent, input, instructions 등 잘못된 이름을 자주 사용하므로
# 자동으로 올바른 파라미터로 변환하는 미들웨어
@wrap_tool_call
def fix_task_params(request, handler):
    """task 도구 호출 시 잘못된 파라미터명을 자동 수정."""
    tc = request.tool_call

    if tc["name"] == "task":
        args = dict(tc.get("args", {}))
        fixed = {}

        # subagent_type 수정: subagent, name, agent 등 → subagent_type
        for key in ("subagent_type", "subagent", "name", "agent", "agent_name"):
            if key in args:
                fixed["subagent_type"] = str(args[key])
                break

        # description 수정: input, instructions, task 등 → description
        if "description" not in args:
            desc_parts = []
            for key in ("input", "instructions", "task", "query", "message", "prompt"):
                if key in args:
                    val = args[key]
                    desc_parts.append(str(val) if isinstance(val, dict) else val)
            fixed["description"] = ". ".join(desc_parts) if desc_parts else str(args)
        else:
            fixed["description"] = args["description"]

        # description은 반드시 문자열
        if not isinstance(fixed.get("description"), str):
            fixed["description"] = str(fixed["description"])

        tc["args"] = fixed

    return handler(request)


@wrap_tool_call
def log_tool_calls(request, handler):
    """툴 호출 시 실시간 로깅."""
    tc = request.tool_call
    tool_name = tc["name"]
    tool_args = tc.get("args", {})
    args_str = ", ".join(f"{k}={v}" for k, v in tool_args.items())
    print(f"  🔧 Tool Call: {tool_name}({args_str})")

    result = handler(request)

    if hasattr(result, "content"):
        content_preview = str(result.content)[:80]
    else:
        content_preview = "[Command]"
    print(f"  ✅ Tool Result: {tool_name} -> {content_preview}")

    return result


# -----------------------------
# Models (핵심 분리)
# -----------------------------

planner_llm = OllamaCloudChat(model="qwen3-coder:480b", temperature=0.3)
worker_llm = OllamaCloudChat(model="gpt-oss:120b", temperature=0.1)


# -----------------------------
# Sub Agents
# -----------------------------

# 1) 데이터 수집 + 변환을 하나의 에이전트로 통합 (API 호출 최소화)
fetcher_agent = {
    "name": "weather_fetcher",
    "description": (
        "도시의 날씨 데이터를 조회하고 온도를 섭씨로 변환합니다. "
        "하나 이상의 도시 이름을 전달하면 각 도시의 날씨 조건과 섭씨 온도를 반환합니다."
    ),
    "model": worker_llm,
    "tools": [get_weather, convert_to_celsius],
    "system_prompt": """당신은 날씨 데이터 처리 전문 에이전트입니다.

## 작업 흐름
1. get_weather 도구로 각 도시의 날씨를 조회
2. unit이 "F"인 경우 convert_to_celsius로 섭씨 변환
3. 모든 도시의 데이터를 정리하여 반환

## 출력 형식
각 도시별로 아래 정보를 정리하세요:
- 도시명
- 날씨 상태 (cond)
- 섭씨 온도 (temp_c)

데이터를 변환한 후 결과를 명확하게 정리하여 알려주세요.""",
}

# 2) 분석 에이전트
analyzer_agent = {
    "name": "weather_analyzer",
    "description": (
        "여러 도시의 날씨 데이터를 비교 분석합니다. "
        "섭씨 온도 기준으로 가장 따뜻한 도시를 찾고 전체적인 날씨를 요약합니다."
    ),
    "model": planner_llm,
    "tools": [compare_weather],
    "system_prompt": """당신은 날씨 분석 전문 에이전트입니다.

## 작업 흐름
1. 입력받은 도시들의 섭씨 온도와 날씨 상태를 정리
2. compare_weather 도구로 가장 따뜻한 도시 확인
3. 전체 도시의 날씨를 비교하여 한국어로 상세히 설명

## 출력 내용
- 각 도시의 날씨 상태와 온도
- 가장 따뜻한 도시와 그 이유
- 전체적인 날씨 비교 요약""",
}


# -----------------------------
# Deep Agent
# -----------------------------

def create_agent():
    return create_deep_agent(
        model=planner_llm,
        tools=[get_weather, convert_to_celsius, compare_weather],
        middleware=[fix_task_params, log_tool_calls],
        subagents=[fetcher_agent, analyzer_agent],
        system_prompt="""당신은 DeepAgent 기반 날씨 분석 시스템입니다.

## 사용 가능한 서브에이전트 (task 도구로 호출)
- weather_fetcher: 날씨 데이터 조회 + 섭씨 변환
- weather_analyzer: 날씨 비교 분석

## task 도구 사용법
task 도구는 2개의 파라미터를 받습니다:
- description: 서브에이전트에게 전달할 작업 설명 (문자열)
- subagent_type: 서브에이전트 이름 (weather_fetcher 또는 weather_analyzer)

예시: task(description="서울, 도쿄, 뉴욕의 날씨를 조회하고 섭씨로 변환하세요", subagent_type="weather_fetcher")

## 작업 순서
1. write_todos로 작업 계획 수립
2. task(description=..., subagent_type="weather_fetcher") 로 날씨 조회
3. task(description=..., subagent_type="weather_analyzer") 로 결과 분석
4. 최종 결론 도출""",
    )


# -----------------------------
# Run
# -----------------------------

def main():
    agent = create_agent()

    query = "서울, 도쿄, 뉴욕 중 가장 따뜻한 도시는?"

    print("=== DeepAgent 날씨 분석 시스템 ===\n")
    print(f"Q: {query}\n")

    try:
        result = agent.invoke({"messages": [query]})
    except Exception as e:
        print(f"\n❌ 에러 발생: {e}")
        return

    print("\n=== FINAL ANSWER ===\n")

    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and msg.content:
            msg_name = getattr(msg, "name", None)
            if not msg_name:
                tool_calls = getattr(msg, "tool_calls", [])
                if not tool_calls:
                    print(msg.content)
                    break


if __name__ == "__main__":
    main()
