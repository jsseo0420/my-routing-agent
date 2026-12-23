r"""수강생 문의 라우팅 에이전트 (LangGraph)
classify -> gate -> [attendance | leave | allowance | course] -> verify -> 끝
                 \-> human(운영진 대기열)   \-> out_of_scope
사용: python agent.py "10시 15분에 들어왔으면 지각인가요?"
"""
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from routers import FLAGS, MODEL, ROUTERS, client, failed
from tools import TOOLS, UNITS, WEEKDAY, unit_of

ROOT = Path(__file__).parent
QUEUE = ROOT / "data" / "human_queue.jsonl"
ROUTER = os.getenv("ROUTER", "llm")
# 확신도의 뜻이 라우터마다 달라 기준도 따로 둔다. 조정용(dev) 표를 보고 정했다(REPORT.md 4장).
CONF_MIN = {"rule": 0.5, "llm": 0.7, "decision": 0.5}
FLAG_MIN = 0.5
FLAG_TEXT = {"personal": "개인 기록 조회·정정 필요", "sensitive": "신고·항의 등 민감한 문의",
             "unclear": "무엇을 묻는지 불분명", "multi": "여러 범주의 질문이 섞임"}


class State(TypedDict, total=False):
    question: str
    today: str
    router: str
    route: str
    confidence: float
    probs: dict
    flags: dict
    reason: str
    action: str           # HANDLE / HUMAN / OUT_OF_SCOPE
    handoff_reason: str
    evidence: str         # 이 범주에서 읽은 문서
    source: str
    tool_log: list
    result: dict          # 범주별 형식의 처리 결과
    unsupported: list     # 근거에 없는 숫자
    tries: int


# ---- 범주별 결과 형식 ----
class AttendanceResult(BaseModel):
    answer: str = Field(description="결론부터 말하는 1~3문장 답변")
    verdict: str = Field(description="구체적인 상황이면 정상 출석/지각/조퇴/외출/결석 등 판정, 일반 질문이면 '해당 없음'")
    caution: str = Field(description="함께 알아야 할 주의사항 한 문장. 없으면 빈 문자열")
    sections: list[str] = Field(description="근거로 쓴 조항 번호. 예: A1")


class LeaveResult(BaseModel):
    answer: str = Field(description="결론부터 말하는 1~3문장 답변")
    recognized_days: str = Field(description="인정 일수. 문서에 없으면 '운영진 확인 필요'")
    documents: list[str] = Field(description="제출할 증빙서류")
    deadlines: str = Field(description="신청 기한과 증빙 제출 기한")
    sections: list[str] = Field(description="근거로 쓴 조항 번호. 예: L2")


class AllowanceResult(BaseModel):
    answer: str = Field(description="결론부터 말하는 1~3문장 답변")
    calculation: str = Field(description="금액이나 출석률을 계산했으면 계산 과정, 아니면 빈 문자열")
    documents: list[str] = Field(description="제출할 서류. 없으면 빈 목록")
    must_report: bool = Field(description="훈련기관에 알려야 하는 상황인가")
    sections: list[str] = Field(description="근거로 쓴 조항 번호. 예: M1")


class CourseResult(BaseModel):
    answer: str = Field(description="결론부터 말하는 1~3문장 답변")
    dates: list[str] = Field(description="관련 일정. 'YYYY-MM-DD 일정명'. 없으면 빈 목록")
    steps: list[str] = Field(description="설치·설정 문의면 순서대로 할 일. 번호는 붙이지 않는다. 아니면 빈 목록")
    sections: list[str] = Field(description="근거로 쓴 조항 번호. 예: C2")


HANDLERS = {  # 범주마다 읽는 문서, 쓰는 도구, 결과 형식, 지시가 모두 다르다.
    "ATTENDANCE": ("attendance.md", "judge_attendance", AttendanceResult,
                   "너는 출결 담당이다. 시각이 나오면 도구로 판정하고 판정 결과를 바꾸지 않는다. 이유는 도구의 '적용한_기준'에 적힌 시각 그대로 말한다. 수업은 10~18시이므로 '2시', '3시'는 14시, 15시다."),
    "LEAVE": ("leave.md", "leave_deadlines", LeaveResult,
              "너는 공가·휴가 담당이다. 인정 일수, 증빙서류, 기한을 빠뜨리지 않는다. '어제', '내일'처럼 발생일을 알 수 있으면 도구로 마감일을 계산한다."),
    "ALLOWANCE": ("allowance.md", "calc_allowance", AllowanceResult,
                  "너는 장려금·고용형태 담당이다. 출석일수가 나오면 도구로 계산한다. 금액은 고용형태가 지급 대상일 때의 값임을 밝힌다."),
    "COURSE": ("course.md", "search_schedule", CourseResult,
               "너는 과정·학습도구 담당이다. 날짜는 반드시 도구로 찾는다. 설치·설정 문의에는 할 일을 순서대로 적는다."),
}
COMMON = """아래 [규정]과 도구 결과에 있는 내용만으로 수강생에게 존댓말로 답한다.
- 규정에 없거나 [운영진 확인]으로 표시된 내용은 단정하지 말고, 무엇을 운영진에게 확인해야 하는지 말한다.
- 규정과 도구 결과에 없는 숫자, 날짜, 금액을 쓰지 않는다.
- 담당자에게 전달했다거나 접수했다고 말하지 않는다. 너에게는 그런 기능이 없다.
- 결론과 함께 그 결론이 나온 규정의 기준(시각, 횟수, 비율, 기한 등)을 한 번은 말한다. 도구로 날짜를 계산했으면 원래 기한 규칙도 함께 말한다.
- 규정이 단정한 내용을 '~될 수 있다'로 흐리지 않는다.
- 조항 번호는 sections에만 적는다."""


# ---- 노드 ----
def classify(state: State) -> dict:
    try:
        return ROUTERS[state["router"]](state["question"])
    except Exception as e:  # 라우터가 죽어도 문의는 사라지지 않고 사람에게 간다
        return failed(f"라우터 오류: {type(e).__name__}")


def gate(state: State) -> dict:
    """분류 결과는 건드리지 않고, 처리할지 넘길지만 정한다."""
    on = [FLAG_TEXT[k] for k in FLAGS if state["flags"][k] >= FLAG_MIN]
    if on:
        return {"action": "HUMAN", "handoff_reason": ", ".join(on)}
    if state["confidence"] < CONF_MIN[state["router"]]:
        return {"action": "HUMAN", "handoff_reason": f"확신도 {state['confidence']:.2f}가 기준보다 낮음"}
    return {"action": "OUT_OF_SCOPE" if state["route"] == "OTHER" else "HANDLE"}


def pick_path(state: State) -> str:
    return {"HUMAN": "human", "OUT_OF_SCOPE": "out_of_scope"}.get(state["action"], state["route"].lower())


def make_handler(route: str):
    doc, tool_name, schema, role = HANDLERS[route]
    fn, spec = TOOLS[tool_name]

    def handler(state: State) -> dict:
        evidence = (ROOT / "data" / "notices" / doc).read_text(encoding="utf-8")
        today, tries = state["today"], state.get("tries", 0) + 1
        u = unit_of(today)
        now = f"오늘은 {today}({WEEKDAY[date.fromisoformat(today).weekday()]})"
        now += f", {u}번째 단위기간({UNITS[u - 1][0]} ~ {UNITS[u - 1][1]})이다." if u else ", 훈련기간이 아니다."
        inst = f"{role}\n{COMMON}\n{now}\n\n[규정]\n{evidence}"
        if state.get("unsupported"):
            inst += f"\n\n직전 답변에 근거 없는 숫자가 있었다: {state['unsupported']}. 이 숫자를 빼고 다시 답한다."
        log, msgs = [], [{"role": "user", "content": state["question"]}]
        base = {"evidence": evidence + "\n" + now, "source": doc, "tries": tries, "tool_log": log}
        try:
            for step in range(4):
                r = client().responses.parse(model=MODEL, instructions=inst, input=msgs, tools=[spec],
                                             tool_choice="none" if step == 3 else "auto", text_format=schema)
                calls = [o for o in r.output if o.type == "function_call"]
                if not calls:
                    break
                msgs += [o.model_dump(exclude={"parsed_arguments", "status"}, exclude_none=True) for o in r.output]
                for c in calls:
                    args = json.loads(c.arguments)
                    try:
                        out = fn(today, **args)
                    except (ValueError, TypeError) as e:
                        out = {"오류": f"입력을 해석할 수 없음: {e}"}
                    log.append({"tool": tool_name, "args": args, "output": out})
                    msgs.append({"type": "function_call_output", "call_id": c.call_id, "output": json.dumps(out, ensure_ascii=False)})
            if r.output_parsed is None:
                raise ValueError("빈 답변")
            return {**base, "result": r.output_parsed.model_dump()}
        except Exception as e:
            return {**base, "result": {}, "handoff_reason": f"답변 생성 실패: {type(e).__name__}"}

    return handler


def numbers(text: str) -> set[int]:
    """문장 속 숫자를 정수로 모은다. 20,000 과 2만 은 같은 값으로 본다."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(\d+)\s*만", lambda m: str(int(m[1]) * 10000), text)
    return {int(n) for n in re.findall(r"\d+", text)}


def verify(state: State) -> dict:
    """답변의 숫자가 규정, 도구 결과, 질문 가운데 어디에도 없으면 근거 없는 숫자로 본다."""
    if not state["result"]:
        return {"unsupported": []}
    said = numbers(" ".join(str(v) for k, v in state["result"].items() if k != "sections"))
    known = numbers(state["evidence"] + state["question"] + json.dumps(state["tool_log"], ensure_ascii=False))
    known |= {n - 12 for n in known if 13 <= n <= 23}  # 14시 = 오후 2시
    return {"unsupported": sorted(said - known)}


def after_verify(state: State) -> str:
    if not state["result"]:
        return "human"
    if state["unsupported"]:
        return state["route"].lower() if state["tries"] < 2 else "human"
    return "done"


def human(state: State) -> dict:
    """실제로 운영진 대기열에 남긴다. 답변 문장이 아니라 이 경로가 넘기기를 수행한다."""
    why = state.get("handoff_reason") or f"근거 없는 숫자가 두 번 나옴: {state.get('unsupported')}"
    if os.getenv("QUEUE_OFF") != "1":
        ticket = {"at": datetime.now().isoformat(timespec="seconds"), "question": state["question"],
                  "route": state["route"], "confidence": state["confidence"], "why": why}
        with QUEUE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    msg = "운영진 확인이 필요한 문의라 운영진 대기열에 남겼습니다."
    if state["flags"].get("unclear", 0) >= FLAG_MIN:
        msg += " 무엇에 대한 문의인지 조금 더 적어 다시 물어보시면 바로 안내해 드릴 수도 있습니다."
    if state["flags"].get("multi", 0) >= FLAG_MIN:
        msg += " 질문을 하나씩 나눠 물어보시면 바로 안내해 드릴 수도 있습니다."
    return {"action": "HUMAN", "handoff_reason": why, "result": {"answer": msg}}


def out_of_scope(state: State) -> dict:
    return {"result": {"answer": "출결, 공가·휴가, 장려금·고용형태, 과정 일정·학습 도구에 대한 문의만 안내할 수 있습니다. 그 밖의 내용은 담당 채널이나 다른 자료를 이용해 주세요."}}


def build():
    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("gate", gate)
    names = [r.lower() for r in HANDLERS]
    for r in HANDLERS:
        g.add_node(r.lower(), make_handler(r))
        g.add_edge(r.lower(), "verify")
    g.add_node("verify", verify)
    g.add_node("human", human)
    g.add_node("out_of_scope", out_of_scope)
    g.add_edge(START, "classify")
    g.add_edge("classify", "gate")
    g.add_conditional_edges("gate", pick_path, names + ["human", "out_of_scope"])
    g.add_conditional_edges("verify", after_verify, {**{n: n for n in names}, "human": "human", "done": END})
    g.add_edge("human", END)
    g.add_edge("out_of_scope", END)
    return g.compile()


GRAPH = build()


def ask(question: str, router: str = ROUTER, today: str | None = None) -> State:
    return GRAPH.invoke({"question": question.strip(), "router": router, "today": today or date.today().isoformat()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    s = ask(" ".join(sys.argv[1:]) or "10시 15분에 들어왔으면 지각인가요?")
    print(json.dumps({k: v for k, v in s.items() if k != "evidence"}, ensure_ascii=False, indent=2))
