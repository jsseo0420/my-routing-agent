"""API 없이 도는 테스트. 평소에는 잘 지나가지 않는 안전 경로를 일부러 밟아 본다.  실행: python test_offline.py"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import agent
from routers import FLAGS, ROUTERS
from tools import calc_allowance, judge_attendance, leave_deadlines, search_schedule

T = "2026-12-23"
agent.QUEUE = Path(tempfile.mkdtemp()) / "queue.jsonl"


def fake_router(route="ALLOWANCE", conf=0.99, **flags):
    return lambda q: {"route": route, "confidence": conf, "probs": {}, "reason": "", "flags": {k: flags.get(k, 0.0) for k in FLAGS}}


def fake_llm(*answers):
    """호출될 때마다 answers를 차례로 돌려주는 가짜 답변 모델. 예외를 넣으면 그 예외를 낸다."""
    calls = iter(answers)

    def parse(**kw):
        a = next(calls)
        if isinstance(a, Exception):
            raise a
        return NS(output=[], output_parsed=kw["text_format"](answer=a, calculation="", documents=[], must_report=False, sections=["M1"]))
    return lambda: NS(responses=NS(parse=parse))


def run(router, *answers):
    ROUTERS["fake"], agent.CONF_MIN["fake"], agent.client = router, 0.7, fake_llm(*answers)
    n = len(agent.QUEUE.read_text("utf-8").splitlines()) if agent.QUEUE.exists() else 0
    s = agent.ask("장려금 하루 얼마예요?", router="fake", today=T)
    m = len(agent.QUEUE.read_text("utf-8").splitlines()) if agent.QUEUE.exists() else 0
    return s, m - n


def test_tools():
    j = lambda i=None, o=None, m=0: judge_attendance(T, i, o, m)["판정"]
    assert [j("10:10"), j("10:11"), j("14:30"), j(None, "17:50"), j(None, "17:49"), j(None, "14:29"), j("11:00", "14:00"), j(None, None, 220)] == \
        ["정상 출석", "지각", "결석", "정상 출석", "조퇴", "결석", "결석", "결석"]
    assert calc_allowance(T, 14, 20)["지급액"] == "0원" and calc_allowance(T, 16, 20)["지급액"] == "320,000원"
    assert calc_allowance(T, 22, 22)["지급액"] == "400,000원" and calc_allowance(T, 18, None)["훈련일수"] == 21
    assert leave_deadlines(T, "2026-12-22")["지금_신청_가능"] and not leave_deadlines(T, "2026-12-21")["지금_신청_가능"]
    assert search_schedule(T, "Main Quest", T, None)["일정"][0].startswith("2026-12-31")
    assert search_schedule(T, None, "2026-12-25", "2026-12-25")["교육_일정이_없는_평일"]


def test_paths():
    s, q = run(fake_router(), "1일 20,000원입니다.")
    assert (s["action"], s["tries"], q) == ("HANDLE", 1, 0)
    s, q = run(fake_router(), "1일 33,000원입니다.", "1일 2만원입니다.")
    assert (s["action"], s["tries"], q) == ("HANDLE", 2, 0), "근거 없는 숫자는 한 번 다시 쓴다"
    s, q = run(fake_router(), "1일 33,000원입니다.", "1일 35,000원입니다.")
    assert (s["action"], q) == ("HUMAN", 1) and "35,000" not in s["result"]["answer"], "두 번 틀리면 답을 내보내지 않고 넘긴다"
    s, q = run(fake_router(), RuntimeError("API 장애"))
    assert (s["action"], q) == ("HUMAN", 1), "답변 모델이 죽으면 사람에게 넘긴다"

    def broken(q):
        raise ConnectionError
    s, q = run(broken)
    assert (s["action"], s["confidence"], q) == ("HUMAN", 0.0, 1), "라우터가 죽으면 사람에게 넘긴다"
    s, q = run(fake_router(conf=0.6))
    assert (s["action"], s["route"], q) == ("HUMAN", "ALLOWANCE", 1), "확신도가 낮으면 분류는 그대로 두고 넘긴다"
    for f in FLAGS:
        s, q = run(fake_router(**{f: 0.9}))
        assert (s["action"], q) == ("HUMAN", 1)
    s, q = run(fake_router("OTHER"))
    assert (s["action"], q) == ("OUT_OF_SCOPE", 0), "범위 밖은 안내만 하고 대기열에 쌓지 않는다"
    assert all(json.loads(x)["why"] for x in agent.QUEUE.read_text("utf-8").splitlines())


if __name__ == "__main__":
    test_tools()
    test_paths()
    print("모두 통과")
