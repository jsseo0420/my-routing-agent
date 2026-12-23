"""라우터 세 가지. 모두 같은 모양의 dict를 돌려주므로 그래프에 바꿔 끼울 수 있다.
   route, confidence, probs, flags(넘기기 신호 4개의 0~1 값), reason"""
import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
DECISION_MODEL = "gpt-6-luna"  # Decisions API가 지원하는 유일한 모델(2026-12 공식 문서)

ROUTES = {
    "ATTENDANCE": "입실·퇴실·지각·조퇴·외출·결석의 기준과 체크 방법, 수료 출석률, 제적·경고, 카메라 등 수업 참여 규칙, 내 출석률·출결 기록, 부정 출석이나 수강생 사이의 문제",
    "LEAVE": "병원·면접·예비군·시험·경조사·해커톤 등의 사유로 빠질 때 출석 인정(공가), 휴가 사용, 그 증빙서류와 신청 기한",
    "ALLOWANCE": "훈련장려금의 금액·조건·지급 시기, 다른 지원금과의 중복, 아르바이트·취업·퇴사 등 고용형태, 휴학생·재학생·재직자 같은 신분별로 내는 서류",
    "COURSE": "훈련기간·단위기간·교육 일정·쉬는 날·퀘스트 날짜, 졸업 기준, LMS·Claude·디스코드·ZEP·출결 앱의 설치와 설정",
    "OTHER": "위 네 가지에 속하지 않거나, 무엇을 묻는지 알 수 없는 문의",
}
CONTEXT = """이 글은 'AI 에이전트 3기' 훈련과정의 수강생 문의 창구에 들어온 문의다.
수강생은 과정 이름이나 배경을 생략하고 묻는다. 수업, 출석, 서류, 신청, 일정 이야기는 모두 이 과정에 대한 것으로 읽는다."""
GUIDE = """AI 에이전트 3기 훈련과정의 수강생 문의를 담당 범주로 분류한다.
수강생이 쓴 단어가 아니라 원하는 결과로 판단한다. 여러 범주에 걸치면 아래 순서로 정한다.
1. 돈(장려금)이나 일(취업·알바)에 대한 결과를 알고 싶으면 ALLOWANCE. 장려금 때문에 출석률을 묻는 경우도 같다. 돈이나 일 이야기 없이 출석률만 물으면 ATTENDANCE.
2. 병원·면접·경조사처럼 증빙할 수 있는 사유로 빠진 시간을 출석으로 인정받고 싶으면 LEAVE. 늦잠·깜빡함 같은 개인 부주의로 어떻게 처리되는지 물으면 ATTENDANCE.
3. 수료 출석률은 ATTENDANCE, 학습 점수나 퀘스트가 들어가는 졸업 기준은 COURSE.
4. 코드 질문, 강의 내용 풀이, 다른 과정이나 기수, 일반 상식·추천은 OTHER."""
FLAGS = {
    "personal": "공지에 없는 이 수강생 개인의 기록(내 출석률, 남은 일수, 승인·지급·배정 상태)을 조회하거나 정정해 달라는 문의인가? 규칙이나 일반 기준을 묻거나, 본인이 알려 준 숫자·상황에 규칙을 적용해 달라는 문의는 아니다.",
    "sensitive": "다른 사람의 괴롭힘·욕설·부정행위를 신고하거나, 운영진에게 항의하거나, 책임자와의 대화를 요구하는 문의인가?",
    "unclear": "이 과정의 문의라는 점을 감안해도 무엇을 묻는지 정할 수 없는가? '그거', '저번에 그것'처럼 가리키는 대상이 없거나, 어떤 상황의 서류·신청인지 전혀 없거나, 감탄·호응뿐인 글이면 그렇다. 묻는 주제가 하나라도 드러나면 말투가 짧거나 오타가 있어도 아니다. 이 과정과 무관한 주제라도 무엇을 묻는지 분명하면 아니다.",
    "multi": "서로 다른 범주(출결 / 공가·휴가 / 장려금·고용형태 / 과정·도구)의 질문 두 개 이상에 각각 답해야 하는 문의인가?",
}


@lru_cache(maxsize=1)
def client() -> OpenAI:
    return OpenAI(timeout=60, max_retries=3)


# ---- 1. 규칙 라우터(기준 점수용) ----
RULES = [  # 위에서부터 먼저 걸린 규칙을 쓴다. 우선순위는 GUIDE와 같다.
    ("ALLOWANCE", ["장려금", "알바", "아르바이트", "프리랜서", "취업", "퇴사", "실업", "고용", "수당", "입금"]),
    ("LEAVE", ["공가", "휴가", "공결", "병원", "면접", "예비군", "결혼", "출산", "시험", "해커톤", "돌아가"]),
    ("ATTENDANCE", ["지각", "조퇴", "외출", "결석", "출석", "입실", "퇴실", "제적", "수료", "카메라", "QR"]),
    ("COURSE", ["졸업", "퀘스트", "일정", "LMS", "클로드", "Claude", "디스코드", "ZEP", "닉네임", "발표", "단위기간"]),
]
RULE_FLAGS = {"personal": ["제 출석", "제가 낸", "바꿔주세요", "확인 좀"], "sensitive": ["신고", "욕", "불친절", "책임자"]}


def rule_router(question: str) -> dict:
    q = question.lower()
    flags = {k: float(any(w in question for w in RULE_FLAGS.get(k, []))) for k in FLAGS}
    for route, words in RULES:
        hit = [w for w in words if w.lower() in q]
        if hit:
            return {"route": route, "confidence": 0.9, "probs": {}, "flags": flags, "reason": f"키워드: {', '.join(hit)}"}
    return {"route": "OTHER", "confidence": 0.3, "probs": {}, "flags": flags, "reason": "걸린 키워드 없음"}


# ---- 2. LLM 라우터(구조화된 출력) ----
class RouteDecision(BaseModel):
    reason: str = Field(description="수강생이 원하는 결과를 한 문장으로")
    route: Literal["ATTENDANCE", "LEAVE", "ALLOWANCE", "COURSE", "OTHER"]
    confidence: float = Field(description="0~1. 두 범주 사이에서 애매하면 0.5 미만")
    personal: bool = Field(description=FLAGS["personal"])
    sensitive: bool = Field(description=FLAGS["sensitive"])
    unclear: bool = Field(description=FLAGS["unclear"])
    multi: bool = Field(description=FLAGS["multi"])


def llm_router(question: str) -> dict:
    guide = CONTEXT + "\n\n" + GUIDE + "\n\n범주:\n" + "\n".join(f"- {k}: {v}" for k, v in ROUTES.items())
    d = client().responses.parse(model=MODEL, instructions=guide, input=question, text_format=RouteDecision).output_parsed
    if d is None:
        return failed("LLM이 답하지 않음")
    return {"route": d.route, "confidence": d.confidence, "probs": {}, "reason": d.reason,
            "flags": {k: float(getattr(d, k)) for k in FLAGS}}


# ---- 3. Decisions API 라우터(선택지별 확률) ----
def decision_router(question: str) -> dict:
    questions = [{"type": "choice", "name": "route", "instructions": GUIDE,
                  "choices": [{"value": k, "description": v} for k, v in ROUTES.items()]}]
    questions += [{"type": "predicate", "name": k, "instructions": v} for k, v in FLAGS.items()]
    r = client().decisions.create(model=DECISION_MODEL, input=[
        {"role": "developer", "content": CONTEXT}, {"role": "user", "content": question}], questions=questions)
    a = {x.name: x for x in r.answers}
    if any(x.type == "refusal" for x in a.values()):
        return failed("Decisions API가 판단을 거부함")
    probs = {p.value: p.probability for p in a["route"].probabilities}
    top = sorted(probs.items(), key=lambda x: -x[1])[:2]
    return {"route": a["route"].choice, "confidence": a["route"].confidence, "probs": probs,
            "flags": {k: a[k].probability for k in FLAGS},
            "reason": "확률 " + ", ".join(f"{k} {v:.0%}" for k, v in top)}


def failed(why: str) -> dict:
    """라우터가 답하지 못하면 확신도 0으로 두어 gate가 사람에게 넘기게 한다."""
    return {"route": "OTHER", "confidence": 0.0, "probs": {}, "flags": {k: 0.0 for k in FLAGS}, "reason": why}


ROUTERS = {"rule": rule_router, "llm": llm_router, "decision": decision_router}
