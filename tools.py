"""범주별 도구. 시각 판정, 날짜·금액 계산, 일정 검색은 LLM이 암산하지 않고 이 함수들이 한다."""
import csv
from datetime import date, timedelta
from pathlib import Path

DATA = Path(__file__).parent / "data"
UNITS = [("2026-10-21", "2026-11-20"), ("2026-11-21", "2026-12-20"), ("2026-12-21", "2027-01-20"),
         ("2027-01-21", "2027-02-20"), ("2027-02-21", "2027-03-20"), ("2027-03-21", "2027-04-13")]
WEEKDAY = "월화수목금토일"

with (DATA / "schedule.csv").open(encoding="utf-8") as f:
    SCHEDULE = list(csv.DictReader(f))
CLASS_DAYS = {r["date"] for r in SCHEDULE}


def unit_of(day: str) -> int | None:
    return next((i for i, (s, e) in enumerate(UNITS, 1) if s <= day <= e), None)


def _min(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def judge_attendance(today: str, check_in: str | None, check_out: str | None, outing_minutes: int) -> dict:
    """공지 A1~A3의 기준으로 하루 출결을 판정한다. 없는 시각은 정상 시각으로 가정한다."""
    i, o = _min(check_in or "10:00"), _min(check_out or "18:00")
    if o <= i:
        return {"판정": "판정 불가", "이유": "퇴실 시각이 입실 시각보다 빠르거나 같음"}
    start, end = max(i, 600), min(o, 1080)
    lunch = max(0, min(end, 840) - max(start, 780))
    attended = max(0, end - start - lunch - max(0, outing_minutes))
    late, early = i >= 611, o < 1070
    if i >= 870 or o < 870 or attended < 210:
        verdict = "결석"
    else:
        verdict = "·".join([n for n, on in (("지각", late), ("조퇴", early), ("외출", outing_minutes > 0)) if on]) or "정상 출석"
    why = [t for t, on in (("14:30 이후 입실은 결석", i >= 870), ("14:30 이전 퇴실은 결석", o < 870),
                           ("수업 참여가 3시간 30분(50%) 미만이면 결석", attended < 210)) if on]
    if verdict != "결석":
        why = [t for t, on in (("10:10까지의 입실은 정상 출석", not late), ("10:11 이후 입실은 지각", late),
                               ("14:30~17:49 퇴실은 조퇴", early), ("17:50부터 정상 퇴실", not early)) if on]
    return {"판정": verdict, "적용한_기준": why, "입실": check_in or "10:00(가정)", "퇴실": check_out or "18:00(가정)",
            "외출_분": outing_minutes, "수업_참여_시간": f"{attended // 60}시간 {attended % 60}분", "출석_최소_시간": "3시간 30분"}


def leave_deadlines(today: str, event_date: str) -> dict:
    """공가 발생일로 전산 신청 마감(+1일)과 증빙 제출 마감(+7일)을 계산한다."""
    d = date.fromisoformat(event_date)
    apply_by, docs_by = d + timedelta(1), d + timedelta(7)
    fmt = lambda x: f"{x.isoformat()}({WEEKDAY[x.weekday()]})"
    return {"발생일": fmt(d), "전산_신청_마감": fmt(apply_by), "증빙_제출_마감": fmt(docs_by),
            "오늘": today, "지금_신청_가능": today <= apply_by.isoformat()}


def calc_allowance(today: str, attended_days: int, training_days: int | None) -> dict:
    """출석률 80% 충족 여부와 장려금을 계산한다. 훈련일수가 없으면 일정표의 현재 단위기간 값을 쓴다."""
    source = "질문에 나온 값"
    if training_days is None:
        u = unit_of(today)
        s, e = UNITS[u - 1] if u else ("", "")
        training_days = sum(s <= d <= e for d in CLASS_DAYS)
        source = f"일정표의 {u}번째 단위기간 훈련일수"
        if attended_days > training_days:
            training_days, source = attended_days, "출석일수와 같다고 가정"
    if not 0 <= attended_days <= training_days or training_days == 0:
        return {"오류": "출석일수가 훈련일수보다 많거나 값이 올바르지 않음"}
    ok = attended_days * 100 >= training_days * 80
    paid = min(attended_days, 20)
    return {"훈련일수": training_days, "훈련일수_출처": source, "출석일수": attended_days,
            "출석률": f"{attended_days / training_days * 100:.0f}%", "80%_충족": ok, "지급_일수": paid if ok else 0,
            "지급액": f"{paid * 20000 if ok else 0:,}원", "전제": "고용형태가 지급 대상일 때"}


def search_schedule(today: str, keyword: str | None, start_date: str | None, end_date: str | None) -> dict:
    """일정표에서 날짜 범위와 검색어로 찾는다. 검색어가 없으면 범위 안의 수업 없는 평일도 알려 준다."""
    s, e = start_date or UNITS[0][0], end_date or UNITS[-1][1]
    key = (keyword or "").replace(" ", "").lower()
    hits = [r for r in SCHEDULE if s <= r["date"] <= e
            and key in (r["title"] + r["module"] + r["type"]).replace(" ", "").lower()]
    out = {"오늘": today, "범위": f"{s} ~ {e}", "건수": len(hits),
           "일정": [f"{r['date']} {r['title']} [{r['type'] or '행사'}]" for r in hits[:15]]}
    if len(hits) > 15:
        out["마지막_일정"] = f"{hits[-1]['date']} {hits[-1]['title']}"
    if not key:
        d, last, off = date.fromisoformat(max(s, UNITS[0][0])), date.fromisoformat(min(e, UNITS[-1][1])), []
        while d <= last:
            if d.weekday() < 5 and d.isoformat() not in CLASS_DAYS:
                off.append(f"{d.isoformat()}({WEEKDAY[d.weekday()]})")
            d += timedelta(1)
        out["교육_일정이_없는_평일"] = off
    return out


def _spec(fn, desc, props):
    return {"type": "function", "name": fn.__name__, "description": desc, "strict": True,
            "parameters": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


_time = {"type": ["string", "null"], "description": "24시간제 HH:MM. 언급이 없으면 null"}
_date = {"type": ["string", "null"], "description": "YYYY-MM-DD. 필요 없으면 null"}
TOOLS = {
    "judge_attendance": (judge_attendance, _spec(
        judge_attendance, "입실·퇴실 시각과 외출 시간으로 정상/지각/조퇴/외출/결석을 판정한다. 구체적인 시각이 나온 문의에는 반드시 쓴다.",
        {"check_in": _time, "check_out": _time, "outing_minutes": {"type": "integer", "description": "외출한 분. 없으면 0"}})),
    "leave_deadlines": (leave_deadlines, _spec(
        leave_deadlines, "공가 발생일의 전산 신청 마감일과 증빙 제출 마감일을 계산한다. 발생일을 알 수 있을 때만 쓴다.",
        {"event_date": {"type": "string", "description": "YYYY-MM-DD"}})),
    "calc_allowance": (calc_allowance, _spec(
        calc_allowance, "출석일수로 장려금과 80% 충족 여부를 계산한다. 출석일수가 나온 문의에는 반드시 쓰고, 나오지 않으면 쓰지 않는다.",
        {"attended_days": {"type": "integer"}, "training_days": {"type": ["integer", "null"], "description": "단위기간 훈련일수. 질문에 없으면 null"}})),
    "search_schedule": (search_schedule, _spec(
        search_schedule, "교육 일정을 찾는다. 날짜, 퀘스트, 발표, 쉬는 날을 묻는 문의에는 반드시 쓴다. '다음' 일정은 start_date를 오늘로 한다. 쉬는 날은 keyword 없이 범위로 찾는다.",
        {"keyword": {"type": ["string", "null"], "description": "예: Main Quest, Sub Quest, 해커톤, AIFFELthon, 발표, WRAP UP"}, "start_date": _date, "end_date": _date})),
}
