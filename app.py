"""데모 화면.  실행: streamlit run app.py"""
import json

import streamlit as st

import agent
from routers import FLAGS, ROUTES

NAMES = {"ATTENDANCE": "출결", "LEAVE": "공가·휴가", "ALLOWANCE": "장려금·고용형태", "COURSE": "과정·학습도구", "OTHER": "범위 밖·불분명"}
FIELDS = {"verdict": "출결 판정", "caution": "주의", "recognized_days": "인정 일수", "documents": "제출 서류", "deadlines": "기한",
          "calculation": "계산", "must_report": "훈련기관에 알려야 하나요", "dates": "관련 일정", "steps": "할 일"}
EXAMPLES = ["11시에 와서 2시에 가면 출석 인정되나요", "어제 아파서 못 나왔는데 오늘 신청해도 되나요?", "이번 단위기간에 18일 나왔으면 얼마 받아요?",
            "다음 메인퀘스트 언제예요?", "제 출석률 지금 몇 퍼센트예요?", "근처 맛집 추천해 주세요"]

st.set_page_config(page_title="수강생 문의 도우미", page_icon="🎓")
st.title("수강생 문의 도우미")
st.caption("AI 에이전트 3기 공지를 근거로 답합니다. 개인 기록이나 애매한 문의는 운영진에게 넘깁니다. 이름·연락처는 적지 마세요.")

with st.sidebar:
    router = st.selectbox("라우터", ["llm", "decision", "rule"], format_func={"llm": "LLM (기본)", "decision": "Decisions API", "rule": "키워드 규칙"}.get)
    st.caption(f"확신도 기준 {agent.CONF_MIN[router]}. 이보다 낮으면 운영진에게 넘깁니다.")
    st.subheader("운영진 대기열")
    rows = [json.loads(x) for x in agent.QUEUE.read_text("utf-8").splitlines()] if agent.QUEUE.exists() else []
    queue_box = st.container()

st.write("예시 문의")
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 2].button(ex, key=f"ex{i}", width="stretch"):
        st.session_state.q = ex
        st.session_state.run = True
with st.form("ask"):
    q = st.text_input("문의", key="q", max_chars=500, placeholder="예: 10시 15분에 들어왔으면 지각인가요?")
    go = st.form_submit_button("물어보기", type="primary")

if (go or st.session_state.pop("run", False)) and q.strip():
    with st.spinner("문의를 분류하고 규정을 확인하는 중입니다"):
        s = agent.ask(q, router=router)
    act, r = s["action"], s["result"]
    if act == "HUMAN":
        st.warning(f"**운영진에게 넘김** · {s['handoff_reason']}\n\n{r['answer']}")
        rows.append({"question": s["question"], "why": s["handoff_reason"]})
    elif act == "OUT_OF_SCOPE":
        st.info(f"**안내 범위 밖**\n\n{r['answer']}")
    else:
        st.success(f"**자동 답변**\n\n{r['answer']}")
        for k, label in FIELDS.items():
            v = r.get(k)
            if k in r and v not in ("", [], None, "해당 없음"):
                if isinstance(v, list):
                    st.markdown(f"**{label}**\n" + "\n".join(f"- {x}" for x in v))
                else:
                    st.markdown(f"**{label}**: {('예' if v else '아니요') if isinstance(v, bool) else v}")
    a, b, c = st.columns(3)
    a.metric("고른 범주", NAMES[s["route"]])
    b.metric("확신도", f"{s['confidence']:.2f}")
    c.metric("운영진에게 넘겼나요", "예" if act == "HUMAN" else "아니요")
    with st.expander("판단 근거 보기", expanded=True):
        st.markdown(f"**분류 이유**: {s['reason']}")
        if act == "HANDLE":
            st.markdown(f"**읽은 규정**: `{s['source']}` · 근거 조항 {', '.join(r['sections']) or '없음(도구 결과로 답변)'}")
            st.markdown("**숫자 검증**: 답변의 숫자가 모두 규정·도구 결과·질문에 있음" + (" (한 번 다시 작성)" if s["tries"] > 1 else ""))
        for t in s.get("tool_log", []):
            st.markdown(f"**도구** `{t['tool']}`")
            st.json({"입력": t["args"], "결과": t["output"]}, expanded=False)
        on = [f"{agent.FLAG_TEXT[k]} {s['flags'][k]:.0%}" for k in FLAGS if s["flags"][k] >= 0.2]
        st.markdown(f"**넘기기 신호**: {', '.join(on) or '없음'}")
        if s["probs"]:
            st.bar_chart({NAMES[k]: v for k, v in s["probs"].items()}, horizontal=True)

with queue_box:
    st.caption(f"{len(rows)}건" if rows else "넘어온 문의가 없습니다.")
    for x in rows[-5:][::-1]:
        st.markdown(f"- {x['question']}  \n  :orange[{x['why']}]")
