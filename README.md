# 3기 공지사항 문의 라우팅 에이전트

수강생 문의를 출결, 공가, 장려금, 교육과정으로 나눠 공지 근거로 답하고, 자동으로 답하면 안 되는 문의는 운영진에게 넘기는 LangGraph 에이전트입니다. 과제용 데모이며 공식 안내가 아닙니다.

![자동 답변 화면](docs/demo-answer.jpg)

설계, 평가 결과, 한계는 [REPORT.md](REPORT.md)에 있습니다.

## 준비물

- Git
- [uv](https://docs.astral.sh/uv/)
- 본인의 OpenAI API 키 (사용료는 키 주인에게 청구됩니다)

## 설치와 실행 (Windows PowerShell)

```powershell
git clone https://github.com/jsseo0420/my-routing-agent.git
cd my-routing-agent
uv venv .venv
uv pip install -r requirements.txt --python .venv/Scripts/python.exe
Copy-Item .env.example .env
notepad .env
```

메모장에서 `OPENAI_API_KEY=` 뒤에 키를 넣고 저장한 다음 실행합니다.

```powershell
.venv/Scripts/streamlit run app.py
```

Mac과 Linux에서는 `.venv/Scripts/python.exe`를 `.venv/bin/python`으로, `.venv/Scripts/`를 `.venv/bin/`으로 바꾸고, `.env`는 `cp .env.example .env`로 만들어 텍스트 편집기로 엽니다.

## 다른 실행 방법

```powershell
# 터미널에서 한 건 물어보기
.venv/Scripts/python agent.py "10시 15분에 들어왔으면 지각인가요?"

# API 호출 없이 안전 경로 테스트
.venv/Scripts/python test_offline.py

# 채점 (API 사용료가 듭니다)
.venv/Scripts/python evaluate.py route --split dev
.venv/Scripts/python evaluate.py answer --split dev
```

## 주의

- `.env`는 올리지 마세요. `.gitignore`에 들어 있습니다.
- 운영진에게 넘어간 문의는 `data/human_queue.jsonl`에 저장되고 데모 화면에 그대로 보입니다. 여러 사람이 접속하는 곳에 배포하려면 이 목록을 먼저 숨기세요.
- 공지 내용은 2026년 12월에 정리한 것입니다. 실제 신청이나 출결은 최신 공지와 운영진 안내를 확인하세요.
