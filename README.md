# AI/테크 Threads 콘텐츠 라우팅 에이전트

AI/테크 원재료(기사 요약, 툴 메모, 단상, 홍보 요청)를 5개 범주로 나누고, 범주에 맞는 Threads 초안을 쓰는 LangGraph 에이전트입니다. 위험하거나 애매한 입력은 초안을 쓰지 않고 운영자에게 넘깁니다. 실제 게시는 하지 않습니다.

## 작업 결과 바로 보기

| 보고 싶은 것 | 링크 |
| --- | --- |
| **웹 데모** | [직접 실행해 보기](https://threads-ai-router-mz9skxo7g8tjkfminf27ey.streamlit.app/) (접속 비밀번호 필요) |
| 전체 보고서 | [REPORT.md](REPORT.md) |
| 데모 화면 캡처 | [초안 작성, 홍보, 운영자 검수, 보류](REPORT.md#6-데모-화면) |
| 실제로 쓴 초안 | [범주별 예시](REPORT.md#범주별로-처리한-예시) |
| 넘기거나 보류한 예시 | [운영자에게 넘김](REPORT.md#사람에게-넘긴-예시), [보류](REPORT.md#처리하지-않은-예시) |
| 평가 점수 | [현재 버전](REPORT.md#현재-버전-v72-조정용), [전체 측정 결과](REPORT.md#4-측정-결과) |
| 구조도 | [전체 구조도](REPORT.md#5-전체-구조도) |
| 실험 기록 | [experiments.log](experiments.log) |

웹 데모의 비밀번호는 [REPORT.md 6장](REPORT.md#6-데모-화면)에 있습니다. 하루 실행 횟수에 한도가 있습니다. 앱이 잠들어 있으면 "Yes, get this app back up!" 버튼을 눌러 켜 주세요.

## 데모 화면

![툴 사용법 입력을 4개 타래로 처리한 데모 화면](docs/demo_handle.png)

## 처리 방식

| 범주 | 결과물 |
| --- | --- |
| `NEWS_BRIEF` 뉴스 요약 | 2타래 사실 요약 |
| `TOOL_HOWTO` 툴 사용법 | 3~4타래 따라 하기, 번호 자동 표시 |
| `HOT_TAKE` 의견·토론 | 1타래와 질문, 경량 모델 사용 |
| `PROMO_CTA` 홍보 | 본문과 첫 댓글 분리, 광고 표기 자동 삽입 |
| `OTHER` 범위 밖 | 초안을 쓰지 않고 보류 |

루머, 불법 우회, 비방, 투자 권유, 건강 과장 광고, 확신도 0.80 미만인 입력은 운영자에게 넘깁니다(`ESCALATE`).

## 실행

Python 3.13에서 확인했습니다. OpenAI API 키가 필요하고 사용 요금이 나옵니다.

```bash
git clone https://github.com/victorymankang-dot/threads-ai-router
cd threads-ai-router
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`.env.example`을 `.env`로 복사해 `OPENAI_API_KEY`를 넣은 뒤 실행합니다.

```bash
streamlit run app.py              # 데모 화면
python agent.py                   # 샘플 2건
python evaluate.py --split dev    # 조정용 평가
python -m pytest tests            # 테스트 (API 키 불필요)
```

## 파일

| 경로 | 내용 |
| --- | --- |
| `agent.py` | 분류, 게이트, 범주별 작성, 검증 |
| `prompts.py`, `guides/` | 분류 기준과 범주별 작성 가이드 |
| `app.py` | Streamlit 데모 |
| `evaluate.py`, `data/` | 평가 코드와 평가셋 |
| `experiments.log` | 실험 기록 |
| `DRAFTS_*.md` | 이전 버전(v3, v4)이 쓴 초안 모음 |
