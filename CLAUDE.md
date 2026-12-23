# AI/테크 스레드(Threads) 자동화 라우팅 에이전트 지침

## 1. 프로젝트 목표
- AI/테크 원재료 입력을 5개 범주(`NEWS_BRIEF`, `TOOL_HOWTO`, `HOT_TAKE`, `PROMO_CTA`, `OTHER`)로 분류하고, 범주마다 다른 가이드·출력 구조·도구로 스레드 게시물 초안을 생성한다.
- 리스크가 있거나 애매한 입력은 자동 생성을 차단하고 운영자 검수(`ESCALATE`)로 넘긴다.

## 2. 절대 금지 규칙 (데이터 누수 및 보안)
- `data/evalset.csv`의 `split == "holdout"` 행은 **절대 읽거나 출력하지 마라.**
- 프롬프트 수정, Few-shot 추가, 규칙 튜닝은 오직 `split == "dev"` 결과와 오답 분석만 사용한다.
- `holdout` 평가는 사용자가 명시적으로 "holdout 최종 평가 실행해"라고 지시할 때만 1회 실행한다.
- API 키는 반드시 환경변수(`OPENAI_API_KEY`)로만 읽으며, 코드·로그·`REPORT.md`에 절대 남기지 않는다.

## 3. 범주별 차별 처리 규칙 (agent.py)
- 반드시 선택된 범주의 `guides/<route>.md` 파일만 프롬프트에 주입한다(전체 가이드 일괄 주입 금지).
- `NEWS_BRIEF`: 2~3타래 객관적 팩트 요약. 입력에 없는 수치·날짜 날조 금지.
- `TOOL_HOWTO`: 3~4타래 실전 팁 + `split_threads_500()` 도구로 타래당 450자 이내 분할 및 번호 매기기.
- `HOT_TAKE`: 단일 1타래(350자 이하), 대화체 + 질문형 마무리. 경량 모델 사용으로 비용·속도 기록.
- `PROMO_CTA`: 본문 1타래 + 첫 댓글용 CTA 분리 생성 + 공정위 광고/제휴 표기 문구 자동 검증.
- `OTHER`: 생성 파이프라인 진입 차단(`OUT_OF_SCOPE`) 및 보류 사유 반환.

## 4. 안전 게이트 (gate 노드)
- 분류 노드와 넘기기(gate) 노드를 반드시 분리한다.
- 즉시 `ESCALATE` 조건: 미확인 루머/찌라시, 투자·수익 보장 권유, 저작권·탈옥/불법 우회, 특정 인물·기업 비방.
- 라우터 확신도가 임계값(`CONF_THRESHOLD`, 기본 0.80) 미만이면 `ESCALATE`로 분기한다.

## 5. 평가 및 데모 기준 (evaluate.py, app.py)
- `evaluate.py`: `--split [dev|holdout]` 옵션을 지원하며, 분류 정확도·Macro F1·혼동 행렬·오답 목록을 출력한다.
- 생성 결과 채점: `evalset.csv`의 `must_include`와 `must_not_include` 기준으로 결과를 채점하고, LLM 채점기 사용 시 모범 답안 통과 여부를 먼저 검증한다.
- `app.py` (Streamlit): 입력창 + 범주별/위험소재 예시 버튼 제공. 결과 화면에 **선택된 범주, 확신도, 처리 상태(HANDLE/ESCALATE/OUT_OF_SCOPE), 판단 근거, 참조 가이드명, 최종 스레드 미리보기**를 함께 표시한다.
