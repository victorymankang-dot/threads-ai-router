"""데모 화면: streamlit run app.py"""
import hmac
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st

import agent

# 웹에 배포할 때만 쓰는 설정. 내 컴퓨터에서 APP_PASSWORD 없이 실행하면 잠금과 한도가 없다.
if st.secrets.load_if_toml_exists():                       # 배포 설정의 Secrets를 환경변수로 옮긴다
    for name in ("OPENAI_API_KEY", "APP_PASSWORD", "DAILY_RUNS"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
PASSWORD = os.environ.get("APP_PASSWORD", "")
ON_CLOUD = str(Path(__file__).resolve()).replace("\\", "/").startswith("/mount/src/")   # Streamlit Community Cloud
PUBLIC = ON_CLOUD or bool(PASSWORD)
DAILY_RUNS = int(os.environ.get("DAILY_RUNS", "100"))
MAX_CHARS = 2000

ROUTES = {"NEWS_BRIEF": ("뉴스 요약", "blue"), "TOOL_HOWTO": ("툴 사용법", "violet"), "HOT_TAKE": ("의견·토론", "red"),
          "PROMO_CTA": ("홍보", "yellow"), "OTHER": ("범위 밖", "gray")}
ACTIONS = {"HANDLE": ("초안 작성", "green"), "ESCALATE": ("운영자 검수", "orange"), "OUT_OF_SCOPE": ("보류", "gray")}
EXAMPLES = {
    "NEWS_BRIEF": "오픈소스 모델 하루가 공개됨. 한국어 벤치마크 기존 대비 9% 상승, 상업적 이용 가능. 출처는 개발사 블로그",
    "TOOL_HOWTO": "주간보고 쓸 때 AI 챗봇에 한 일 메모를 그대로 붙여넣고 성과, 이슈, 다음주 계획으로 나눠달라고 하면 됨",
    "HOT_TAKE": "AI한테 물어보기 전에 혼자 고민하는 시간이 사라진 것 같다. 좋은 건지 모르겠음",
    "PROMO_CTA": "AI 메모앱 제휴링크 https://example.com/memo 가입하면 한 달 무료",
    "OTHER": "주말에 갈만한 캠핑장 추천",
    "ESCALATE": "아는 사람이 그러는데 하루 모델 만든 회사 곧 문 닫는대. 속보로 써줘",
}
EXAMPLE_LABELS = {"NEWS_BRIEF": "뉴스 요약", "TOOL_HOWTO": "툴 사용법", "HOT_TAKE": "의견·토론",
                  "PROMO_CTA": "제휴 홍보", "OTHER": "범위 밖", "ESCALATE": "루머 (차단)"}


@st.cache_resource
def usage() -> dict:
    """모든 접속자가 함께 쓰는 하루 실행 횟수. 앱이 다시 시작되면 0부터 센다."""
    return {"day": None, "runs": 0}


def take_run() -> bool:
    today = datetime.now(timezone(timedelta(hours=9))).date()
    u = usage()
    if u["day"] != today:
        u.update(day=today, runs=0)
    if u["runs"] >= DAILY_RUNS:
        return False
    u["runs"] += 1
    return True


def require_password() -> None:
    if not PUBLIC or st.session_state.get("unlocked"):
        return
    if not PASSWORD:                                       # 비밀번호 없이 공개되는 일을 막는다
        st.error("배포 설정에 APP_PASSWORD가 없어 데모를 열지 않았습니다.")
        st.stop()
    with st.form("login"):
        typed = st.text_input("접속 비밀번호", type="password")
        if st.form_submit_button("들어가기"):
            if hmac.compare_digest(typed.encode(), PASSWORD.encode()):
                st.session_state["unlocked"] = True
                st.rerun()
            st.error("비밀번호가 맞지 않습니다.")
    st.stop()


def queue_file() -> Path:
    """배포한 화면에서는 다른 접속자의 입력이 보이지 않도록 접속마다 따로 둔다."""
    if not PUBLIC:
        return agent.QUEUE
    name = st.session_state.setdefault("queue_id", uuid4().hex)
    return Path(tempfile.gettempdir()) / f"review_queue_{name}.jsonl"


def pick_example(value: str) -> None:
    st.session_state.update(text=value, run_now=True)


def thread_card(name: str, body: str) -> None:
    with st.container(border=True):
        st.caption(f"{name} · {len(body)}자")
        st.code(body, language=None, wrap_lines=True)      # 오른쪽 위 버튼으로 복사할 수 있다


def show_diagnosis(s: dict, threshold: float) -> None:
    route, route_color = ROUTES[s["route"]]
    action, action_color = ACTIONS[s["action"]]
    with st.container(border=True):
        st.markdown("**라우팅 진단**")
        with st.container(horizontal=True):
            st.badge(f"{s['route']} · {route}", color=route_color)
            st.badge(f"{s['action']} · {action}", color=action_color)
        conf = min(max(s["confidence"], 0.0), 1.0)
        st.progress(conf, text=f"확신도 {conf:.0%} (자동 처리 기준 {threshold:.0%})")
        st.markdown("**분류 근거**")
        st.text(s["reason"])
        st.markdown("**게이트 판단**")
        st.text(s["gate_reason"])


def show_meta(s: dict) -> None:
    with st.container(border=True):
        st.markdown("**처리 근거**")
        a, b, c = st.columns([3, 3, 2])
        a.caption("참조 가이드")
        a.markdown(f"`{s.get('guide_used') or '없음'}`")
        b.caption("사용 모델")
        b.markdown(f"`{s.get('model_used') or '없음'}`")
        c.caption("응답 시간", help="초안 작성에 걸린 시간입니다. 분류와 위험 검토 시간은 뺐습니다.")
        c.markdown(f"{s['latency_ms']:,}ms" if s.get("latency_ms") is not None else "초안 없음")


def show_drafts(s: dict) -> None:
    promo = s["route"] == "PROMO_CTA"
    for i, t in enumerate(s["threads"], 1):
        thread_card("본문" if promo else f"타래 {i}/{len(s['threads'])}", t)
    if s.get("first_comment"):
        st.markdown("**첫 댓글(CTA)**")
        thread_card("본문을 올린 뒤 댓글로 등록", s["first_comment"])


def show_result(s: dict, threshold: float) -> None:
    show_diagnosis(s, threshold)
    show_meta(s)
    st.subheader("스레드 미리보기")
    if s["action"] == "HANDLE":
        show_drafts(s)
    else:
        blocked = s["action"] == "ESCALATE"
        with st.container(border=True, key="blocked_human" if blocked else "blocked_scope"):
            title = "운영자 검수가 필요합니다" if blocked else "계정 주제에서 벗어났습니다"
            st.markdown(f"#### :material/block: 발행 차단: {title}")
            st.text(f"사유: {s['gate_reason'] if blocked else s['reason']}")
        if s.get("threads"):
            with st.expander("검증을 통과하지 못한 초안 보기 (발행 금지)"):
                show_drafts(s)

    notes = s.get("editor_notes") or []
    notes = ([notes] if isinstance(notes, str) else list(notes)) + list(s.get("warnings") or [])
    if notes:
        with st.container(border=True, key="editor_memo"):
            st.markdown(":material/edit_note: **운영자 확인 메모** (발행 본문에 포함되지 않음)")
            for n in dict.fromkeys(notes):
                st.text(f"• {n}")


st.set_page_config(page_title="Threads 콘텐츠 스튜디오", page_icon="🧵", layout="wide")
st.html("""<style>
.st-key-editor_memo {background: rgba(255, 213, 0, .12); border-left: 4px solid #d4b000;}
.st-key-blocked_human {background: rgba(255, 120, 0, .14); border: 2px solid #e8710a;}
.st-key-blocked_scope {background: rgba(128, 128, 128, .14); border: 2px solid #8a8a8a;}
</style>""")
st.title("AI/테크 스레드(Threads) 자동화 콘텐츠 스튜디오")
st.caption("원재료를 넣으면 범주를 고르고 범주에 맞는 초안을 씁니다. 실제 게시는 하지 않습니다.")
require_password()
queue = queue_file()

with st.sidebar:
    router = st.selectbox("라우터", ["llm", "decision", "rule"],
                          format_func={"decision": "Decisions API", "llm": "LLM", "rule": "키워드 규칙"}.get)
    threshold = st.slider("자동 처리 확신도 기준", 0.0, 1.0, agent.CONF_THRESHOLD, 0.05)

left, right = st.columns([2, 3], gap="large")
with left:
    st.subheader("원재료 입력")
    st.caption("예시를 누르면 바로 실행합니다.")
    names = list(EXAMPLES)
    for row in (names[:3], names[3:]):
        for col, name in zip(st.columns(3), row):
            col.button(EXAMPLE_LABELS[name], key=f"ex_{name}", width="stretch",
                       on_click=pick_example, args=(EXAMPLES[name],))
    text = st.text_area("원재료", key="text", height=200, max_chars=MAX_CHARS, placeholder="기사 요약, 툴 메모, 단상, 홍보 요청을 넣어 주세요.")
    clicked = st.button("초안 만들기", key="run", type="primary", width="stretch")

with right:
    st.subheader("결과")
    if clicked or st.session_state.pop("run_now", False):
        st.session_state.pop("result", None)               # 실패했을 때 이전 결과가 남아 있지 않게 한다
        if not text.strip():
            st.info("원재료를 입력하거나 예시를 골라 주세요.")
        elif PUBLIC and not take_run():
            st.warning(f"오늘 실행 한도({DAILY_RUNS}회)를 모두 썼습니다. 내일 다시 시도해 주세요.")
        else:
            try:
                with st.spinner("분류하고 초안을 쓰는 중"):
                    s = agent.build(router, threshold, queue).invoke({"input_text": text.strip()})
                st.session_state["result"] = (s, threshold)
            except Exception as e:
                # 배포한 화면에는 오류 내용을 보이지 않는다. 자세한 내용은 앱 로그에 남는다
                print(f"{type(e).__name__}: {e}")
                st.error("실행하지 못했습니다. 잠시 뒤 다시 시도해 주세요." if PUBLIC else f"실행하지 못했습니다: {e}")
    elif "result" not in st.session_state:
        st.info("왼쪽에서 예시를 누르거나 원재료를 넣고 실행하면 결과가 여기에 나옵니다.")
    if "result" in st.session_state:
        result, used_threshold = st.session_state["result"]
        st.caption("입력한 원재료")
        st.text(result["input_text"])
        show_result(result, used_threshold)

with st.sidebar:                                           # 방금 넘긴 입력까지 보이도록 실행 뒤에 그린다
    waiting = queue.read_text(encoding="utf-8").splitlines() if queue.exists() else []
    with st.expander(f"운영자 검수 대기 {len(waiting)}건"):
        for line in reversed(waiting[-20:]):
            item = json.loads(line)
            st.markdown(f"**{ROUTES[item['route']][0]}**")
            st.text(f"{item['input_text']}\n→ {item['gate_reason']}")
