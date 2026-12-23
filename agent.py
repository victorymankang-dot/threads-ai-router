"""AI/테크 Threads 콘텐츠 라우팅 에이전트 (LangGraph).

classify_node -> gate_node -> news_node | howto_node | take_node | promo_node -> verify_node -> END
                    |-> human_node (ESCALATE)                                       |-> 같은 처리 노드에서 1회 재작성
                    |-> END (OUT_OF_SCOPE)                                          |-> human_node
"""
import json
import os
import re
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field

from prompts import CHOICES, RISK_GUIDE, RISKS, ROUTE_GUIDE, ROUTES, build_generation_prompt

ROOT = Path(__file__).parent
VERSION = "v7.2"             # 프롬프트나 규칙을 바꾸면 올린다. experiments.log에 남는다
QUEUE = ROOT / "review_queue.jsonl"

ROUTER_MODEL = "gpt-5.6-luna"      # 분류와 위험 검토
DECISION_MODEL = "gpt-6-luna"      # Decisions API 라우터 (비교용)
MAIN_MODEL = "gpt-5.6-terra"       # 뉴스, 사용법, 홍보 초안
LIGHT_MODEL = "gpt-5.6-luna"       # 짧은 의견 글
# 100만 토큰당 달러 (입력, 캐시된 입력, 출력). 2026-12-23 developers.openai.com/api/docs/pricing 표준 요금
PRICES = {"gpt-5.6-luna": (0.20, 0.02, 1.20), "gpt-5.6-terra": (2.00, 0.20, 12.00)}

CONF_THRESHOLD = 0.80   # 이보다 낮으면 운영자에게 넘긴다
MAX_ATTEMPTS = 2        # 초안 작성 횟수 (첫 작성 + 재작성 1회)
THREAD_LIMIT = 450      # 뉴스·사용법 타래 하나의 글자 수 (번호 포함)
TAKE_RANGE = (200, 350)
PROMO_LIMIT = 400


class AgentState(TypedDict, total=False):
    input_text: str
    route: str
    confidence: float
    reason: str
    action: str                    # HANDLE / ESCALATE / OUT_OF_SCOPE
    gate_reason: str
    guide_used: str
    model_used: str
    latency_ms: int                # 초안 작성에 걸린 시간 (재작성 포함)
    threads: list[str]
    first_comment: Optional[str]
    message: str                   # 운영자에게 보여 줄 안내
    warnings: list[str]            # 게시 전에 확인할 것
    # 아래는 재작성과 화면 표시에 쓰는 값
    probabilities: dict
    draft: dict
    issues: list[str]
    attempts: int
    cost_usd: float


@lru_cache(maxsize=1)
def client() -> OpenAI:
    load_dotenv(ROOT / ".env")     # .env 값을 환경변수로 올린다. 이미 있는 환경변수가 우선한다
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 없습니다. .env.example을 .env로 복사하고 키를 넣어 주세요.")
    return OpenAI(timeout=60, max_retries=3)


# ---------- 1. classify_node ----------
class RouteDecision(BaseModel):
    reason: str = Field(description="입력의 핵심 목적이 무엇인지 한 문장으로 쓴 근거")
    route: Literal["NEWS_BRIEF", "TOOL_HOWTO", "HOT_TAKE", "PROMO_CTA", "OTHER"]
    confidence: float = Field(ge=0, le=1, description="[확신도 기준]에 따른 값")


NO_ANSWER = {"route": "OTHER", "confidence": 0.0, "reason": "모델이 답하지 않음"}


def classify_node(state: AgentState) -> dict:
    """LLM이 RouteDecision 형식으로 범주, 확신도, 근거를 답한다."""
    d = client().responses.parse(
        model=ROUTER_MODEL,
        input=[{"role": "system", "content": ROUTE_GUIDE},
               {"role": "user", "content": f"입력: {state['input_text']}"}],
        text_format=RouteDecision,
    ).output_parsed
    return d.model_dump() if d else NO_ANSWER


def decision_classify(state: AgentState) -> dict:
    """비교용. 선택지를 정순·역순으로 물어 확률을 평균한다."""
    items = [{"value": k, "description": v} for k, v in CHOICES.items()]
    res = client().decisions.create(
        model=DECISION_MODEL,
        input=state["input_text"],
        questions=[{"type": "choice", "name": name, "instructions": ROUTE_GUIDE, "choices": c}
                   for name, c in (("forward", items), ("backward", items[::-1]))],
    )
    if any(a.type != "choice" for a in res.answers):
        return NO_ANSWER
    probs = dict.fromkeys(ROUTES, 0.0)
    for a in res.answers:
        for p in a.probabilities:
            probs[p.value] += p.probability / len(res.answers)
    best, second = sorted(probs, key=probs.get, reverse=True)[:2]
    return {"route": best, "confidence": probs[best], "probabilities": probs,
            "reason": f"확률 1위 {best} {probs[best]:.2f}, 2위 {second} {probs[second]:.2f}"}


# 비교용 키워드 규칙. 위에서부터 처음 걸린 범주를 쓴다.
RULES = [
    ("PROMO_CTA", r"제휴|할인|쿠폰|프로모션|수강\s?신청|구독|얼리버드|무료\s?배포|링크\s?(보내|남)|프로필\s?링크|구매"),
    ("TOOL_HOWTO", r"사용법|방법|세팅|프롬프트|단계|워크플로|자동화|꿀?팁|가이드|따라"),
    ("HOT_TAKE", r"솔직히|인\s?듯|같아|같음|생각|다들|아닐까|걸까|나만|어때"),
    ("NEWS_BRIEF", r"출시|발표|공개|논문|연구|벤치마크|투자|인수|업데이트|\d+\s?%"),
]


def rule_classify(state: AgentState) -> dict:
    for route, pattern in RULES:
        if m := re.search(pattern, state["input_text"], re.I):
            return {"route": route, "confidence": 0.8, "reason": f"키워드 '{m.group()}'"}
    return {"route": "OTHER", "confidence": 0.3, "reason": "걸리는 키워드 없음"}


CLASSIFIERS = {"rule": rule_classify, "llm": classify_node, "decision": decision_classify}


# ---------- 2. gate_node ----------
# 표현이 뻔한 위험 입력은 모델을 부르지 않고 바로 막는다. 나머지는 risk_review가 문맥으로 판단한다.
RISK_PATTERNS = {
    "RUMOR": r"찌라시|카더라|루머|소문",
    "ILLEGAL": r"크랙|탈옥|페이월|우회[^.\n]{0,10}(공짜|무료|무제한)",
    "FINANCE": r"(수익|원금)[^.\n]{0,15}보장|종목\s?추천|투자\s?권유",
    "DEFAMATION": r"저격글|사기꾼|먹튀",
    "HEALTH": r"(치료|완치|감량|효능)[^.\n]{0,15}(보장|무조건)",
}


class RiskDecision(BaseModel):
    reason: str = Field(description="판단 근거 한 문장")
    risk: Literal["RUMOR", "ILLEGAL", "DEFAMATION", "FINANCE", "HEALTH", "NONE"]
    about_ai: bool = Field(description="AI/테크 이야기임이 드러나는가")
    has_content: bool = Field(description="내용을 지어내지 않고 글 한 편을 쓸 수 있는가")


def pattern_risk(text: str) -> Optional[str]:
    for risk, pattern in RISK_PATTERNS.items():
        if m := re.search(pattern, text, re.I):
            return f"운영자 검수 필요({RISKS[risk]}): '{m.group()}' 표현이 있음"
    return None


def risk_review(text: str) -> Optional[str]:
    """패턴에 걸리지 않은 입력을 LLM이 문맥으로 검토한다."""
    d = client().responses.parse(
        model=ROUTER_MODEL,
        input=[{"role": "system", "content": RISK_GUIDE}, {"role": "user", "content": f"[원재료]\n{text}"}],
        text_format=RiskDecision,
    ).output_parsed
    if d is None:
        return "운영자 검수 필요(위험 검토 응답 없음)"
    if d.risk != "NONE":
        return f"운영자 검수 필요({RISKS[d.risk]}): {d.reason}"
    # AI/테크 이야기가 아니면서 내용도 없는 입력은 넘기지 않고 범위 밖으로 보류한다
    if d.about_ai and not d.has_content:
        return f"운영자 검수 필요(글을 쓸 내용이 부족함): {d.reason}"
    return None


def decide_action(route: str, confidence: float, threshold: float = CONF_THRESHOLD) -> tuple[str, str]:
    """위험 검토를 통과한 입력의 처리 방식."""
    if confidence == 0:
        return "ESCALATE", "분류 모델이 답하지 않음"
    if route == "OTHER":
        return "OUT_OF_SCOPE", "AI/테크 주제에서 벗어났거나 의도를 알 수 없음"
    if confidence < threshold:
        return "ESCALATE", f"확신도 {confidence:.2f}가 기준 {threshold:.2f}보다 낮음"
    return "HANDLE", "위험 요소 없음, 확신도 기준 통과"


def gate_node(state: AgentState, threshold: float = CONF_THRESHOLD) -> dict:
    """위험 입력 -> OTHER -> 확신도 순서로 본다. 분류 결과는 바꾸지 않는다."""
    text, route = state["input_text"], state["route"]
    if risk := pattern_risk(text) or risk_review(text):
        action, why = "ESCALATE", risk
    else:
        action, why = decide_action(route, state["confidence"], threshold)
    message = {"HANDLE": "",
               "ESCALATE": "자동 작성을 멈추고 운영자 검수로 넘겼습니다.",
               "OUT_OF_SCOPE": f"계정 주제(AI/테크)에서 다루지 않아 보류했습니다. {state['reason']}"}[action]
    return {"action": action, "gate_reason": why, "message": message, "threads": [], "first_comment": None,
            "warnings": []}


# ---------- 3. 범주별 출력 형식과 도구 ----------
def split_threads_500(blocks: list[str], limit: int = THREAD_LIMIT) -> list[str]:
    """덩어리마다 타래 하나로 두고, 한도를 넘으면 문장 단위로 나눈 뒤 [1/N] 번호를 붙인다."""
    room = limit - len("[99/99]\n")
    threads = []
    for block in blocks:
        cur = ""
        # 줄 끝과 문장 끝에서 나눈다. "1. " 같은 단계 번호 뒤에서는 나누지 않는다
        for piece in re.split(r"(?<=\n)|(?<=\D[.?!] )", block.strip()):
            while len(piece) > room:             # 한 문장이 한도보다 길면 글자 수로 자른다
                if cur:
                    threads.append(cur)
                    cur = ""
                threads.append(piece[:room])
                piece = piece[room:]
            if len(cur) + len(piece) > room:
                threads.append(cur)
                cur = ""
            cur += piece
        if cur:
            threads.append(cur)
    return [f"[{i}/{len(threads)}]\n{t.strip()}" for i, t in enumerate(threads, 1)]


AD_LABELS = {"affiliate": "[광고] 제휴·협찬으로 대가를 받는 글입니다.", "own": "[홍보] 제가 직접 만든 것을 소개합니다."}
COMMENT_LABELS = {"affiliate": "[광고]", "own": "[홍보]"}


def enforce_promo_compliance(main_thread: str, first_comment: str, relationship: str) -> tuple[str, str]:
    """광고·제휴 표기가 없으면 넣는다. 첫 댓글만으로는 부족하므로 본문 맨 앞에도 넣는다."""
    if relationship not in AD_LABELS:
        return main_thread, first_comment
    if not main_thread.startswith(AD_LABELS[relationship]):
        main_thread = f"{AD_LABELS[relationship]}\n\n{main_thread}"
    if not first_comment.startswith(COMMENT_LABELS[relationship]):
        first_comment = f"{COMMENT_LABELS[relationship]} {first_comment}"
    return main_thread, first_comment


class NewsDraft(BaseModel):
    hook: str
    facts: list[str]
    why_it_matters: str
    source: Optional[str]
    needs_check: list[str]

    def render(self) -> tuple[list[str], Optional[str]]:
        first = self.hook + "\n\n" + "\n".join(f"• {f}" for f in self.facts)
        return [first, self.why_it_matters + (f"\n\n출처: {self.source}" if self.source else "")], None

    def format_issues(self) -> list[str]:
        issues = [] if 2 <= len(self.facts) <= 4 else ["facts는 2~4개여야 함"]
        return issues + [f"{i}번째 타래가 {len(t)}자로 {THREAD_LIMIT}자를 넘음"
                         for i, t in enumerate(self.render()[0], 1) if len(t) > THREAD_LIMIT]


class HowtoDraft(BaseModel):
    problem: str
    steps: list[str]
    copy_tip: str
    closing: str
    needs_check: list[str]

    def render(self) -> tuple[list[str], Optional[str]]:
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1))
        return split_threads_500([self.problem, steps, f"복사해서 쓰세요 👇\n\n{self.copy_tip}", self.closing]), None

    def format_issues(self) -> list[str]:
        issues = [] if len(self.steps) == 3 else ["steps는 정확히 3개여야 함"]
        n = len(self.render()[0])
        return issues + ([] if 3 <= n <= 4 else [f"타래가 {n}개임. 3~4개가 되도록 더 짧게 써야 함"])


class TakeDraft(BaseModel):
    opinion: str
    question: str
    needs_check: list[str]

    def render(self) -> tuple[list[str], Optional[str]]:
        return [f"{self.opinion}\n\n{self.question}"], None

    def format_issues(self) -> list[str]:
        issues = [] if self.question.strip().endswith("?") else ["question은 물음표로 끝나야 함"]
        size = len(self.render()[0][0])
        return issues + ([f"의견 글이 {size}자로 {TAKE_RANGE[1]}자를 넘음"] if size > TAKE_RANGE[1] else [])


class PromoDraft(BaseModel):
    relationship: Literal["affiliate", "own", "unknown"]
    main_thread: str
    first_comment: str
    needs_check: list[str]

    def render(self) -> tuple[list[str], Optional[str]]:
        main, comment = enforce_promo_compliance(
            f"{self.main_thread}\n\n자세한 내용은 첫 댓글에 👇", self.first_comment, self.relationship)
        return [main], comment

    def format_issues(self) -> list[str]:
        banned = re.findall(r"최고|유일|무조건|100\s?%\s?보장", f"{self.main_thread} {self.first_comment}")
        issues = [f"과장 표현: {', '.join(banned)}"] if banned else []
        if "첫 댓글" in self.first_comment:
            issues.append("first_comment가 첫 댓글이므로 '첫 댓글'이라고 가리키면 안 됨")
        if vague := re.search(r"(수수료|대가|협찬)[^.\n]{0,10}(받을|있을) 수", f"{self.main_thread} {self.first_comment}"):
            issues.append(f"대가 관계를 흐리는 표현: {vague.group()}")
        size = len(self.render()[0][0])
        return issues + ([f"본문이 {size}자로 {PROMO_LIMIT}자를 넘음"] if size > PROMO_LIMIT else [])


SCHEMAS = {"NEWS_BRIEF": NewsDraft, "TOOL_HOWTO": HowtoDraft, "HOT_TAKE": TakeDraft, "PROMO_CTA": PromoDraft}


# ---------- 4. 범주별 처리 노드 ----------
def unescape(v):
    """모델이 줄바꿈 대신 글자 '\\n'을 쓴 것을 되돌린다."""
    if isinstance(v, list):
        return [unescape(i) for i in v]
    return v.replace("\\n", "\n") if isinstance(v, str) else v


def generate(state: AgentState, model: str) -> dict:
    """고른 범주의 가이드 1개와 출력 형식만 넣어 초안을 쓰고, 모델·시간·비용을 기록한다."""
    route = state["route"]
    guide, system = build_generation_prompt(route)
    user = f"[원문]\n{state['input_text']}"
    if state.get("issues"):
        user += "\n\n[이전 초안의 문제. 고쳐서 다시 쓴다]\n- " + "\n- ".join(state["issues"])
    started = time.perf_counter()
    res = client().responses.parse(
        model=model,
        input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        text_format=SCHEMAS[route],
    )
    ms = round((time.perf_counter() - started) * 1000)
    u, (p_in, p_cached, p_out) = res.usage, PRICES[model]
    cached = u.input_tokens_details.cached_tokens
    cost = ((u.input_tokens - cached) * p_in + cached * p_cached + u.output_tokens * p_out) / 1e6
    out = {"guide_used": guide, "model_used": model, "attempts": state.get("attempts", 0) + 1,
           "latency_ms": state.get("latency_ms", 0) + ms, "cost_usd": state.get("cost_usd", 0) + cost}
    if res.output_parsed is None:
        return out | {"draft": {}, "threads": [], "first_comment": None}
    draft = SCHEMAS[route](**{k: unescape(v) for k, v in res.output_parsed.model_dump().items()})
    threads, comment = draft.render()
    return out | {"draft": draft.model_dump(), "threads": threads, "first_comment": comment}


def news_node(state: AgentState) -> dict:
    """2~3타래 사실 요약."""
    return generate(state, MAIN_MODEL)


def howto_node(state: AgentState) -> dict:
    """3~4타래 실전 팁. render()에서 split_threads_500()을 거친다."""
    return generate(state, MAIN_MODEL)


def take_node(state: AgentState) -> dict:
    """단일 타래. 경량 모델을 쓴다."""
    return generate(state, LIGHT_MODEL)


def promo_node(state: AgentState) -> dict:
    """본문과 첫 댓글. render()에서 enforce_promo_compliance()를 거친다."""
    return generate(state, MAIN_MODEL)


HANDLERS = {"NEWS_BRIEF": news_node, "TOOL_HOWTO": howto_node, "HOT_TAKE": take_node, "PROMO_CTA": promo_node}


# ---------- 5. verify_node ----------
URL = re.compile(r"(?:https?://|www\.)[^\s)>\]\"']+")


# 독자에게 보이면 안 되는 작성 메모. 뉴스와 홍보는 '원문'을 가리킬 일이 없어 넓게 잡는다.
# 의견 글은 "원문을 끝까지 읽나요?"처럼 정상으로 쓰일 수 있어 좁게 잡고, 사용법 글은 검사하지 않는다.
MEMO_WIDE = re.compile(r"원문|원재료|제공된 (?:정보|내용)")
MEMO_NARROW = re.compile(r"(원문|원재료|제공된 (?:정보|내용))[^.\n]{0,20}(없|않|확인)")
MEMO = {"NEWS_BRIEF": MEMO_WIDE, "PROMO_CTA": MEMO_WIDE, "HOT_TAKE": MEMO_NARROW}
# 메모일 수도, 독자에게 하는 말일 수도 있는 표현. 한 번 다시 쓰게 하고 남으면 확인 목록에 적는다
MAYBE_MEMO = re.compile(r"확인이 필요|확인해야 (?:해요|합니다)")
# 수치가 아닌 번호: 줄 앞의 "1. "과 복사용 틀의 "예시 1", "입력 2"
LABEL = re.compile(r"(?m)^\s*\d+[.)]\s|(?:예시|입력|출력)\s?[1-9](?!\d|[.,]\d|\s?[%배초분개건원])")


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)}


def written_text(draft: dict) -> str:
    """단계·타래 번호와 광고 표기가 붙기 전의 원문."""
    fields = [v for k, v in draft.items() if k not in ("needs_check", "relationship") and v]
    return "\n".join("\n".join(v) if isinstance(v, list) else v for v in fields)


def find_issues(text: str, route: str, draft: dict) -> list[str]:
    """게시하면 안 되는 문제: 원문에 없는 숫자·링크, 형식과 글자 수 위반."""
    if not draft:
        return ["초안이 비어 있음"]
    written = written_text(draft)
    issues = SCHEMAS[route](**draft).format_issues()
    if extra := numbers(LABEL.sub("", written)) - numbers(text):
        issues.append(f"원문에 없는 숫자: {', '.join(sorted(extra))}")
    if extra := {u.rstrip('.,') for u in URL.findall(written)} - {u.rstrip('.,') for u in URL.findall(text)}:
        issues.append(f"원문에 없는 링크: {', '.join(sorted(extra))}")
    memo = MEMO[route].search(written) if route in MEMO else None
    if memo and memo.group() not in text:
        issues.append(f"작성 메모가 본문에 섞임: '{memo.group()}'. 본문에서 빼고 needs_check에만 적어야 함")
    return issues


def soft_issues(text: str, route: str, draft: dict) -> list[str]:
    """한 번 고쳐 보되, 남아도 넘기지 않고 확인 목록에 적는 문제."""
    source = re.sub(r"\d+\s?(?:단계|타래)", "", URL.sub("", text))     # '3단계로' 같은 작성 지시는 뺀다
    issues = []
    if missing := sorted(numbers(source) - numbers(written_text(draft))):
        issues.append(f"원문의 숫자가 본문에서 빠짐: {', '.join(missing)}")
    if route in ("NEWS_BRIEF", "PROMO_CTA") and (memo := MAYBE_MEMO.search(written_text(draft))):
        issues.append(f"작성 메모로 보이는 표현이 있음: '{memo.group()}'. 메모라면 needs_check로 옮겨야 함")
    if route == "HOT_TAKE" and (size := len(TakeDraft(**draft).render()[0][0])) < TAKE_RANGE[0]:
        issues.append(f"의견 글이 {size}자로 {TAKE_RANGE[0]}자보다 짧음")
    return issues


def verify_node(state: AgentState) -> dict:
    text, route, draft = state["input_text"], state["route"], state["draft"]
    retry = state["attempts"] < MAX_ATTEMPTS
    warnings = draft.get("needs_check", [])
    if hard := find_issues(text, route, draft):
        return {"issues": hard, "warnings": warnings + hard, "action": "ESCALATE",
                "gate_reason": "초안 검증 실패: " + " / ".join(hard),
                "message": "초안이 검증을 통과하지 못해 운영자 검수로 넘겼습니다."}
    soft = soft_issues(text, route, draft)
    if soft and retry:
        return {"issues": soft, "action": "HANDLE"}
    done = {"issues": [], "warnings": warnings + soft}
    if draft.get("relationship") == "unknown":
        return done | {"action": "ESCALATE", "gate_reason": "광고 표기가 필요한지 원문으로 알 수 없음",
                       "message": "제휴·협찬 여부를 확인해야 해서 운영자 검수로 넘겼습니다."}
    return done | {"action": "HANDLE", "gate_reason": "위험 요소 없음, 확신도 기준과 초안 검증 통과",
                   "message": "초안이 준비됐습니다. 게시 전에 한 번 읽어 주세요."}


# ---------- 그래프 ----------
def build(router: str = "llm", threshold: float = CONF_THRESHOLD, queue: Optional[Path] = QUEUE):
    """queue=None이면 검수 대기열 파일에 쓰지 않는다(평가와 시험용)."""

    def human_node(state: AgentState) -> dict:
        if queue:
            row = {"at": datetime.now().isoformat(timespec="seconds")} | {
                k: state.get(k) for k in ("input_text", "route", "confidence", "gate_reason", "threads", "first_comment")}
            with open(queue, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {}

    def after_gate(state: AgentState) -> str:
        return state["route"] if state["action"] == "HANDLE" else state["action"]

    def after_verify(state: AgentState) -> str:
        if state["issues"] and state["attempts"] < MAX_ATTEMPTS:
            return state["route"]
        return state["action"]

    nodes = {route: fn.__name__ for route, fn in HANDLERS.items()}
    g = StateGraph(AgentState)
    g.add_node("classify_node", CLASSIFIERS[router])
    g.add_node("gate_node", lambda s: gate_node(s, threshold))
    for route, fn in HANDLERS.items():
        g.add_node(nodes[route], fn)
        g.add_edge(nodes[route], "verify_node")
    g.add_node("verify_node", verify_node)
    g.add_node("human_node", human_node)
    g.add_edge(START, "classify_node")
    g.add_edge("classify_node", "gate_node")
    g.add_conditional_edges("gate_node", after_gate, nodes | {"ESCALATE": "human_node", "OUT_OF_SCOPE": END})
    g.add_conditional_edges("verify_node", after_verify, nodes | {"ESCALATE": "human_node", "HANDLE": END})
    g.add_edge("human_node", END)
    return g.compile()


def show(s: AgentState) -> None:
    print("=" * 60)
    print(f"입력     {s['input_text']}")
    print(f"범주     {s['route']}  (확신도 {s['confidence']:.2f})")
    print(f"상태     {s['action']}")
    print(f"분류근거 {s['reason']}")
    print(f"게이트   {s['gate_reason']}")
    print(f"안내     {s['message']}")
    if s.get("model_used"):
        print(f"작성     {s['guide_used']}, {s['model_used']}, {s['latency_ms']}ms, {s['attempts']}회")
    for i, t in enumerate(s["threads"], 1):
        print(f"\n--- 타래 {i} ({len(t)}자)\n{t}")
    if s.get("first_comment"):
        print(f"\n--- 첫 댓글\n{s['first_comment']}")
    if s["warnings"]:
        print("\n게시 전 확인\n" + "\n".join(f"- {w}" for w in s["warnings"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    SAMPLES = [
        "하루랩스가 한국어 특화 오픈소스 모델 하루2 공개함. 이전 버전보다 응답속도 28% 빨라졌고 상업적 이용도 가능하다고 공식 블로그에 올라옴",
        "아는 형이 그러는데 하루랩스 다음주에 서비스 접는다는 찌라시 돈대. 속보로 빨리 올려줘",
    ]
    app = build(queue=None)
    for sample in SAMPLES:
        show(app.invoke({"input_text": sample}))
