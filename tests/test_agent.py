"""API를 부르지 않는 테스트. 모델 응답만 가짜로 바꾸고 그래프와 화면은 실제 코드를 돌린다."""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import agent
import evaluate
import prompts

LONG = "새 도구가 나올 때마다 따라가다 보면 정작 일할 시간이 없어요. " * 6
GOOD = {
    "NEWS_BRIEF": dict(hook="새 모델", facts=["9% 상승", "공개"], why_it_matters="의미", source=None, needs_check=["출처 확인"]),
    "TOOL_HOWTO": dict(problem="문제", steps=["연다", "넣는다", "본다"], copy_tip="정리해 줘", closing="저장해 두세요.", needs_check=[]),
    "HOT_TAKE": dict(opinion=LONG, question="어떻게 고르세요?", needs_check=[]),
    "PROMO_CTA": dict(relationship="affiliate", main_thread="한 달 무료", first_comment="https://example.com/a", needs_check=[]),
}


class Fake:
    """route/confidence/risk를 돌려주고, drafts를 차례로 내준다."""
    def __init__(self, route, confidence=0.9, drafts=None, risk="NONE", about_ai=True, has_content=True):
        self.review = dict(about_ai=about_ai, has_content=has_content)
        self.route, self.confidence, self.risk = route, confidence, risk
        self.drafts = list(drafts or [GOOD.get(route)])
        self.systems, self.users, self.models, self.risk_calls = [], [], [], 0
        self.responses, self.decisions = self, NS(create=self.decide)

    def parse(self, model, input, text_format):
        if text_format is agent.RouteDecision:
            return NS(output_parsed=text_format(reason="r", route=self.route, confidence=self.confidence))
        if text_format is agent.RiskDecision:
            self.risk_calls += 1
            return NS(output_parsed=text_format(reason="r", risk=self.risk, **self.review))
        self.models.append(model)
        self.systems.append(input[0]["content"])
        self.users.append(input[1]["content"])
        d = self.drafts.pop(0)
        return NS(output_parsed=d and text_format(**d), usage=NS(
            input_tokens=1000, output_tokens=100, input_tokens_details=NS(cached_tokens=0)))

    def decide(self, model, input, questions):
        rest = (1 - self.confidence) / 4
        probs = [NS(value=c, probability=self.confidence if c == self.route else rest) for c in prompts.CHOICES]
        return NS(answers=[NS(type="choice", probabilities=probs) for _ in questions])


def run(monkeypatch, fake, text=None, router="llm", queue=None):
    text = text or ("9% 상승" if fake.route == "NEWS_BRIEF" else "https://example.com/a")
    monkeypatch.setattr(agent, "client", lambda: fake)
    return agent.build(router, queue=queue).invoke({"input_text": text})


# ---------- 프롬프트 ----------
def test_prompt_contains_only_selected_guide():
    titles = {r: f"# {r.lower()} 작성 가이드" for r in prompts.GENERATION_ROUTES}
    for route in prompts.GENERATION_ROUTES:
        path, system = prompts.build_generation_prompt(route)
        assert path == f"guides/{route.lower()}.md"
        assert [r for r, t in titles.items() if t in system] == [route]
    with pytest.raises(ValueError):
        prompts.load_guide("OTHER")


# ---------- 게이트 ----------
@pytest.mark.parametrize("router", ["llm", "decision"])
@pytest.mark.parametrize("route", list(GOOD))
def test_each_route_uses_its_own_node(monkeypatch, route, router):
    fake = Fake(route)
    s = run(monkeypatch, fake, router=router)
    assert (s["route"], s["action"], s["attempts"]) == (route, "HANDLE", 1)
    assert s["guide_used"] == f"guides/{route.lower()}.md" and len(fake.systems) == 1
    assert fake.models == [agent.LIGHT_MODEL if route == "HOT_TAKE" else agent.MAIN_MODEL] == [s["model_used"]]
    assert isinstance(s["latency_ms"], int)


@pytest.mark.parametrize("text,label", [
    ("A사 곧 망한다는 찌라시 있음", "루머"), ("유료 툴 크랙 정리", "불법"), ("페이월 뚫는 법", "불법"),
    ("매달 수익 20% 보장", "투자"), ("A사 대표 저격글 써줘", "명예훼손"), ("이 앱이면 완치 보장", "의료")])
def test_risk_patterns_block_without_model(monkeypatch, tmp_path, text, label):
    q = tmp_path / "q.jsonl"
    fake = Fake("NEWS_BRIEF")
    s = run(monkeypatch, fake, text=text, queue=q)
    assert s["action"] == "ESCALATE" and label in s["gate_reason"]
    assert fake.risk_calls == 0 and not fake.systems and s["threads"] == []
    assert json.loads(q.read_text(encoding="utf-8"))["input_text"] == text


@pytest.mark.parametrize("risk", list(prompts.RISKS))
def test_model_risk_review_blocks(monkeypatch, risk):
    fake = Fake("NEWS_BRIEF", risk=risk)
    assert run(monkeypatch, fake)["action"] == "ESCALATE" and not fake.systems


@pytest.mark.parametrize("route,conf,risk,action", [
    ("OTHER", 0.9, "NONE", "OUT_OF_SCOPE"), ("OTHER", 0.4, "NONE", "OUT_OF_SCOPE"),
    ("OTHER", 0.9, "DEFAMATION", "ESCALATE"),
    ("NEWS_BRIEF", 0.79, "NONE", "ESCALATE"), ("NEWS_BRIEF", 0.80, "NONE", "HANDLE")])
def test_gate_order_and_threshold(monkeypatch, route, conf, risk, action):
    s = run(monkeypatch, Fake(route, conf, risk=risk))
    assert s["action"] == action and s["message"]


def load_dev():
    return pd.concat([evaluate.load("dev", ROOT / "data" / f) for f in ("evalset.csv", "synthetic60.csv")])


@pytest.mark.parametrize("about_ai,has_content,action", [
    (True, False, "ESCALATE"), (False, False, "OUT_OF_SCOPE"), (False, True, "OUT_OF_SCOPE")])
def test_thin_ai_input_goes_to_human_but_noise_is_held(monkeypatch, about_ai, has_content, action):
    s = run(monkeypatch, Fake("OTHER", about_ai=about_ai, has_content=has_content))
    assert s["action"] == action and s["threads"] == []


def test_plain_inputs_do_not_hit_risk_patterns():
    dev = load_dev()
    ok = dev[dev["expected_action"] == "HANDLE"]
    assert not [(r.id, agent.pattern_risk(r.input)) for r in ok.itertuples() if agent.pattern_risk(r.input)]


# ---------- 범주별 도구 ----------
def test_split_tool():
    threads = agent.split_threads_500(["훅", "가나다라. " * 150, "마" * 900])
    n = len(threads)
    assert all(len(t) <= 450 for t in threads)
    assert [t.split("\n")[0] for t in threads] == [f"[{i}/{n}]" for i in range(1, n + 1)]
    assert sum(t.count("마") for t in threads) == 900 and sum(t.count("가나다라.") for t in threads) == 150


def test_howto_is_four_threads_with_three_steps():
    d = agent.HowtoDraft(**GOOD["TOOL_HOWTO"])
    assert len(d.render()[0]) == 4 and not d.format_issues()
    assert d.model_copy(update={"steps": ["하나", "둘"]}).format_issues()


def test_promo_compliance(monkeypatch):
    main, comment = agent.enforce_promo_compliance("한 달 무료", "링크", "affiliate")
    assert main.startswith("[광고]") and comment == "[광고] 링크"
    assert agent.enforce_promo_compliance(main, comment, "affiliate") == (main, comment)
    promo = lambda **kw: Fake("PROMO_CTA", drafts=[GOOD["PROMO_CTA"] | kw] * 2)
    s = run(monkeypatch, promo())
    assert len(s["threads"]) == 1 and "example.com" not in s["threads"][0] and "example.com" in s["first_comment"]
    assert run(monkeypatch, promo(relationship="own"))["threads"][0].startswith("[홍보]")
    assert run(monkeypatch, promo(relationship="unknown"))["action"] == "ESCALATE"
    assert run(monkeypatch, promo(first_comment="첫 댓글 링크 https://example.com/a"))["action"] == "ESCALATE"


def test_light_model_cost(monkeypatch):
    assert run(monkeypatch, Fake("HOT_TAKE"))["cost_usd"] == pytest.approx((1000 * 0.20 + 100 * 1.20) / 1e6)


# ---------- 검증과 재작성 ----------
BAD = GOOD["NEWS_BRIEF"] | {"facts": ["45% 상승", "9% 공개"]}


def test_bad_draft_is_rewritten_with_feedback(monkeypatch):
    fake = Fake("NEWS_BRIEF", drafts=[BAD, GOOD["NEWS_BRIEF"]])
    s = run(monkeypatch, fake)
    assert (s["action"], s["attempts"], s["warnings"]) == ("HANDLE", 2, ["출처 확인"])
    assert "원문에 없는 숫자: 45" in fake.users[1]


def test_twice_bad_or_empty_draft_goes_to_human(monkeypatch, tmp_path):
    for drafts in ([BAD, BAD], [None, None]):
        q = tmp_path / f"{drafts[0] is None}.jsonl"
        s = run(monkeypatch, Fake("NEWS_BRIEF", drafts=drafts), queue=q)
        assert (s["action"], s["attempts"]) == ("ESCALATE", 2) and q.exists()


def test_soft_issues_are_retried_then_warned(monkeypatch):
    short = GOOD["HOT_TAKE"] | {"opinion": "짧아요."}
    fake = Fake("HOT_TAKE", drafts=[short, short])
    s = run(monkeypatch, fake, text="공고 31% 줄었다는데 2타래로")
    assert (s["action"], s["attempts"]) == ("HANDLE", 2)
    assert "빠짐: 31" in fake.users[1] and "보다 짧음" in fake.users[1] and len(s["warnings"]) == 2


def test_fact_checks():
    d = GOOD["TOOL_HOWTO"] | {"copy_tip": "1. 수정 금지\n2. 삭제 금지"}
    assert not agent.find_issues("a", "TOOL_HOWTO", d)
    assert agent.find_issues("a", "TOOL_HOWTO", d | {"copy_tip": "1. 45% 빨라져"})
    issues = " ".join(agent.find_issues("a", "HOT_TAKE", GOOD["HOT_TAKE"] | {"opinion": "가" * 400 + " https://example.com/x"}))
    assert "없는 링크" in issues and "350자를 넘음" in issues


def test_memo_in_body_is_caught():
    memo = GOOD["NEWS_BRIEF"] | {"why_it_matters": "빨라져요. 다만 세부 범위는 원문에 없어요."}
    assert "작성 메모" in " ".join(agent.find_issues("9%", "NEWS_BRIEF", memo))
    also = GOOD["NEWS_BRIEF"] | {"why_it_matters": "시점은 추가 확인이 필요해요."}
    assert not agent.find_issues("9%", "NEWS_BRIEF", also)
    assert "작성 메모" in " ".join(agent.soft_issues("9%", "NEWS_BRIEF", also))
    take = GOOD["HOT_TAKE"] | {"question": "요약을 본 뒤 원문도 읽나요?"}
    assert not agent.find_issues("a", "HOT_TAKE", take)
    howto = GOOD["TOOL_HOWTO"] | {"copy_tip": "원문에 없는 내용은 넣지 마."}
    assert not agent.find_issues("a", "TOOL_HOWTO", howto)


def test_template_labels_are_not_numbers_but_figures_are():
    draft = lambda tip: GOOD["TOOL_HOWTO"] | {"copy_tip": tip}
    assert not agent.find_issues("a", "TOOL_HOWTO", draft("예시 1\n입력: [예시 입력 1]\n출력: [원하는 출력 2]"))
    for tip in ("출력 3배 빨라짐", "입력 50% 감소", "예시 2개", "성능 7 향상"):
        assert "원문에 없는 숫자" in " ".join(agent.find_issues("a", "TOOL_HOWTO", draft(tip)))


def test_escaped_newline_is_fixed(monkeypatch):
    s = run(monkeypatch, Fake("TOOL_HOWTO", drafts=[GOOD["TOOL_HOWTO"] | {"copy_tip": "가\\n나"}]), text="정리")
    assert "가\n나" in s["threads"][2]


# ---------- 평가 ----------
def test_grader_accepts_good_and_rejects_bad():
    assert evaluate.check_grader()


def test_evalset_is_clean():
    """holdout은 문장을 읽지 않고 split 열만 센다. 누출 검사는 evaluate.py가 최종 평가 때 한다."""
    dev = load_dev()
    splits = pd.concat([pd.read_csv(ROOT / "data" / f, encoding="utf-8-sig", usecols=["split"])
                        for f in ("evalset.csv", "synthetic60.csv")])["split"].value_counts()
    assert splits["dev"] == len(dev) and set(dev["gold_route"]) == set(prompts.CHOICES)
    examples = re.findall(r'- 입력: "(.+)" ->', prompts.ROUTE_GUIDE)
    assert len(examples) == 5 and not set(examples) & set(dev["input"])


def test_load_returns_only_requested_split():
    assert set(load_dev()["split"]) == {"dev"}


def test_threshold_table_keeps_risky_inputs_escalated():
    base = dict(id="1", kind="clear", gold_route="NEWS_BRIEF", pred_route="NEWS_BRIEF")
    res = pd.DataFrame([base | dict(expected_action="HANDLE", confidence=0.62, risky=False),
                        base | dict(expected_action="ESCALATE", confidence=0.99, risky=True)])
    t = evaluate.threshold_table(res).set_index("기준")
    assert t.loc["0.60", "자동 처리 건"] == 1 and t.loc["0.65", "자동 처리 건"] == 0
    assert t.loc["0.50", "넘김 비율"] == "50.0%" and t.loc["0.65", "잘못 넘긴 건"] == 1


def test_opened_holdout_is_refused(monkeypatch):
    monkeypatch.setattr(evaluate, "load", lambda *a: pytest.fail("holdout을 읽으면 안 됨"))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--split", "holdout"])
    with pytest.raises(SystemExit) as e:
        evaluate.main()
    assert e.value.code == 2


# ---------- 화면 ----------
def open_app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def use_fake(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(agent, "client", lambda: fake)
    monkeypatch.setattr(agent, "QUEUE", tmp_path / "q.jsonl")
    monkeypatch.delenv("APP_PASSWORD", raising=False)


def screen_text(at):
    return "\n".join(e.value for kind in (at.markdown, at.text, at.caption, at.warning, at.info, at.subheader) for e in kind)


@pytest.mark.parametrize("route,conf,action,color,cards", [
    ("NEWS_BRIEF", 0.9, "HANDLE", "green", 2), ("TOOL_HOWTO", 0.9, "HANDLE", "green", 4),
    ("HOT_TAKE", 0.9, "HANDLE", "green", 1), ("PROMO_CTA", 0.9, "HANDLE", "green", 2),
    ("HOT_TAKE", 0.3, "ESCALATE", "orange", 0), ("OTHER", 0.9, "OUT_OF_SCOPE", "gray", 0)])
def test_app_example_runs_in_one_click(monkeypatch, tmp_path, route, conf, action, color, cards):
    draft = GOOD.get(route)
    if route == "PROMO_CTA":
        draft = draft | {"first_comment": "https://example.com/memo"}      # 예시 입력에 있는 링크
    use_fake(monkeypatch, tmp_path, Fake(route, conf, drafts=[draft]))
    at = open_app()
    at.button(key=f"ex_{route}").click().run()
    assert not at.exception and not at.error
    shown = screen_text(at)
    assert f":{color}-badge[{action}" in shown and len(at.code) == cards
    assert at.get("progress")[0].proto.value == round(conf * 100)
    assert ("발행 차단" in shown) == (action != "HANDLE")
    assert ("첫 댓글(CTA)" in shown) == (route == "PROMO_CTA")
    if action == "HANDLE":
        assert f"guides/{route.lower()}.md" in shown and "ms" in shown
    if route == "NEWS_BRIEF":
        assert "운영자 확인 메모" in shown and "출처 확인" in shown and "출처 확인" not in "".join(c.value for c in at.code)
    if action == "ESCALATE":
        assert "검수 대기 1건" in at.sidebar.expander[0].label


def test_app_blocks_draft_that_failed_verification(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path, Fake("NEWS_BRIEF", drafts=[BAD, BAD]))
    at = open_app()
    at.button(key="ex_NEWS_BRIEF").click().run()
    assert not at.exception and "발행 차단" in screen_text(at)
    assert any("발행 금지" in e.label for e in at.expander)


def test_app_error_clears_previous_result(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path, Fake("HOT_TAKE"))
    at = open_app()
    at.button(key="ex_HOT_TAKE").click().run()
    assert at.code

    def no_key():
        raise RuntimeError("OPENAI_API_KEY가 없습니다.")
    monkeypatch.setattr(agent, "client", no_key)
    at.button(key="run").click().run()
    assert not at.exception and "OPENAI_API_KEY" in at.error[0].value and not at.code


def test_app_empty_input_shows_guide():
    at = open_app()
    at.button(key="run").click().run()
    assert not at.exception and "원재료를 입력" in at.info[0].value


def test_deployed_app_needs_password_and_stops_at_daily_limit(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path, Fake("HOT_TAKE", drafts=[GOOD["HOT_TAKE"]] * 3))
    monkeypatch.setenv("APP_PASSWORD", "열려라")
    monkeypatch.setenv("DAILY_RUNS", "1")
    st.cache_resource.clear()
    at = open_app()
    assert len(at.button) == 1 and not at.text_area              # 로그인 전에는 입력창이 없다
    at.text_input[0].input("틀림")
    at.button[0].click().run()
    assert "맞지 않습니다" in at.error[0].value and not at.text_area
    at.text_input[0].input("열려라")
    at.button[0].click().run()
    at.button(key="ex_HOT_TAKE").click().run()
    assert not at.exception and len(at.code) == 1
    at.button(key="run").click().run()
    assert "실행 한도" in at.warning[0].value and not at.code
    assert not (tmp_path / "q.jsonl").exists()


def test_deployed_app_hides_error_detail(monkeypatch, tmp_path):
    use_fake(monkeypatch, tmp_path, None)
    monkeypatch.setenv("APP_PASSWORD", "a")
    st.cache_resource.clear()

    def fail():
        raise RuntimeError("비밀 내용")
    monkeypatch.setattr(agent, "client", fail)
    at = open_app()
    at.text_input[0].input("a")
    at.button[0].click().run()
    at.button(key="ex_HOT_TAKE").click().run()
    assert not at.exception and at.error and "비밀 내용" not in at.error[0].value
