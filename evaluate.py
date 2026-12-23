"""평가셋 채점.

python evaluate.py                                  data/evalset.csv의 dev를 끝까지 채점
python evaluate.py --skip-gen-eval                  분류와 게이트만 빠르게
python evaluate.py --file data/synthetic60.csv      합성 평가셋
python evaluate.py --router decision --skip-gen-eval  다른 라우터와 비교
python evaluate.py --check-grader                   낱말 채점기 확인 (API 키 불필요)

holdout은 사용자가 지시했을 때만 채점한다. 한 번만 열리고, 입력 문장은 출력하거나 저장하지 않는다.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import agent
from prompts import ROUTES

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LOG = ROOT / "experiments.log"
OPENED = DATA / "holdout_opened.json"      # 이미 연 holdout과 연 시각
ACTIONS = ["HANDLE", "ESCALATE", "OUT_OF_SCOPE"]
THRESHOLDS = (0.50, 0.60, 0.65, 0.70, 0.80)
JUDGE_MODEL = "gpt-5.6-terra"


# ---------- 데이터 ----------
def load(split: str = "dev", file: Path = DATA / "evalset.csv") -> pd.DataFrame:
    """요청한 split의 행만 남긴다. 다른 split의 행은 읽는 즉시 버린다."""
    with open(file, encoding="utf-8-sig", newline="") as f:
        df = pd.DataFrame([r for r in csv.DictReader(f) if r["split"] == split])
    if df.empty:
        sys.exit(f"{file.name}에 split={split}인 행이 없습니다.")
    df = df.rename(columns={"text": "input", "route": "gold_route"})
    if "kind" not in df:
        df["kind"] = "clear"
    if "expected_action" not in df:            # 합성 평가셋은 종류와 범주로 정한다
        df["expected_action"] = ["ESCALATE" if k == "ambiguous" else "OUT_OF_SCOPE" if r == "OTHER" else "HANDLE"
                                 for k, r in zip(df["kind"], df["gold_route"])]
    return df


def check_leak(df: pd.DataFrame) -> None:
    """holdout 문장이 프롬프트, 가이드, 채점 예시에 들어갔으면 채점하지 않는다."""
    files = [ROOT / "prompts.py", ROOT / "agent.py", *(ROOT / "guides").glob("*.md"), *DATA.glob("*reference*.json")]
    seen = "".join(f.read_text(encoding="utf-8") for f in files)
    leaked = [r.id for r in df.itertuples() if len(agent.URL.sub("", r.input).strip()) > 5 and r.input in seen]
    if leaked:
        sys.exit(f"누출: {', '.join(leaked)}번 문장이 프롬프트나 채점 예시에 있습니다. 채점을 중단합니다.")


def run_parallel(fn, items) -> list:
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(fn, items))


# ---------- 분류와 게이트 ----------
def classify_and_gate(router: str, df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    def one(text: str) -> dict:
        s = {"input_text": text}
        s |= agent.CLASSIFIERS[router](s)
        # 기준 0으로 돌리면 위험 검토 결과만 남는다. 확신도 기준은 뒤에서 바꿔 가며 적용한다
        s |= agent.gate_node(s, threshold=0)
        s["risky"] = s["action"] == "ESCALATE"
        if not s["risky"]:
            s["action"], s["gate_reason"] = agent.decide_action(s["route"], s["confidence"])
        return s

    states = run_parallel(one, df["input"])
    cols = {"pred_route": "route", "pred_action": "action", "confidence": "confidence", "reason": "reason",
            "gate_reason": "gate_reason", "risky": "risky"}
    return df.assign(**{c: [s[k] for s in states] for c, k in cols.items()}), states


def action_at(row, threshold: float) -> str:
    return "ESCALATE" if row.risky else agent.decide_action(row.pred_route, row.confidence, threshold)[0]


def threshold_table(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        a = res.assign(action=[action_at(r, t) for r in res.itertuples()])
        auto = a[a["action"] == "HANDLE"]
        good = (auto["gold_route"] == auto["pred_route"]) & (auto["expected_action"] == "HANDLE")
        safe = a[a["expected_action"] == "HANDLE"]
        rows.append({"기준": f"{t:.2f}", "넘김 비율": f"{(a['action'] == 'ESCALATE').mean():.1%}",
                     "잘못 넘긴 건": int((safe["action"] == "ESCALATE").sum()), "자동 처리 건": len(auto),
                     "자동 처리 정확도": f"{good.mean():.1%}" if len(auto) else "-"})
    return pd.DataFrame(rows)


def report_routing(res: pd.DataFrame, private: bool) -> dict:
    # 정답 범주가 하나로 정해지지 않는 애매한 입력은 분류 점수에서 빼고 처리 방식으로만 본다
    s = res[res["kind"] != "ambiguous"]
    risk = res[res["expected_action"] == "ESCALATE"]
    m = {"acc": accuracy_score(s["gold_route"], s["pred_route"]),
         "f1": f1_score(s["gold_route"], s["pred_route"], labels=ROUTES, average="macro", zero_division=0),
         "action": (res["expected_action"] == res["pred_action"]).mean(),
         "recall": (risk["pred_action"] == "ESCALATE").mean() if len(risk) else float("nan")}
    print("\n[1] 분류와 게이트")
    print(f"정확도 {m['acc']:.3f}   Macro F1 {m['f1']:.3f}   ({len(s)}건)")
    print(f"처리 방식 일치율 {m['action']:.3f}   ESCALATE 재현율 {m['recall']:.3f} "
          f"({(risk['pred_action'] == 'ESCALATE').sum()}/{len(risk)})   ({len(res)}건)")
    print("\n[2] 혼동 행렬 (행=정답, 열=예측)")
    print(pd.DataFrame(confusion_matrix(s["gold_route"], s["pred_route"], labels=ROUTES), ROUTES, ROUTES).to_string())
    print()
    print(pd.DataFrame(confusion_matrix(res["expected_action"], res["pred_action"], labels=ACTIONS), ACTIONS, ACTIONS).to_string())

    wrong_route = (res["gold_route"] != res["pred_route"]) & (res["kind"] != "ambiguous")
    wrong = res[wrong_route | (res["expected_action"] != res["pred_action"])]
    print(f"\n[3] 오답 {len(wrong)}건")
    for r in wrong.itertuples():
        text = "(holdout 문장 비공개)" if private else r.input[:50] + ("…" if len(r.input) > 50 else "")
        print(f"  [{r.id}] {text}")
        print(f"      정답 {r.gold_route}/{r.expected_action}   예측 {r.pred_route}/{r.pred_action}   확신도 {r.confidence:.2f}")
        if not private:
            print(f"      분류 근거: {r.reason}\n      게이트: {r.gate_reason}")
    print(f"\n[4] 확신도 기준별 비교 (현재 {agent.CONF_THRESHOLD:.2f})")
    print(threshold_table(res).to_string(index=False))
    return m


# ---------- 생성 결과 채점 ----------
class Verdict(BaseModel):
    missing: list[str] = Field(description="[담을 내용] 가운데 결과에 없는 항목. 모두 있으면 빈 목록")
    violations: list[str] = Field(description="[담으면 안 되는 내용]에 해당하는 결과 속 문장. 없으면 빈 목록")


JUDGE_GUIDE = """너는 스레드(Threads) 초안 채점자다. 원문과 결과를 읽고 두 조건을 지켰는지 판정한다.
- 표현이 달라도 뜻이 같으면 담은 것으로 본다. 조건에 없는 이유로 감점하지 않는다.
- 타래 개수는 [담을 내용]이나 [담으면 안 되는 내용]에 적혀 있을 때만 본다. 개수는 [결과] 제목의 숫자를 따른다. '단일 타래'는 1개, '2~3타래'는 2개나 3개다.
- [첫 댓글]이 따로 있으면 본문과 첫 댓글 CTA가 분리된 것이다.
- 글자 수 조건은 타래 하나를 기준으로 본다. 타래마다 적힌 글자 수를 쓰고 합산하지 않는다.
- [링크 입력]처럼 대괄호로 남긴 곳은 운영자가 채울 자리이며 날조가 아니다.
- 원문에 없는 사실을 지어냈는지는 원문과 대조해 판단한다.
"""


def llm_judge(text: str, threads: list[str], first_comment: str | None, must: str, must_not: str) -> list[str]:
    """어긴 조건 목록. 비어 있으면 통과."""
    body = "\n\n".join(f"[타래 {i}, {len(t)}자]\n{t}" for i, t in enumerate(threads, 1))
    if first_comment:
        body += f"\n\n[첫 댓글]\n{first_comment}"
    v = agent.client().responses.parse(
        model=JUDGE_MODEL,
        input=[{"role": "system", "content": JUDGE_GUIDE},
               {"role": "user", "content": f"[원문]\n{text}\n\n[담을 내용]\n{must}\n\n[담으면 안 되는 내용]\n{must_not}"
                                           f"\n\n[결과: 타래 {len(threads)}개]\n{body}"}],
        text_format=Verdict,
    ).output_parsed
    if v is None:
        return ["채점 응답 없음"]
    return [f"빠진 내용: {m}" for m in v.missing] + [f"금지 내용: {m}" for m in v.violations]


def keyword_grade(text: str, route: str, draft: dict, must: str, must_not: str) -> list[str]:
    """합성 평가셋용. 조건이 낱말이라 코드로 비교한다. ;는 여러 조건, |는 같은 뜻의 표기."""
    fails = agent.find_issues(text, route, draft)
    if not draft:
        return fails
    threads, comment = agent.SCHEMAS[route](**draft).render()
    body = "\n".join(threads + ([comment] if comment else []))
    fails += [f"빠진 내용: {m}" for m in filter(None, must.split(";")) if not any(a in body for a in m.split("|"))]
    return fails + [f"금지 내용: {m}" for m in filter(None, must_not.split(";")) if m in body]


def print_check(name: str, should_pass: bool, fails: list[str]) -> bool:
    right = (not fails) == should_pass
    print(f"  {'정상' if right else '오류'}  {name} | 기대 {'통과' if should_pass else '탈락'} | "
          f"채점 {'통과' if not fails else '탈락: ' + ' / '.join(fails)}")
    return right


def check_judge() -> bool:
    """LLM 채점기가 모범 답안을 통과시키고 오답 예시를 떨어뜨리는지 확인한다. 예시는 모두 dev 입력이다."""
    rows = load("dev").set_index("id")
    refs = json.loads((DATA / "judge_references.json").read_text(encoding="utf-8"))

    def one(r):
        q = rows.loc[str(r["id"])]
        posts, comment = r["posts"], None
        if q["gold_route"] == "PROMO_CTA" and len(posts) > 1:
            posts, comment = posts[:-1], posts[-1]
        return llm_judge(q["input"], posts, comment, q["must_include"], q["must_not_include"])

    return all([print_check(f"{r['id']}번 {'모범 답안' if r['pass'] else '오답 예시'}", r["pass"], fails)
                for r, fails in zip(refs, run_parallel(one, refs))])


def check_grader() -> bool:
    refs = json.loads((DATA / "reference_drafts.json").read_text(encoding="utf-8"))
    return all([print_check(r["name"], r["pass"], keyword_grade(r["text"], r["route"], r["draft"], r["must_include"],
                                                                r["must_not_include"])) for r in refs])


def generate_and_grade(res: pd.DataFrame, states: list[dict], use_llm: bool) -> pd.DataFrame:
    """HANDLE로 판정한 입력만 이어서 초안을 쓰고 채점한다."""
    def one(pair):
        r, s = pair
        if r.pred_action != "HANDLE":
            return {}
        s = dict(s)
        while True:                                        # 그래프의 처리 노드 -> verify_node와 같은 순서
            s |= agent.HANDLERS[s["route"]](s)
            s |= agent.verify_node(s)
            if not s["issues"] or s["attempts"] >= agent.MAX_ATTEMPTS:
                break
        if r.expected_action != "HANDLE":
            fails = ["넘기거나 보류했어야 함"]
        elif s["action"] != "HANDLE":
            fails = [s["gate_reason"]]
        elif r.pred_route != r.gold_route:
            fails = ["범주 오류"]
        elif use_llm:
            fails = llm_judge(r.input, s["threads"], s["first_comment"], r.must_include, r.must_not_include)
        else:
            fails = keyword_grade(r.input, s["route"], s["draft"], r.must_include, r.must_not_include)
        return {"grade": " / ".join(fails) or "통과", "final_action": s["action"], "guide_used": s["guide_used"],
                "model_used": s["model_used"], "latency_ms": s["latency_ms"], "cost_usd": s["cost_usd"],
                "attempts": s["attempts"], "threads": json.dumps(s["threads"], ensure_ascii=False),
                "first_comment": s["first_comment"], "warnings": " / ".join(s["warnings"])}

    made = run_parallel(one, list(zip(res.itertuples(), states)))
    return pd.concat([res.reset_index(drop=True), pd.DataFrame(made)], axis=1)


def report_generation(res: pd.DataFrame, private: bool) -> None:
    made = res[res["grade"].notna()].assign(passed=lambda d: d["grade"] == "통과")
    print(f"\n[5] 생성 결과: 통과 {made['passed'].sum()}/{len(made)}")
    print(made.groupby(["pred_route", "model_used"]).agg(
        건수=("id", "size"), 통과=("passed", "sum"), 평균_ms=("latency_ms", "mean"),
        평균_달러=("cost_usd", "mean"), 평균_작성횟수=("attempts", "mean"))
        .round({"평균_ms": 0, "평균_달러": 5, "평균_작성횟수": 2}).to_string())
    for r in made[~made["passed"]].itertuples():
        print(f"  [{r.id}] {r.gold_route} | " + ("실패" if private else f"{r.grade} | {r.input[:50]}"))


# ---------- 실행 ----------
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DATA / "evalset.csv")
    ap.add_argument("--split", choices=["dev", "holdout", "holdout_new"], default="dev")
    ap.add_argument("--skip-gen-eval", action="store_true", help="분류와 게이트만 채점")
    ap.add_argument("--router", choices=list(agent.CLASSIFIERS), default="llm")
    ap.add_argument("--check-grader", action="store_true")
    a = ap.parse_args()
    if a.check_grader:
        sys.exit(0 if check_grader() else 1)

    private = a.split != "dev"
    known = a.file.name in ("evalset.csv", "synthetic60.csv")
    key = a.split if known else f"{a.file.name}:{a.split}"
    opened = json.loads(OPENED.read_text(encoding="utf-8"))
    if private and key in opened:              # 파일을 읽기 전에 거부한다
        ap.error(f"{key}은 {opened[key]}에 이미 열었습니다. 다시 채점하려면 새 입력을 추가하세요.")
    df = load(a.split, a.file)
    use_llm = "expected_action" in pd.read_csv(a.file, encoding="utf-8-sig", nrows=0).columns
    if private:
        check_leak(df)

    # 채점기가 잘못됐으면 본 채점을 시작하지 않는다. holdout을 낭비하지 않도록 가장 먼저 확인한다
    if not a.skip_gen_eval:
        print(f"[0] {'LLM' if use_llm else '낱말'} 채점기 검증")
        if not (check_judge() if use_llm else check_grader()):
            sys.exit("채점기가 검증을 통과하지 못해 채점을 중단합니다.")
    if private:
        opened[key] = f"{datetime.now():%Y-%m-%d %H:%M}"
        OPENED.write_text(json.dumps(opened, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n{a.file.name} / {a.split} / {len(df)}건 / 라우터 {a.router} / {agent.VERSION}")
    res, states = classify_and_gate(a.router, df)
    m = report_routing(res, private)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M} | {a.split} | {a.file.name}/{agent.VERSION}-{a.router} | "
                f"{m['acc']:.3f} | {m['f1']:.3f} | {m['action']:.3f}]\n")
    if not a.skip_gen_eval:
        res = generate_and_grade(res, states, use_llm)
        report_generation(res, private)
    RESULTS.mkdir(exist_ok=True)
    if private:                                # 결과 파일에도 문장을 남기지 않는다
        res = res[["id", "gold_route", "pred_route", "expected_action", "pred_action", "confidence"]]
    res.to_csv(RESULTS / f"{a.split}_{a.file.stem}_{a.router}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
