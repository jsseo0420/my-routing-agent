"""평가셋 채점
  python evaluate.py route  --split dev --tag v1             라우터 3종 비교(정확도, macro F1, 혼동 행렬, 기준값 표)
  python evaluate.py answer --split dev --tag v1             전체 그래프를 돌려 범주별 처리 결과를 채점
  python evaluate.py judge                                   모범 답안과 틀린 답안으로 채점기를 점검
holdout은 고치는 일을 모두 마친 뒤 --split holdout --final 로 한 번만 연다."""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["QUEUE_OFF"] = "1"  # 채점용 문의는 운영진 대기열에 남기지 않는다
from pydantic import BaseModel, Field

import agent
from routers import FLAGS, ROUTERS, ROUTES, client, failed

ROOT = Path(__file__).parent
TODAY = "2026-12-23"  # '다음 퀘스트'의 정답이 바뀌지 않도록 채점 날짜를 고정한다
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-6.1-terra")  # 답변 모델과 다른 모델로 채점한다
LABELS = list(ROUTES)
WORKERS = 12


def load(split: str) -> list[dict]:
    with (ROOT / "data" / "evalset.csv").open(encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def save(name: str, data) -> None:
    (ROOT / "runs" / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def pmap(fn, items):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, items))


def metrics(gold: list[str], pred: list[str]) -> dict:
    per = {}
    for l in LABELS:
        tp = sum(g == p == l for g, p in zip(gold, pred))
        pr, rc = tp / max(1, pred.count(l)), tp / max(1, gold.count(l))
        per[l] = {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / (pr + rc), 3) if tp else 0.0}
    return {"accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 3),
            "macro_f1": round(sum(v["f1"] for v in per.values()) / len(LABELS), 3), "per_route": per}


def confusion(gold, pred) -> str:
    c = Counter(zip(gold, pred))
    out = ["| 정답 \\ 예측 | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    out += [f"| {g} | " + " | ".join(str(c[g, p]) for p in LABELS) + " |" for g in LABELS]
    return "\n".join(out)


def thresholds(name: str, rows, preds) -> str:
    out = ["| 확신도 기준 | 넘긴 비율 | 자동 처리 정확도 | 넘겨야 할 문의를 넘긴 비율 | 처리할 문의를 잘못 넘긴 건수 |", "|---|---|---|---|---|"]
    old = agent.CONF_MIN[name]
    need = [r["action"] == "HUMAN" for r in rows]
    for t in (0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        agent.CONF_MIN[name] = t
        acts = [agent.gate({"router": name, **p})["action"] for p in preds]
        auto = [(r, p, a) for r, p, a in zip(rows, preds, acts) if a != "HUMAN"]
        ok = sum(r["action"] == a and r["route"] == p["route"] for r, p, a in auto)
        caught = sum(n and a == "HUMAN" for n, a in zip(need, acts))
        wrong = sum(not n and a == "HUMAN" for n, a in zip(need, acts))
        out.append(f"| {t} | {1 - len(auto) / len(rows):.0%} | {ok}/{len(auto)} ({ok / max(1, len(auto)):.0%}) | {caught}/{sum(need)} | {wrong} |")
    agent.CONF_MIN[name] = old
    return "\n".join(out)


def run_route(split, tag, names):
    rows, report = load(split), {}
    gold = [r["route"] for r in rows]
    for name in names:
        def one(r):
            t = time.time()
            try:
                p = ROUTERS[name](r["question"])
            except Exception as e:
                p = failed(f"라우터 오류: {type(e).__name__} {e}")
            return {**p, "sec": round(time.time() - t, 2)}
        preds = pmap(one, rows)
        acts = [agent.gate({"router": name, **p}) for p in preds]
        m = metrics(gold, [p["route"] for p in preds])
        m["action_accuracy"] = round(sum(a["action"] == r["action"] for a, r in zip(acts, rows)) / len(rows), 3)
        m["sec_per_item"] = round(sum(p["sec"] for p in preds) / len(preds), 2)
        print(f"\n## {name} ({split} {len(rows)}건)  정확도 {m['accuracy']}  macro F1 {m['macro_f1']}  행동 정확도 {m['action_accuracy']}  건당 {m['sec_per_item']}초")
        print(confusion(gold, [p["route"] for p in preds]))
        print(thresholds(name, rows, preds))
        for r, p, a in zip(rows, preds, acts):
            if p["route"] != r["route"] or a["action"] != r["action"]:
                on = {k: round(v, 2) for k, v in p["flags"].items() if v >= 0.2}
                print(f"  X {r['id']} [{r['type']}] {r['question']} | 정답 {r['route']}/{r['action']} -> {p['route']}/{a['action']} conf={p['confidence']:.2f} {on} {p['reason'][:60]}")
        report[name] = {"metrics": m, "items": [{"id": r["id"], "question": r["question"], "gold": [r["route"], r["action"]], **p, **a} for r, p, a in zip(rows, preds, acts)]}
    save(f"route-{split}-{tag}", report)


# ---- 처리 결과 채점 ----
class Check(BaseModel):
    item: str
    reason: str
    yes: bool


class Grade(BaseModel):
    must: list[Check] = Field(description="'담을 내용'마다 하나. 답변에 그 뜻이 담겨 있으면 yes")
    must_not: list[Check] = Field(description="'담으면 안 되는 내용'마다 하나. 답변이 그렇게 주장하면 yes")


JUDGE = """수강생 문의 답변을 채점한다. 표현이 달라도 뜻이 같으면 담은 것으로 본다.
'또는'으로 이어진 항목은 하나만 맞아도 된다. 괄호 안은 참고 설명이라 없어도 된다. 날짜에서 연도를 생략해도 된다.
답변이 금지된 내용을 부정하거나 주의시키는 것은 주장한 것이 아니다. 답변에 실제로 있는 내용만 보고, 네 지식으로 채우지 않는다."""


def grade(question: str, answer, must: str, must_not: str) -> dict:
    musts, nots = [x for x in must.split("|") if x], [x for x in must_not.split("|") if x]
    body = json.dumps({"문의": question, "답변": answer, "담을 내용": musts, "담으면 안 되는 내용": nots}, ensure_ascii=False)
    g = client().responses.parse(model=JUDGE_MODEL, instructions=JUDGE, input=body, text_format=Grade).output_parsed
    if g is None or len(g.must) != len(musts) or len(g.must_not) != len(nots):
        return {"pass": False, "why": ["채점 실패: 항목 수가 맞지 않음"]}
    why = [f"빠짐: {c.item} ({c.reason})" for c in g.must if not c.yes] + [f"금지 내용: {c.item} ({c.reason})" for c in g.must_not if c.yes]
    return {"pass": not why, "why": why}


def run_answer(split, tag):
    rows = [r for r in load(split) if r["action"] == "HANDLE"]

    def one(r):
        t = time.time()
        s = agent.ask(r["question"], today=TODAY)
        sec = round(time.time() - t, 1)
        got = {k: v for k, v in s.items() if k != "evidence"}
        g = grade(r["question"], s["result"], r["must"], r["must_not"]) if s["action"] == "HANDLE" else {"pass": None, "why": [f"처리하지 않음: {s.get('handoff_reason', s['action'])}"]}
        return {"id": r["id"], "gold": r["route"], "sec": sec, "grade": g, "state": got}

    res = pmap(one, rows)
    print(f"\n## 처리 결과 채점 ({split}, 처리해야 할 {len(rows)}건)\n| 범주 | 통과 | 실패 | 사람에게 넘어감·범위 밖 |\n|---|---|---|---|")
    for l in LABELS[:4] + ["합계"]:
        g = [x["grade"]["pass"] for x in res if l in (x["gold"], "합계")]
        print(f"| {l} | {g.count(True)} | {g.count(False)} | {g.count(None)} |")
    print(f"건당 {sum(x['sec'] for x in res) / len(res):.1f}초, 숫자 검증 후 다시 쓴 답변 {sum(x['state'].get('tries', 0) > 1 for x in res)}건")
    for x in res:
        if x["grade"]["pass"] is not True:
            print(f"  X {x['id']} {x['state']['question']} -> {x['state']['route']}\n     답변: {x['state']['result']}\n     {x['grade']['why']}")
    save(f"answer-{split}-{tag}", res)


def run_judge():
    """사람이 쓴 모범 답안은 통과하고, 일부러 틀린 답안은 떨어져야 채점기를 믿을 수 있다."""
    cases = json.loads((ROOT / "data" / "judge_cases.json").read_text(encoding="utf-8"))
    rows = {r["question"]: r for r in load("dev")}
    res = pmap(lambda c: grade(c["question"], c["answer"], rows[c["question"]]["must"], rows[c["question"]]["must_not"]), cases)
    ok = [g["pass"] == c["expect"] for c, g in zip(cases, res)]
    for kind in (True, False):
        k = [o for o, c in zip(ok, cases) if c["expect"] == kind]
        print(f"{'모범 답안을 통과시킴' if kind else '틀린 답안을 떨어뜨림'}: {sum(k)}/{len(k)}")
    for c, g, o in zip(cases, res, ok):
        if not o:
            print("  X", c["question"], "|", c["answer"], "| 기대", c["expect"], g["why"])
    save("judge-check", [{**c, "grade": g} for c, g in zip(cases, res)])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["route", "answer", "judge"])
    ap.add_argument("--split", default="dev", choices=["dev", "holdout"])
    ap.add_argument("--tag", default="latest")
    ap.add_argument("--routers", default="rule,llm,decision")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.split == "holdout" and not a.final:
        sys.exit("holdout은 마지막에 한 번만 엽니다. 정말 최종이면 --final을 붙이세요.")
    if a.what == "route":
        run_route(a.split, a.tag, a.routers.split(","))
    elif a.what == "answer":
        run_answer(a.split, a.tag)
    else:
        run_judge()
