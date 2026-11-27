"""Compare Ollama models through the harness on held-out test questions with the expert's reference answers.

    python training/eval_models.py --models qwen2.5:7b fintrex-qwen:7b --n 25
    python training/eval_models.py --models fintrex-qwen:7b --n 0          # all 80 referenced test questions

The questions come from runs/finetune_final/test_questions.jsonl (never trained on: held-out tickers, sectors and
months). A stratified subset is drawn per question type (the rare candidate labels always included). Each model's
runs go to runs/eval/<model>/ (harness.db, transcripts, results.jsonl); an interrupted run continues where it
stopped. Per question: same action as the expert, period read as the gold period, a trap concluded
ANALYSIS_UNSAFE, the expected tools called, harness-forced conclusion, invalid steps, turns, seconds.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bist_harness.harness.agent import OllamaClient, auto_review, run_agent  # noqa: E402

RARE = {"POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE", "FUNDAMENTAL_IMPROVEMENT_CANDIDATE", "WATCH"}


def pick(recs: list[dict], n: int, seed: int) -> list[dict]:
    """n questions, stratified by type (proportional, at least one each); rare reference labels always in."""
    if n <= 0 or n >= len(recs):
        return recs
    rng = random.Random(seed)
    chosen = [r for r in recs if r["reference"]["action"] in RARE]
    by_type = defaultdict(list)
    for r in recs:
        if r not in chosen:
            by_type[r["type"]].append(r)
    for t in by_type:
        rng.shuffle(by_type[t])
    left = n - len(chosen)
    quota = {t: max(1, round(left * len(v) / sum(map(len, by_type.values())))) for t, v in by_type.items()}
    while sum(quota.values()) > left:                     # trim the largest quotas to the exact size
        quota[max(quota, key=quota.get)] -= 1
    for t, k in quota.items():
        chosen += by_type[t][:k]
    return sorted(chosen, key=lambda r: r["id"])


def score(rec: dict, out: dict, db: Path) -> dict:
    fin, m = out["final"], out["metrics"]
    con = sqlite3.connect(db)
    called = {t for (t,) in con.execute("SELECT tool FROM tool_calls WHERE session_id = ? AND status = 'ok'",
                                        (out["analysis_id"],))}
    con.close()
    act, ref = fin.get("educational_analytical_state"), rec["reference"]["action"]
    want = {c["tool"] for c in rec.get("calls") or []}
    row = {"id": rec["id"], "type": rec["type"], "trap": rec.get("trap"), "ref_action": ref, "action": act,
           "action_ok": act == ref, "forced": bool(fin.get("forced_by_harness")),
           "concluded": act is not None, "tools_ok": want <= called, "missing_tools": sorted(want - called),
           "turns": m["llm"]["turns"], "invalid_steps": sum((m.get("invalid_steps_by_code") or {}).values()),
           "invalid_by_code": m.get("invalid_steps_by_code") or {}, "seconds": m["llm"]["seconds"],
           "analysis_id": out["analysis_id"]}
    if rec.get("trap"):
        row["trap_ok"] = act == "ANALYSIS_UNSAFE"
    else:
        row["period_ok"] = fin.get("period") == rec["period"]
        row["period"] = fin.get("period")
    return row


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {}
    rate = lambda k: round(sum(bool(r.get(k)) for r in rows if k in r) / max(1, sum(k in r for r in rows)), 3)
    return {"n": n, "action_ok": rate("action_ok"), "period_ok": rate("period_ok"), "trap_ok": rate("trap_ok"),
            "tools_ok": rate("tools_ok"), "forced": rate("forced"), "concluded": rate("concluded"),
            "invalid_steps_mean": round(sum(r["invalid_steps"] for r in rows) / n, 2),
            "turns_mean": round(sum(r["turns"] for r in rows) / n, 1),
            "seconds_mean": round(sum(r["seconds"] for r in rows) / n, 1),
            "action_ok_by_type": {t: f"{sum(r['action_ok'] for r in rows if r['type'] == t)}/"
                                     f"{sum(r['type'] == t for r in rows)}"
                                  for t in sorted({r["type"] for r in rows})}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:7b", "fintrex-qwen:7b"])
    ap.add_argument("--n", type=int, default=25, help="questions (0 = all with a reference)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--questions", default="runs/finetune_final/test_questions.jsonl")
    a = ap.parse_args()
    recs = [json.loads(x) for x in (ROOT / a.questions).read_text(encoding="utf-8").splitlines() if x.strip()]
    recs = pick([r for r in recs if r.get("reference") and r["reference"].get("ok")], a.n, a.seed)
    print(f"{len(recs)} questions: {dict(Counter(r['type'] for r in recs))}", flush=True)
    report = {}
    for model in a.models:
        out_dir = ROOT / "runs" / "eval" / model.replace(":", "_").replace("/", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        res_path = out_dir / "results.jsonl"
        done = {json.loads(x)["id"]: json.loads(x) for x in res_path.read_text(encoding="utf-8").splitlines()
                if x.strip()} if res_path.exists() else {}
        client = OllamaClient(model)
        for k, rec in enumerate(recs, 1):
            if rec["id"] in done:
                continue
            t0 = time.time()
            out = run_agent(rec["question"], client, preset="E", db_path=out_dir / "harness.db",
                            review_fn=auto_review(), verbose=False, transcript_dir=out_dir / "transcripts")
            row = score(rec, out, out_dir / "harness.db")
            done[rec["id"]] = row
            with open(res_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{model}] {k}/{len(recs)} {rec['id']:<16} ref {row['ref_action']:<30} got {str(row['action']):<30} "
                  f"{'OK ' if row['action_ok'] else 'BAD'} period {row.get('period_ok', '-')} "
                  f"invalid {row['invalid_steps']} {time.time() - t0:.0f}s", flush=True)
        report[model] = summary([done[r["id"]] for r in recs if r["id"] in done])
    (ROOT / "runs" / "eval" / "summary.json").write_text(json.dumps(report, indent=1, ensure_ascii=False),
                                                       encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
