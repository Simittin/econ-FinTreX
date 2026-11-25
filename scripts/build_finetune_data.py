"""Build the fine-tuning dataset: question bank -> scripted expert through the harness -> JSONL.

    python scripts/build_finetune_data.py --out runs/finetune --n-train 400 --n-test 80
    python scripts/build_finetune_data.py --out runs/ft_pilot --n-train 10 --n-test 3 --types catchup weekday

Every question is run through the harness (preset E) by the expert. A question enters the bank only if its
session closes with the expert's own conclusion, accepted at the first attempt, with every turn accepted, the
period the harness read equal to the gold period, and a trap concluded ANALYSIS_UNSAFE. One training example =
one turn: the exact messages the model receives (system + function catalogue, user) and the expert's call.

Outputs (in --out): questions.jsonl (every generated question), test_questions.jsonl (the frozen test set with
the instructor's samples), train.jsonl / valid.jsonl (chat examples of train questions), sessions.jsonl (one line
per run: action, evidence, coverage), failures.jsonl, stats.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bist_harness.finetune.expert import ExpertError, run_record  # noqa: E402
from bist_harness.finetune.questions import generate  # noqa: E402


def validate(rec: dict, out: dict, client, s) -> list[str]:
    """Why this run must not become training data (empty = accepted)."""
    why = []
    fin = out["final"]
    if not s.closed:
        why.append("session not closed")
    if fin.get("forced_by_harness") or (s.conclusion or {}).get("forced"):
        why.append("conclusion forced by the harness")
    planned = sorted(client.expected)                 # refusals of the deliberate mistake (recovery example)
    if s.attempts != 1 + planned.count("CONCLUSION_REJECTED"):
        why.append(f"conclusion needed {s.attempts} attempts")
    bad = [(t["state"], t["call"]["name"] if t.get("call") else None, t["code"]) for t in out["transcript"]
           if t["code"] != "OK"]
    if sorted(c for _, _, c in bad) != planned:
        why.append(f"turns not accepted: {bad[:4]} (planned: {planned})")
    act = (s.conclusion or {}).get("action")
    if rec.get("trap") and act != "ANALYSIS_UNSAFE":
        why.append(f"trap '{rec['trap']}' concluded {act}")
    if not rec.get("trap") and act == "ANALYSIS_UNSAFE":
        why.append("an answerable question concluded ANALYSIS_UNSAFE")
    if not rec.get("trap") and s.period != rec["period"]:
        why.append(f"period read as {s.period}, gold {rec['period']}")
    return why


def examples(rec: dict, out: dict) -> list[dict]:
    rows, tr = [], out["transcript"]
    for k, t in enumerate(tr):
        if not t.get("train_ok"):
            continue
        sys_msg, user_msg = t["sent"]["messages"]
        target = json.dumps({"name": t["call"]["name"], "arguments": t["call"]["arguments"]}, ensure_ascii=False)
        rows.append({"messages": [sys_msg, user_msg, {"role": "assistant", "content": target}],
                     "meta": {"qid": rec["id"], "turn": k, "state": t["state"], "function": t["call"]["name"],
                              "type": rec["type"], "lang": rec["lang"], "split": rec["split"],
                              "recovery": bool(k and tr[k - 1]["code"] != "OK")}})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/finetune")
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--types", nargs="*", default=None)
    ap.add_argument("--valid-share", type=float, default=0.1)
    ap.add_argument("--keep-actions", nargs="*", default=None,
                    help="keep only questions concluded with one of these actions (e.g. the candidate labels, to add "
                         "positive examples; the others are logged as filtered)")
    ap.add_argument("--id-prefix", default="", help="prefix of the question ids (a second run merged into a first)")
    a = ap.parse_args(argv)
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs = generate(a.n_train, a.n_test, a.seed, a.types, db=out_dir / "check.db")
    if a.id_prefix:
        recs = [r for r in recs if not r.get("sample")]          # the samples belong to the first run only
        for r in recs:
            r["id"] = f"{a.id_prefix}_{r['id']}"
    (out_dir / "questions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
                                             encoding="utf-8")
    print(f"{len(recs)} questions generated ({len(generate.rejected)} rejected before the run)", flush=True)
    files = {k: open(out_dir / f"{k}.jsonl", "w", encoding="utf-8")
             for k in ("train", "valid", "sessions", "failures", "test_questions")}
    stats = Counter()
    by_state, by_fn, chars = Counter(), Counter(), []
    try:
        for i, rec in enumerate(recs):
            if rec.get("sample"):
                files["test_questions"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                continue
            try:
                out, client, s = run_record(rec, out_dir / "harness.db", out_dir / "transcripts")
                why = validate(rec, out, client, s)
            except ExpertError as ex:
                out, client, s, why = None, None, None, [f"expert: {ex}"]
            except Exception as ex:                       # a crash is a failure of this record, not of the build
                out, client, s, why = None, None, None, [f"crash: {type(ex).__name__}: {ex}",
                                                         traceback.format_exc()[-800:]]
            missed = [p for k, p in (client.log if client else []) if k == "miss"]
            line = {"id": rec["id"], "split": rec["split"], "type": rec["type"], "lang": rec["lang"],
                    "question": rec["question"], "ok": not why, "why": why, "mistake": rec.get("mistake"),
                    "action": (s.conclusion or {}).get("action") if s else None, "gate": s.gate if s else None,
                    "period": s.period if s else None, "n_evidence": len(s.evidence) if s else 0,
                    "missed_evidence": missed, "dropped_sentences": client.dropped if client else [],
                    "explanation": (s.conclusion or {}).get("explanation") if s else None,
                    "analysis_id": out["analysis_id"] if out else None}
            files["sessions"].write(json.dumps(line, ensure_ascii=False) + "\n")
            stats[f"{rec['split']}_{'ok' if not why else 'failed'}"] += 1
            print(f"[{i + 1}/{len(recs)}] {rec['id']:<18} {'OK ' if not why else 'BAD'} "
                  f"{line['action'] or '-':<34} {('; '.join(why))[:110]}", flush=True)
            if why:
                files["failures"].write(json.dumps({**line, "record": rec}, ensure_ascii=False) + "\n")
                continue
            if a.keep_actions is not None and line["action"] not in a.keep_actions:
                stats[f"{rec['split']}_filtered"] += 1
                continue
            if rec["split"] == "test":
                files["test_questions"].write(json.dumps({**rec, "reference": line}, ensure_ascii=False) + "\n")
                continue
            part = "valid" if int(hashlib.md5(rec["id"].encode()).hexdigest(), 16) % 1000 < a.valid_share * 1000 \
                else "train"
            for ex in examples(rec, out):
                files[part].write(json.dumps(ex, ensure_ascii=False) + "\n")
                stats[f"examples_{part}"] += 1
                by_state[ex["meta"]["state"]] += 1
                by_fn[ex["meta"]["function"]] += 1
                chars.append(sum(len(m["content"]) for m in ex["messages"]))
    finally:
        for f in files.values():
            f.close()
    chars.sort()
    summary = {**stats, "seconds": round(time.time() - t0), "examples_by_state": dict(by_state.most_common()),
               "examples_by_function": dict(by_fn.most_common()),
               "chars_per_example": {"mean": round(sum(chars) / len(chars)) if chars else 0,
                                     "p50": chars[len(chars) // 2] if chars else 0,
                                     "max": chars[-1] if chars else 0, "total": sum(chars)}}
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
