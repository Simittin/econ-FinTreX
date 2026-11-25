"""Merge extra candidate-labelled training questions into a dataset built by build_finetune_data.py.

    python scripts/merge_finetune_data.py --base runs/finetune --extra runs/finetune_cand --out runs/finetune_final

Few questions end with a candidate label under the harness rules (most signals fail their backtest), so the
model sees few examples of choosing an allowed candidate. Extra questions are generated and run like the others
(build_finetune_data.py --keep-actions ... --id-prefix cand) and only those concluded with a candidate label are
added here: new questions, never copies. The test set is the base one, unchanged (natural distribution).
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = {"POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE", "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"}


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def write(path: Path, items: list[dict]) -> None:
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/finetune")
    ap.add_argument("--extra", default="runs/finetune_cand")
    ap.add_argument("--out", default="runs/finetune_final")
    ap.add_argument("--max-per-action", type=int, default=40, help="extra questions per candidate label at most")
    a = ap.parse_args()
    base, extra, out = ROOT / a.base, ROOT / a.extra, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    seen = {r["question"] for r in rows(base / "questions.jsonl")}
    picked, per = [], Counter()
    for s in rows(extra / "sessions.jsonl"):
        if s["ok"] and s["split"] == "train" and s["action"] in CANDIDATES and s["question"] not in seen \
                and per[s["action"]] < a.max_per_action:
            picked.append(s)
            per[s["action"]] += 1
            seen.add(s["question"])
    ids = {s["id"] for s in picked}

    for part in ("train", "valid"):
        write(out / f"{part}.jsonl", rows(base / f"{part}.jsonl")
              + [e for e in rows(extra / f"{part}.jsonl") if e["meta"]["qid"] in ids])
    write(out / "sessions.jsonl", rows(base / "sessions.jsonl") + picked)
    write(out / "questions.jsonl", rows(base / "questions.jsonl")
          + [q for q in rows(extra / "questions.jsonl") if q["id"] in ids])
    shutil.copy2(base / "test_questions.jsonl", out / "test_questions.jsonl")

    sessions = rows(out / "sessions.jsonl")
    ex = rows(out / "train.jsonl") + rows(out / "valid.jsonl")
    stats = {"added_questions": dict(per), "examples_train": len(rows(out / "train.jsonl")),
             "examples_valid": len(rows(out / "valid.jsonl")),
             "train_actions": dict(Counter(s["action"] for s in sessions if s["split"] == "train").most_common()),
             "test_actions": dict(Counter(s["action"] for s in sessions if s["split"] == "test").most_common()),
             "examples_by_function": dict(Counter(e["meta"]["function"] for e in ex).most_common()),
             "chars_total": sum(sum(len(m["content"]) for m in e["messages"]) for e in ex)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
