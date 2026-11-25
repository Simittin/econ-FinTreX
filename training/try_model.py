"""Run a local Ollama model through the harness on the instructor's sample questions (or one given question).

    python training/try_model.py --model fintrex-qwen:7b
    python training/try_model.py --model qwen2.5:7b                  # the base model, for comparison
    python training/try_model.py --model fintrex-qwen:7b --question "THYAO son 20 günde sektörünün gerisinde mi?"

A smoke test of the trained model, not the evaluation: it shows whether the model follows the harness end to end
(valid calls, evidence, an accepted conclusion). Transcripts go to runs/try_<model>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bist_harness.finetune.questions import SAMPLE_QUESTIONS  # noqa: E402
from bist_harness.harness.agent import OllamaClient, auto_review, run_agent  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fintrex-qwen:7b")
    ap.add_argument("--question", default=None)
    a = ap.parse_args()
    out_dir = ROOT / "runs" / f"try_{a.model.replace(':', '_').replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = [a.question] if a.question else [q for _, _, q in SAMPLE_QUESTIONS]
    client = OllamaClient(a.model)
    rows = []
    for q in questions:
        print(f"\n=== {q}", flush=True)
        out = run_agent(q, client, preset="E", db_path=out_dir / "harness.db", review_fn=auto_review(),
                        transcript_dir=out_dir / "transcripts")
        fin, m = out["final"], out["metrics"]
        row = {"question": q, "action": fin.get("educational_analytical_state"),
               "forced": fin.get("forced_by_harness"), "turns": m["llm"]["turns"],
               "invalid_steps": sum((m.get("invalid_steps_by_code") or {}).values()),
               "seconds": m["llm"]["seconds"], "analysis_id": out["analysis_id"]}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nsummary: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
