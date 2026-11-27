"""Run a local Ollama model through the harness on the instructor's sample questions (or one given question).

    python training/try_model.py --model fintrex-qwen:7b
    python training/try_model.py --model qwen2.5:7b                  # the base model, for comparison
    python training/try_model.py --model fintrex-qwen:7b --question "THYAO son 20 günde sektörünün gerisinde mi?"
    python training/try_model.py --model qwen2.5:7b --export-only    # rebuild the traces of an earlier run

A smoke test of the trained model, not the evaluation: it shows whether the model follows the harness end to end
(valid calls, evidence, an accepted conclusion). Transcripts go to runs/try_<model>/.

Each question also gets one self-contained trace in runs/try_<model>/traces/ (the "iz kaydı" of the submission):
the model with its Ollama digest and the sampling options (temperature, seed), every model turn with the exact
system and user prompts and the model's reply, every harness step with its timestamp, every tool call with its
arguments (dates included) and output, the evidence, the conclusion attempts and the final answer.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bist_harness.finetune.questions import SAMPLE_QUESTIONS  # noqa: E402
from bist_harness.harness.agent import OllamaClient, auto_review, run_agent  # noqa: E402


def ollama_get(client: OllamaClient, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(client.host + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def model_info(client: OllamaClient) -> dict:
    """The model as Ollama runs it: name, digest (the exact weights), base and adapter, sampling options."""
    show = ollama_get(client, "/api/show", {"model": client.model})
    tags = ollama_get(client, "/api/tags")["models"]
    modelfile = show.get("modelfile", "")
    return {"name": client.model,
            "digest": next((m["digest"] for m in tags if m["name"] == client.model), None),
            "ollama_version": ollama_get(client, "/api/version")["version"],
            "details": show.get("details"),
            "modelfile_from_adapter": [ln for ln in modelfile.splitlines() if ln.startswith(("FROM", "ADAPTER"))],
            "parameters": show.get("parameters"),
            "options": client.options}           # temperature, seed, num_ctx, num_predict of every call


def _json(v):
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            pass
    return v


def trace(out: dict, db: Path, model: dict) -> dict:
    """One self-contained record of a run: the transcript (prompts, replies) and the harness log of the session."""
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    sid = out["analysis_id"]

    def rows(table: str, key: str, order: str) -> list[dict]:
        return [{k: _json(r[k]) for k in r.keys() if k != key}
                for r in con.execute(f"SELECT * FROM {table} WHERE {key} = ? ORDER BY {order}", (sid,))]

    session = rows("sessions", "id", "id")[0]
    rec = {"analysis_id": sid, "question": session["question"], "model": model,
           "started_at": session["created_at"], "finished_at": session["closed_at"],
           "harness": {k: session[k] for k in ("code_version", "data_fingerprint", "as_of", "harness_config")},
           "final": out["final"],
           "model_turns": [{"n": i + 1, "state": t["state"], "seconds": t.get("seconds"),
                            "system_prompt": t["sent"]["messages"][0]["content"],
                            "user_prompt": t["sent"]["messages"][1]["content"],
                            "output_schema": t["sent"].get("format"), "model_reply": t["model_reply"]["content"],
                            "call": t.get("call"), "result_code": t["code"]}
                           for i, t in enumerate(out["transcript"])],
           "steps": rows("steps", "session_id", "seq"),
           "tool_calls": rows("tool_calls", "session_id", "CAST(SUBSTR(call_id, 2) AS INTEGER)"),
           "evidence": rows("evidence", "session_id", "CAST(SUBSTR(eid, 2) AS INTEGER)"),
           "conclusion_attempts": rows("conclusion_attempts", "session_id", "attempt"),
           "metrics": out["metrics"]}
    con.close()
    return rec


def write_trace(out_dir: Path, k: int, out: dict, model: dict) -> Path:
    path = out_dir / "traces" / f"{k:02d}_{out['analysis_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace(out, out_dir / "harness.db", model), ensure_ascii=False, indent=1,
                               default=str), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fintrex-qwen:7b")
    ap.add_argument("--question", default=None)
    ap.add_argument("--export-only", action="store_true", help="write the traces of the runs in summary.json")
    a = ap.parse_args()
    out_dir = ROOT / "runs" / f"try_{a.model.replace(':', '_').replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(a.model)
    model = model_info(client)
    if a.export_only:
        for k, row in enumerate(json.loads((out_dir / "summary.json").read_text(encoding="utf-8")), 1):
            out = json.loads((out_dir / "transcripts" / f"{row['analysis_id']}.json").read_text(encoding="utf-8"))
            print(write_trace(out_dir, k, out, model))
        return 0
    questions = [a.question] if a.question else [q for _, _, q in SAMPLE_QUESTIONS]
    rows = []
    for k, q in enumerate(questions, 1):
        print(f"\n=== {q}", flush=True)
        out = run_agent(q, client, preset="E", db_path=out_dir / "harness.db", review_fn=auto_review(),
                        transcript_dir=out_dir / "transcripts")
        fin, m = out["final"], out["metrics"]
        row = {"question": q, "action": fin.get("educational_analytical_state"),
               "forced": fin.get("forced_by_harness"), "turns": m["llm"]["turns"],
               "invalid_steps": sum((m.get("invalid_steps_by_code") or {}).values()),
               "seconds": m["llm"]["seconds"], "analysis_id": out["analysis_id"],
               "trace": str(write_trace(out_dir, k, out, model).relative_to(ROOT))}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nsummary: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
