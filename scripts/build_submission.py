"""Assemble the submission folder: submission.json (manifest) and its attachments.

    python scripts/build_submission.py --train-out C:/fintrex/aws_out --model fintrex-qwen:7b

--train-out is the downloaded output of training/train_qlora.py (lora/, train_log.json, tokens.json, check.json,
pip_freeze.txt, base_model_revision.txt). Layout written to --out (default submission/, git-ignored):

  submission.json                    manifest: files with SHA-256, base model, hyperparameters, environment
  code.zip                           the repository at HEAD (tools, harness, MCP server, scripts, tests)
  finetune/train.jsonl, valid.jsonl  training data (one harness turn per line)
  finetune/test_questions.jsonl      held-out test questions (never trained on)
  finetune/config.json               hyperparameters, data statistics, training environment and results
  adapter/adapter_model.safetensors  the LoRA adapter (the only model weights submitted)
  adapter/adapter_config.json
  traces/*.json                      one trace per scenario (training/try_model.py --model <fine-tuned>)
  rag/*.json                         knowledge base and source metadata (scripts/build_rag.py, run first)

Items still missing are listed under "pending" in the manifest instead of being invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# set in training/train_qlora.py (SFTConfig / get_peft_model); the variable ones come from train_log.json "args"
FIXED_TRAINING = {"per_device_train_batch_size": 1, "lr_scheduler_type": "cosine", "warmup_ratio": 0.03,
                  "weight_decay": 0.0, "optim": "adamw_8bit", "packing": False, "gradient_checkpointing": "unsloth",
                  "loss": "assistant tokens only (unsloth train_on_responses_only): the model learns the call, "
                          "not the prompt",
                  "chat_template": "Qwen2.5 ChatML (the tokenizer's own template, the one Ollama's qwen2.5 uses)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def versions(pip_freeze: Path) -> dict:
    want = {"unsloth", "torch", "transformers", "trl", "peft", "bitsandbytes", "datasets", "accelerate"}
    out = {}
    for line in pip_freeze.read_text(encoding="utf-8").splitlines():
        name = line.split("==")[0].split(" @ ")[0].strip().lower()
        if name in want:
            out[name] = line.split("==", 1)[1] if "==" in line else line
    return out


def copy(src: Path, dst: Path) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {"file": dst.relative_to(dst.parents[1]).as_posix(), "bytes": dst.stat().st_size, "sha256": sha256(dst)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-out", required=True, help="downloaded training output (lora/, train_log.json, ...)")
    ap.add_argument("--data", default="runs/finetune_final", help="dataset built by build_finetune_data.py")
    ap.add_argument("--model", default="fintrex-qwen:7b", help="Ollama name of the fine-tuned model (traces)")
    ap.add_argument("--environment", default="AWS EC2 g6.2xlarge (1x NVIDIA L4 24 GB, 8 vCPU, 32 GB RAM), "
                    "eu-central-1, Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.7 (Ubuntu 22.04)")
    ap.add_argument("--out", default="submission")
    a = ap.parse_args()
    tr, data, out = Path(a.train_out), ROOT / a.data, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pending = []

    # ---- code
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    subprocess.run(["git", "archive", "--format=zip", "-o", str(out / "code.zip"), "HEAD"], cwd=ROOT, check=True)
    if dirty:
        pending.append("the working tree has uncommitted changes: commit them and rebuild, so code.zip holds them")

    # ---- fine-tuning data and config
    files = {}
    for name in ("train.jsonl", "valid.jsonl", "test_questions.jsonl"):
        f = copy(data / name, out / "finetune" / name)
        f["lines"] = count_lines(out / "finetune" / name)
        files[name] = f
    log = json.loads((tr / "train_log.json").read_text(encoding="utf-8"))
    adapter_cfg = json.loads((tr / "lora" / "adapter_config.json").read_text(encoding="utf-8"))
    tokens = json.loads((tr / "tokens.json").read_text(encoding="utf-8"))
    check = json.loads((tr / "check.json").read_text(encoding="utf-8"))["summary"]
    data_stats = json.loads((data / "stats.json").read_text(encoding="utf-8"))
    eval_loss = [h["eval_loss"] for h in log["history"] if "eval_loss" in h]
    config = {
        "method": "QLoRA (4-bit NF4 base, LoRA adapter trained in 16-bit), Unsloth",
        "training_code": f"training/train_qlora.py (in code.zip, commit {commit[:7]})",
        "hyperparameters": {**{k: log["args"][k] for k in ("base", "max_len", "epochs", "lr", "grad_accum", "rank",
                                                           "keep_advance", "seed", "eval_n") if k in log["args"]},
                            **FIXED_TRAINING,
                            "effective_batch_size": FIXED_TRAINING["per_device_train_batch_size"]
                            * log["args"]["grad_accum"]},
        "lora": {k: adapter_cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "bias", "target_modules",
                                                 "task_type")},
        "data": {"train_examples": tokens["train_examples"], "valid_examples_for_eval_loss": tokens["valid_examples"],
                 "train_tokens": tokens["train_tokens"], "tokens_per_example": tokens["tokens_per_example"],
                 "dropped_too_long": tokens["train_dropped_too_long"], "generation": data_stats,
                 "builder": "scripts/build_finetune_data.py (question bank -> scripted expert through the harness)"},
        "environment": {"hardware": a.environment, "packages": versions(tr / "pip_freeze.txt")},
        "results": {"steps": log.get("step"), "max_steps": log.get("max_steps"), "seconds": log["seconds"],
                    "final_train_loss": [h["loss"] for h in log["history"] if "loss" in h][-1],
                    "eval_loss": eval_loss[-1] if eval_loss else None,
                    "check_greedy_on_validation_turns": check}}
    (out / "finetune" / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")
    files["config.json"] = {"file": "finetune/config.json", "sha256": sha256(out / "finetune" / "config.json")}

    # ---- adapter (the only weights submitted) and the base model
    adapter = {k: copy(tr / "lora" / k, out / "adapter" / k) for k in ("adapter_model.safetensors",
                                                                         "adapter_config.json")}
    revisions = dict(line.split() for line in (tr / "base_model_revision.txt").read_text().splitlines()
                     if len(line.split()) == 2)
    base = {"name": "Qwen/Qwen2.5-7B-Instruct", "version": "Qwen2.5, 7B, Instruct",
            "source": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct",
            "revision": revisions.get("models--Qwen--Qwen2.5-7B-Instruct"),
            "loaded_for_training_as": {"name": adapter_cfg.get("base_model_name_or_path"),
                                       "source": f"https://huggingface.co/{adapter_cfg.get('base_model_name_or_path')}",
                                       "revision": revisions.get("models--unsloth--Qwen2.5-7B-Instruct-bnb-4bit"),
                                       "note": "bitsandbytes 4-bit copy of the same weights (QLoRA)"},
            "inference": {"runtime": "Ollama (local, no network)", "base_model": "qwen2.5:7b",
                          "source": "https://ollama.com/library/qwen2.5:7b",
                          "fine_tuned": f"{a.model}: the adapter merged into the base (16-bit) and quantized to "
                                        "Q4_K_M, the quantization of qwen2.5:7b (training/train_qlora.py, "
                                        "training/make_modelfile.py); Ollama no longer loads separate LoRA adapters"}}

    # ---- traces of the five scenarios
    tdir = ROOT / "runs" / f"try_{a.model.replace(':', '_').replace('/', '_')}" / "traces"
    traces = []
    for p in sorted(tdir.glob("*.json")) if tdir.exists() else []:
        t = json.loads(p.read_text(encoding="utf-8"))
        traces.append({**copy(p, out / "traces" / p.name), "question": t["question"],
                       "model": t["model"]["name"], "model_digest": t["model"]["digest"],
                       "action": (t.get("final") or {}).get("educational_analytical_state")})
    if len(traces) < 5:
        pending.append(f"traces: {len(traces)}/5 scenarios (run training/try_model.py --model {a.model} on the "
                       "instructor's five questions)")
    rag = []
    for p in sorted((out / "rag").glob("*.json")) if (out / "rag").exists() else []:
        kb = json.loads(p.read_text(encoding="utf-8"))
        rag.append({"file": f"rag/{p.name}", "bytes": p.stat().st_size, "sha256": sha256(p),
                    "documents": len(kb["documents"]), "sources": list(kb.get("sources", {}))})
    if not rag:
        pending.append("RAG file: run scripts/build_rag.py, then rebuild")

    manifest = {"project": "FinTreX - Integrated BIST 100 Agentic Financial Analytics Harness (CSE-481)",
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "code": {"archive": {"file": "code.zip", "sha256": sha256(out / "code.zip")},
                         "git_commit": commit, "uncommitted_changes": dirty,
                         "entry_points": {"mcp_server": "mcp_server.py",
                                          "run_a_question": "training/try_model.py --model <ollama model> "
                                                            "--question \"...\"",
                                          "build_training_data": "scripts/build_finetune_data.py",
                                          "train": "training/train_qlora.py"}},
                "base_model": base,
                "adapter": {"format": "PEFT LoRA, safetensors", **adapter},
                "finetune": files,
                "traces": traces,
                "rag": {"builder": "scripts/build_rag.py", "files": rag,
                        "contents": "knowledge_base.json: sources (publisher, URL, point-in-time rule, files with "
                                    "SHA-256), datasets, tool / harness action / MCP descriptions, glossary; "
                                    "news.json: KAP disclosures; company_events.json: financial report "
                                    "publications and capital increases"} if rag else None,
                "pending": pending}
    (out / "submission.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "adapter_sha256": adapter["adapter_model.safetensors"]["sha256"],
                      "traces": len(traces), "pending": pending}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
