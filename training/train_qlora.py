"""QLoRA fine-tuning of Qwen2.5-7B-Instruct on harness turns, then export to GGUF Q4_K_M for Ollama.

Runs on a CUDA GPU with >= 24 GB (AWS g5.2xlarge / g6.2xlarge); setup: setup_ec2.sh.

    python train_qlora.py --data data --out out                  # data/train.jsonl, data/valid.jsonl
    python train_qlora.py --data data --out out --epochs 2 --keep-advance 0.5
    python train_qlora.py --data data --out out --max-hours 5                       # session 1 (Kaggle: 12 h max)
    python train_qlora.py --data data --out out --max-hours 5 --resume prev/out/ckpt  # session 2, 3, ...

Input: the JSONL written by scripts/build_finetune_data.py, one example per line:
{"messages": [system, user, assistant], "meta": {...}}. The system and user messages are exactly what the model
receives through the harness (function catalogue included); the assistant message is the expert's call. The loss
is computed on the assistant tokens only.

Output (in --out): lora/ (adapter), gguf/*.gguf (merged model, Q4_K_M = the quantization of Ollama's qwen2.5:7b),
tokens.json (real token counts), check.json (greedy answers on validation examples), train_log.json,
pip_freeze.txt.
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import subprocess
import sys
import time
from pathlib import Path


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def thin_advance(rows: list[dict], keep: float, seed: int) -> list[dict]:
    """Keep a share of the plain `advance` turns (a third of all turns; they teach little after a few hundred)."""
    if keep >= 1:
        return rows
    rng = random.Random(seed)
    return [r for r in rows if r["meta"].get("function") != "advance" or r["meta"].get("recovery")
            or rng.random() < keep]


def percentile(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def latest_checkpoint(path: str | None) -> str | None:
    """The checkpoint-N directory with the highest N under path (path itself if it is one)."""
    if not path:
        return None
    p = Path(path)
    if p.name.startswith("checkpoint-"):
        return str(p)
    found = sorted((c for c in p.rglob("checkpoint-*") if c.is_dir()), key=lambda c: int(c.name.split("-")[-1]))
    if not found:
        raise SystemExit(f"no checkpoint-* directory under {p}")
    return str(found[-1])


def lora_gguf(out: Path, lc: Path) -> None:
    """The adapter alone as GGUF (out/fintrex-lora-f16.gguf), for Ollama's `FROM qwen2.5:7b` + `ADAPTER`: the
    submission holds only the adapter, so this runs exactly what is submitted. A failure here does not stop the
    run (the merged GGUF still follows)."""
    try:
        if not (lc / "convert_lora_to_gguf.py").exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(lc)],
                           check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"],
                       check=True)
        subprocess.run([sys.executable, str(lc / "convert_lora_to_gguf.py"), str(out / "lora"),
                        "--base-model-id", "Qwen/Qwen2.5-7B-Instruct", "--outtype", "f16",
                        "--outfile", str(out / "fintrex-lora-f16.gguf")], check=True)
        print(f"LoRA GGUF: {out / 'fintrex-lora-f16.gguf'}", flush=True)
    except (subprocess.CalledProcessError, OSError) as ex:
        print(f"LoRA GGUF export failed ({type(ex).__name__}: {ex}); convert out/lora later", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--base", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--keep-advance", type=float, default=1.0, help="share of plain advance turns kept")
    ap.add_argument("--check", type=int, default=40, help="validation examples answered greedily after training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-n", type=int, default=150, help="validation examples used for the eval loss")
    ap.add_argument("--max-hours", type=float, default=0, help="save a checkpoint and stop after this many hours "
                    "of training (0 = no limit); the next session continues with --resume")
    ap.add_argument("--resume", default=None, help="checkpoint directory, or a directory holding checkpoint-N "
                    "directories (the latest is used), of a previous session")
    ap.add_argument("--no-gguf", action="store_true")
    ap.add_argument("--gguf-dir", default=None, help="work directory of the GGUF export (~35 GB of intermediate "
                    "files; on Kaggle use /tmp/gguf, the output directory holds only 20 GB)")
    ap.add_argument("--llama-cpp", default=str(Path.home() / "llama.cpp"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pip_freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                       text=True).stdout)
    from unsloth import FastLanguageModel, is_bf16_supported      # noqa: I001  (unsloth must come first)
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback

    class StopAfter(TrainerCallback):
        """Save a checkpoint and stop once --max-hours of training have passed (a Kaggle session lasts 12 h)."""
        def __init__(self, seconds: float):
            self.seconds, self.t0 = seconds, time.time()

        def on_step_end(self, args, state, control, **kw):
            if time.time() - self.t0 > self.seconds:
                control.should_save = control.should_training_stop = True

    resume = latest_checkpoint(a.resume)
    model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=a.max_len, load_in_4bit=True, dtype=None)

    # ---- data: the chat template of the model itself (the same Qwen2.5 ChatML that Ollama's qwen2.5 uses)
    train_rows = thin_advance(load(Path(a.data) / "train.jsonl"), a.keep_advance, a.seed)
    valid_rows = load(Path(a.data) / "valid.jsonl")
    eval_rows = random.Random(a.seed).sample(valid_rows, min(a.eval_n, len(valid_rows)))

    def encode(rows):
        texts, lens, dropped = [], [], 0
        for r in rows:
            text = tok.apply_chat_template(r["messages"], tokenize=False)
            n = len(tok(text, add_special_tokens=False).input_ids)
            if n > a.max_len:
                dropped += 1
                continue
            texts.append(text)
            lens.append(n)
        return texts, lens, dropped

    tr_text, tr_len, tr_drop = encode(train_rows)
    va_text, va_len, va_drop = encode(eval_rows)
    tokens = {"train_examples": len(tr_text), "train_dropped_too_long": tr_drop, "train_tokens": sum(tr_len),
              "valid_examples": len(va_text), "valid_dropped_too_long": va_drop,
              "tokens_per_example": {"mean": round(sum(tr_len) / max(1, len(tr_len))), "p50": percentile(tr_len, .5),
                                     "p95": percentile(tr_len, .95), "max": max(tr_len, default=0)}}
    (out / "tokens.json").write_text(json.dumps(tokens, indent=1))
    print(json.dumps(tokens, indent=1), flush=True)

    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed)

    # SFTConfig argument names differ between TRL versions; pass each under the name this version knows
    params = set(inspect.signature(SFTConfig.__init__).parameters)
    cfg = dict(output_dir=str(out / "ckpt"), per_device_train_batch_size=1, gradient_accumulation_steps=a.grad_accum,
               num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
               weight_decay=0.0, logging_steps=5, save_strategy="steps", save_steps=50, save_total_limit=1,
               optim="adamw_8bit", seed=a.seed,
               bf16=is_bf16_supported(), fp16=not is_bf16_supported(), report_to="none",
               dataset_text_field="text", packing=False)
    cfg["max_seq_length" if "max_seq_length" in params else "max_length"] = a.max_len
    cfg["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch" if va_text else "no"
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=Dataset.from_dict({"text": tr_text}),
                         eval_dataset=Dataset.from_dict({"text": va_text}) if va_text else None,
                         args=SFTConfig(**{k: v for k, v in cfg.items() if k in params}),
                         callbacks=[StopAfter(a.max_hours * 3600)] if a.max_hours else None)
    # loss on the assistant answer only (the call); the prompt (rules, catalogue, observation) is context
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    step, steps = trainer.state.global_step, trainer.state.max_steps
    log = {"seconds": round(time.time() - t0), "resumed_from": resume, "step": step, "max_steps": steps,
           "finished": step >= steps, "metrics": result.metrics, "history": trainer.state.log_history,
           "args": vars(a)}
    (out / "train_log.json").write_text(json.dumps(log, indent=1, default=str))
    print(f"trained in {log['seconds']} s, step {step}/{steps}: {result.metrics}", flush=True)
    if step < steps:
        print(f"STOPPED after --max-hours {a.max_hours} at step {step}/{steps}; the checkpoint is in {out / 'ckpt'}. "
              f"Start the next session with --resume pointing at it.", flush=True)
        return 0
    model.save_pretrained(str(out / "lora"))
    tok.save_pretrained(str(out / "lora"))
    if not a.no_gguf:
        lora_gguf(out, Path(a.llama_cpp))

    # ---- quick check: greedy answers on validation turns (no constrained decoding here, Ollama adds it)
    FastLanguageModel.for_inference(model)
    rows = random.Random(a.seed).sample(valid_rows, min(a.check, len(valid_rows)))
    checks, ok_json, ok_name, ok_exact = [], 0, 0, 0
    for r in rows:
        prompt = tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**ids, max_new_tokens=700, do_sample=False)
        text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        want = json.loads(r["messages"][2]["content"])
        try:
            got = json.loads(text)
            ok_json += 1
            ok_name += got.get("name") == want["name"]
            ok_exact += got == want
        except ValueError:
            got = None
        checks.append({"state": r["meta"]["state"], "want": want, "got": got if got is not None else text[:400]})
    summary = {"n": len(rows), "valid_json": ok_json, "same_function": ok_name, "exact": ok_exact}
    (out / "check.json").write_text(json.dumps({"summary": summary, "answers": checks}, indent=1, ensure_ascii=False))
    print("check:", summary, flush=True)

    if a.no_gguf:
        return 0
    # ---- GGUF Q4_K_M (the quantization of Ollama's qwen2.5:7b, so a comparison measures the fine-tuning only)
    work = Path(a.gguf_dir) if a.gguf_dir else out / "gguf"
    work.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained_gguf(str(work), tok, quantization_method="q4_k_m")
    except Exception as ex:                      # fall back to llama.cpp by hand
        print(f"unsloth GGUF export failed ({type(ex).__name__}: {ex}); using llama.cpp directly", flush=True)
        lc = Path(a.llama_cpp)
        quantize = lc / "build" / "bin" / "llama-quantize"
        if not quantize.exists():
            if not lc.exists():
                subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(lc)],
                               check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"],
                           check=True)
            subprocess.run(["cmake", "-S", str(lc), "-B", str(lc / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"],
                           check=True)
            subprocess.run(["cmake", "--build", str(lc / "build"), "--target", "llama-quantize", "-j", "4"],
                           check=True)
        merged = work / "merged"
        model.save_pretrained_merged(str(merged), tok, save_method="merged_16bit")
        f16 = work / "fintrex-qwen-f16.gguf"
        subprocess.run([sys.executable, str(lc / "convert_hf_to_gguf.py"), str(merged), "--outfile", str(f16),
                        "--outtype", "f16"], check=True)
        subprocess.run([str(quantize), str(f16), str(work / "fintrex-qwen-q4_k_m.gguf"), "Q4_K_M"], check=True)
        f16.unlink()
    dirs = [d for d in (work, Path(f"{work}_gguf")) if d.exists()]   # unsloth writes to <dir>_gguf
    q4 = [p for d in dirs for p in d.rglob("*.gguf") if "q4_k_m" in p.name.lower()]
    if not q4:
        print("no Q4_K_M GGUF found in", dirs, [str(p) for d in dirs for p in d.rglob("*.gguf")], flush=True)
        return 1
    final = out / "fintrex-qwen-q4_k_m.gguf"
    if q4[0].resolve() != final.resolve():
        import shutil
        shutil.copy2(q4[0], final)
    print(f"GGUF: {final} ({final.stat().st_size / 1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
