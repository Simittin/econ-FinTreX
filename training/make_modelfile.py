"""Write an Ollama Modelfile for the fine-tuned GGUF with EXACTLY the prompt template of the base qwen2.5:7b.

The model was trained on the Qwen2.5 chat format; at inference Ollama builds the prompt from its template. Copying
the base model's template (instead of writing one by hand) keeps training and inference identical, and the base
and fine-tuned models then differ only in their weights.

    ollama pull qwen2.5:7b
    python training/make_modelfile.py --gguf C:/path/fintrex-qwen-q4_k_m.gguf
    ollama create fintrex-qwen:7b -f training/Modelfile
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def ollama(*args: str) -> str:
    try:
        r = subprocess.run(["ollama", *args], capture_output=True, text=True, encoding="utf-8", check=True)
    except FileNotFoundError:
        sys.exit("ollama is not installed (https://ollama.com/download)")
    except subprocess.CalledProcessError as ex:
        sys.exit(f"ollama {' '.join(args)} failed: {ex.stderr.strip()} (run: ollama pull qwen2.5:7b)")
    return r.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the downloaded fine-tuned GGUF file")
    ap.add_argument("--base", default="qwen2.5:7b")
    ap.add_argument("--out", default=str(Path(__file__).with_name("Modelfile")))
    a = ap.parse_args()
    gguf = Path(a.gguf).resolve()
    if not gguf.exists():
        sys.exit(f"{gguf} not found")
    template = ollama("show", a.base, "--template").strip()
    params = [ln.split(None, 1) for ln in ollama("show", a.base, "--parameters").splitlines() if ln.strip()]
    lines = [f"FROM {gguf.as_posix()}", f'TEMPLATE """{template}"""']
    lines += [f"PARAMETER {p[0]} {p[1].strip()}" for p in params if len(p) == 2]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {a.out}; next: ollama create fintrex-qwen:7b -f {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
