#!/usr/bin/env bash
# One-time setup of a GPU instance (AWS "Deep Learning OSS Nvidia Driver AMI GPU PyTorch", Ubuntu 22.04).
# Installs Unsloth (QLoRA) in its own venv and builds llama.cpp's quantizer for the GGUF export.
#   bash setup_ec2.sh
set -euo pipefail

nvidia-smi                                   # the GPU must be visible; stop here if it is not

sudo apt-get update -y
sudo apt-get install -y build-essential cmake git curl libcurl4-openssl-dev python3-venv

python3 -m venv ~/ft
source ~/ft/bin/activate
pip install -U pip wheel
pip install unsloth datasets                 # pulls torch, transformers, trl, peft, bitsandbytes

# llama.cpp: HF -> GGUF conversion and Q4_K_M quantization (CPU build is enough for both)
if [ ! -d ~/llama.cpp ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp ~/llama.cpp
fi
pip install gguf sentencepiece protobuf
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build ~/llama.cpp/build --target llama-quantize -j "$(nproc)"

python -c "import torch, unsloth; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "setup done: source ~/ft/bin/activate && python train_qlora.py --data data --out out"
