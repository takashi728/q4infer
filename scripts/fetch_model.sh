#!/usr/bin/env bash
set -euo pipefail
dest=${1:-models}
quant=${2:-AD-IQ4_XS}
name=Qwen4-35B-A3B-Uncensored
repo=AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
hf download "$repo" "$name-$quant-00001-of-00002.gguf" "$name-$quant-00002-of-00002.gguf" "$name-Repair-LoRA.gguf" --local-dir "$dest"
