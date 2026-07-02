#!/bin/bash
# g4-warp Champion Configuration — 2.11x speedup
# Locked in: 2026-07-02
#
# Hardware: RTX 3060 12GB, Ryzen 1700x (8C/16T), 96GB DDR4
# Base:     Ollama gemma4:12b = 34.5 tok/s (1.0x)
# Champion: 72.7 tok/s average (2.11x)
#
# Usage:
#   ./bench/run_champion.sh [PORT]
#   Then: curl http://localhost:$PORT/v1/chat/completions ...

PORT=${1:-8100}

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

exec "$PROJECT_DIR/llama.cpp/build/bin/llama-server" \
  -m "$PROJECT_DIR/models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf" \
  -md "$PROJECT_DIR/models/MTP/gemma-4-12B-it-Q4_0-MTP.gguf" \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  -ngl 99 -ngld 4 \
  -fa on \
  -t 8 \
  -c 2048 \
  --swa-full \
  --port "$PORT" \
  --log-disable