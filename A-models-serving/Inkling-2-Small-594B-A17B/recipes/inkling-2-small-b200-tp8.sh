#!/usr/bin/env bash
# Inkling 2 Small (NVFP4) on eight B200s: TP8 attention, EP8 experts, full
# 1,048,576-token context. Shell version of inkling-2-small-b200-tp8.yaml, for a
# machine you run yourself instead of Modal. NOT YET TESTED; not an upstream
# configuration.
#
# Runs the TP8 shape of upstream's two GB200 trays on one 8-GPU machine, so all
# GPU traffic stays on NVLink. Weights take about 49 GB per GPU, leaving roughly
# 95 GiB per B200 for KV cache. If vLLM reports too little KV cache for 1M,
# set MAX_MODEL_LEN=524288.
#
# Needs vLLM 0.35.0+ (the nightly build until it is released, CUDA 13.2):
# see ../INSTALL-VLLM-CUDA.md.
#
#   bash recipes/inkling-2-small-b200-tp8.sh
#   DRY_RUN=1 bash recipes/inkling-2-small-b200-tp8.sh     # print the command only
#
# Optional environment:
#   VLLM_API_KEY     bearer token clients must send (vLLM reads it itself)
#   PORT, HOST       default 8000 and 0.0.0.0
#   MAX_MODEL_LEN    default 1048576
#   SPEC_DECODING=0  turn DSpark off
#   TOOL_CALLING=0   turn off the inkling tool-call parser (on by default;
#                    opt-in upstream: unit-tested, not benchmarked end to end)
set -euo pipefail

NAME=inkling-2-small-b200-tp8
MODEL=thinkingmachines/Inkling-2-Small
REVISION=885d78bfca61a7e9a498e33cfa7ad35850533b8c
TP=8  # also the expert-parallel size for this model; no extra flag needed

MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
PORT=${PORT:-8000}
HOST=${HOST:-0.0.0.0}
SPEC_DECODING=${SPEC_DECODING:-1}
TOOL_CALLING=${TOOL_CALLING:-1}

# Upstream's two-node TP8 commands leave out --max-num-seqs and
# --enable-batch-sharded-sampling; its single-node commands use them, and this
# is a single node.
args=(
  --tensor-parallel-size "$TP"
  --max-num-seqs 256
  --enable-batch-sharded-sampling
  --reasoning-parser inkling
)
if [[ "$TOOL_CALLING" == 1 ]]; then
  args+=(--enable-auto-tool-choice --tool-call-parser inkling)
fi
if [[ "$SPEC_DECODING" == 1 ]]; then
  # DSpark ships in the main checkpoint, so no draft model is named.
  args+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
fi
args+=(
  --max-model-len "$MAX_MODEL_LEN"
  --revision "$REVISION"
  --served-model-name "$NAME" "$MODEL"
  --host "$HOST" --port "$PORT"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' vllm serve "$MODEL" "${args[@]}"; echo
  exit 0
fi

if ! command -v nvidia-smi >/dev/null; then
  echo "error: nvidia-smi not found; this needs a machine with NVIDIA GPUs and drivers" >&2
  exit 1
fi
gpus=$(nvidia-smi -L | wc -l)
if (( gpus < TP )); then
  echo "error: TP$TP needs $TP GPUs, this machine has $gpus" >&2
  exit 1
fi
if [[ -z "${VLLM_API_KEY:-}" ]]; then
  echo "warning: VLLM_API_KEY is not set; the server accepts requests without a key" >&2
fi

exec vllm serve "$MODEL" "${args[@]}"
