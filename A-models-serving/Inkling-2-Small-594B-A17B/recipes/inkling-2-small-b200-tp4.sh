#!/usr/bin/env bash
# Inkling 2 Small (NVFP4) on four B200s: TP4 attention, EP4 experts,
# 262,144-token context. Shell version of inkling-2-small-b200-tp4.yaml, for a
# machine you run yourself instead of Modal. NOT YET TESTED.
#
# Same shape as one GB200 tray, the configuration upstream verified with DSpark
# and the reasoning parser for contexts up to 262,144 tokens. A 1M-token context
# does not fit at TP4; use inkling-2-small-b200-tp8.sh for that.
#
# Needs vLLM 0.35.0+ (the nightly build until it is released, CUDA 13.2):
# see ../INSTALL-VLLM-CUDA.md.
#
#   bash recipes/inkling-2-small-b200-tp4.sh
#   DRY_RUN=1 bash recipes/inkling-2-small-b200-tp4.sh     # print the command only
#
# Optional environment:
#   VLLM_API_KEY     bearer token clients must send (vLLM reads it itself)
#   PORT, HOST       default 8000 and 0.0.0.0
#   MAX_MODEL_LEN    default 262144; 131072 leaves room for about twice as many
#                    full-length requests
#   SPEC_DECODING=0  turn DSpark off
#   TOOL_CALLING=0   turn off the inkling tool-call parser (on by default;
#                    opt-in upstream: unit-tested, not benchmarked end to end)
set -euo pipefail

NAME=inkling-2-small-b200-tp4
MODEL=thinkingmachines/Inkling-2-Small
REVISION=885d78bfca61a7e9a498e33cfa7ad35850533b8c
TP=4  # also the expert-parallel size for this model; no extra flag needed

MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
PORT=${PORT:-8000}
HOST=${HOST:-0.0.0.0}
SPEC_DECODING=${SPEC_DECODING:-1}
TOOL_CALLING=${TOOL_CALLING:-1}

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
  # Probabilistic drafting accepts 15-25% more tokens than greedy at temperature 1.0.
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
