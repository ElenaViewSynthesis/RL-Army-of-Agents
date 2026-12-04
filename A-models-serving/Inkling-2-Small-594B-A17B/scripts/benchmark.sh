#!/usr/bin/env bash
# Benchmarks for Inkling 2 Small with `vllm bench serve`, against a running
# server: one started with a recipe's .sh script, or a Modal deployment. Same
# commands as the serve.py benchmark function (`BENCH=<name> RECIPE=<recipe>
# python serve.py` prints one; `BENCH=list` describes them all).
#
# Every benchmark goes through the chat endpoint, so the server applies the chat
# template and the reasoning parser. DSpark acceptance depends on the prompts
# and the sampling temperature: random-token prompts accept almost nothing, so
# trust the realistic-text benchmarks for speculative decoding.
#
# Needs vLLM installed on this machine (Linux): see ../INSTALL-VLLM-CUDA.md.
#
#   bash scripts/benchmark.sh                              # speed-1k on http://localhost:8000
#   BENCH=spec-bench bash scripts/benchmark.sh
#   URL=https://<workspace>--vllm-<recipe>-serve.<region>.modal.run bash scripts/benchmark.sh
#   DRY_RUN=1 BENCH=images bash scripts/benchmark.sh       # print the command only
#
# BENCH (default speed-1k, upstream's benchmark):
#   speed-1k, speed-2k, speed-8k, speed-16k, speed-32k
#                      SPEED-Bench throughput split at ~1K to ~32K input tokens, 1K out
#   speed-qualitative  SPEED-Bench qualitative split: 880 prompts over 11 domains
#   spec-bench         Spec-Bench: 480 questions, the classic speculative-decoding benchmark
#   sharegpt           ShareGPT: real user conversations (downloads a 673 MB file)
#   random             random tokens, 1K in / 1K out: raw decode speed, DSpark's worst case
#   prefix-cache       8 shared 4K-token prefixes with different endings: prefix caching
#   images             one synthetic image plus 512 random tokens: image-encoder throughput
#   vision-arena       VisionArena-Chat: real user questions about real images
#
# Optional environment:
#   URL              server base URL, default http://localhost:8000
#   VLLM_API_KEY     the server's key, if it has one (sent as $OPENAI_API_KEY)
#   MAX_CONCURRENCY  default 16
#   NUM_PROMPTS      default depends on the benchmark
#   TEMPERATURE      sampling temperature sent with every request (default: the server's)
#   RESULT_DIR       also save the result JSON here
#   DATA_DIR         where downloaded dataset files are kept, default ~/.cache/inkling-bench
set -euo pipefail

BENCH=${BENCH:-speed-1k}
URL=${URL:-http://localhost:8000}
MODEL=thinkingmachines/Inkling-2-Small  # served as an alias; the tokenizer is loaded by it
MAX_CONCURRENCY=${MAX_CONCURRENCY:-16}
DATA_DIR=${DATA_DIR:-$HOME/.cache/inkling-bench}

download_url=""
dataset_file=""
speed_bench() {
  dataset=(--dataset-name speed_bench --speed-bench-dataset-subset "$1" --speed-bench-output-len 1024)
}

case "$BENCH" in
  speed-1k)  speed_bench throughput_1k;  prompts=64 ;;
  speed-2k)  speed_bench throughput_2k;  prompts=64 ;;
  speed-8k)  speed_bench throughput_8k;  prompts=64 ;;
  speed-16k) speed_bench throughput_16k; prompts=32 ;;
  speed-32k) speed_bench throughput_32k; prompts=32 ;;
  speed-qualitative) speed_bench qualitative; prompts=128 ;;
  spec-bench)
    download_url=https://raw.githubusercontent.com/hemingkx/Spec-Bench/refs/heads/main/data/spec_bench/question.jsonl
    dataset_file=$DATA_DIR/spec_bench_question.jsonl
    dataset=(--dataset-name spec_bench --dataset-path "$dataset_file" --spec-bench-output-len 1024)
    prompts=128 ;;
  sharegpt)
    download_url=https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
    dataset_file=$DATA_DIR/ShareGPT_V3_unfiltered_cleaned_split.json
    dataset=(--dataset-name sharegpt --dataset-path "$dataset_file")
    prompts=256 ;;
  random)
    dataset=(--dataset-name random --random-input-len 1024 --random-output-len 1024)
    prompts=64 ;;
  prefix-cache)
    dataset=(--dataset-name prefix_repetition
             --prefix-repetition-prefix-len 4096 --prefix-repetition-suffix-len 512
             --prefix-repetition-num-prefixes 8 --prefix-repetition-output-len 256)
    prompts=64 ;;
  images)
    dataset=(--dataset-name random-mm --random-input-len 512 --random-output-len 256
             --random-mm-base-items-per-request 1
             --random-mm-limit-mm-per-prompt '{"image": 1, "video": 0}')
    prompts=64 ;;
  vision-arena)
    dataset=(--dataset-name hf --dataset-path lmarena-ai/VisionArena-Chat
             --hf-split train --hf-output-len 512)
    prompts=128 ;;
  *)
    echo "error: unknown BENCH '$BENCH'; choose from: speed-1k speed-2k speed-8k speed-16k" \
         "speed-32k speed-qualitative spec-bench sharegpt random prefix-cache images vision-arena" >&2
    exit 1 ;;
esac
NUM_PROMPTS=${NUM_PROMPTS:-$prompts}

args=(
  --backend openai-chat --endpoint /v1/chat/completions
  --base-url "${URL%/}"
  --model "$MODEL"
  "${dataset[@]}"
  --max-concurrency "$MAX_CONCURRENCY" --num-prompts "$NUM_PROMPTS"
)
if [[ -n "${TEMPERATURE:-}" ]]; then
  args+=(--temperature "$TEMPERATURE")
fi
if [[ -n "${RESULT_DIR:-}" ]]; then
  args+=(--save-result --result-dir "$RESULT_DIR"
         --result-filename "inkling-2-small-$BENCH-$(date -u +%Y%m%d-%H%M%S).json")
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' vllm bench serve "${args[@]}"; echo
  exit 0
fi

if ! command -v vllm >/dev/null; then
  echo "error: vllm not found; install it first (see INSTALL-VLLM-CUDA.md)" >&2
  exit 1
fi
if [[ -n "$download_url" && ! -s "$dataset_file" ]]; then
  echo "downloading $download_url" >&2
  mkdir -p "$DATA_DIR"
  curl -fL --retry 3 -o "$dataset_file.partial" "$download_url"
  mv "$dataset_file.partial" "$dataset_file"
fi
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  export OPENAI_API_KEY="$VLLM_API_KEY"  # vllm bench sends it as the bearer token
fi

exec vllm bench serve "${args[@]}"
