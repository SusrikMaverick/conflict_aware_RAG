#!/usr/bin/env bash
#SBATCH --job-name=rag-evidence-variant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --time=04:00:00

set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: %s VARIANT PYTHON_EXECUTABLE [DOCUMENT_NOTES_RUN]\n' "$0" >&2
    exit 2
fi
if [[ $# -eq 3 && "$1" != subject-first ]]; then
    printf 'Only subject-first takes a saved document-notes run.\n' >&2
    exit 2
fi

case "$1" in
    entity) variant=(--mode forced --near-copy-entity-check) ;;
    disagree) variant=(--mode disagree) ;;
    combined-review|document-notes|missing-answers|opposing-evidence|subject-first)
        variant=(--mode forced --experiment "$1") ;;
    *) printf 'Unknown Evidence-Map variant: %s\n' "$1" >&2; exit 2 ;;
esac
if [[ $# -eq 3 ]]; then
    variant+=(--document-notes-run "$3")
fi

cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
sol_dir="/scratch/$USER/conflict_aware_RAG"
export RAG_MODEL_DIR="${RAG_MODEL_DIR:-$sol_dir/models/Qwen2.5-72B-Instruct-AWQ}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$sol_dir/cache/vllm}"
if [[ ! -d "$RAG_MODEL_DIR" ]]; then
    printf 'Model directory is missing: %s\n' "$RAG_MODEL_DIR" >&2
    exit 2
fi
export LLM_LOG_FILE="$PWD/logs/$1-vllm-${SLURM_JOB_ID:-manual}.log"
if [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    export LLM_PORT="${LLM_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
fi

"$2" - <<'PY'
import sys

from src.ramdocs import load

rows, _ = load()
if len(rows) != 500:
    sys.exit(f"Expected all 500 RAMDocs questions, found {len(rows)}.")
PY
exec "$2" -m src.benchmark_ramdocs_pipeline --backend vllm "${variant[@]}"
