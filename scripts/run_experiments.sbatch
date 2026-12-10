#!/usr/bin/env bash
#SBATCH --job-name=rag-experiments
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --time=12:00:00

# Every experiment, in order of priority, on one model server (src/experiments.py).
# Resumable: if the job ends before the plan does, the next one continues where it stopped.
#
#     job=$(sbatch --parsable -o runs/experiments-%j.log scripts/run_experiments.sbatch /path/to/env/bin/python)
#
# A second job, queued now, that starts when the first ends and continues its work:
#
#     sbatch -d afterany:${job%%;*} -o runs/experiments-%j.log scripts/run_experiments.sbatch /path/to/env/bin/python

set -uo pipefail
if [[ $# -ne 1 ]]; then
    printf 'Usage: %s PYTHON_EXECUTABLE\n' "$0" >&2
    exit 2
fi

cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
model_dir="${RAG_MODEL_DIR:-models/Qwen2.5-72B-Instruct-AWQ}"  # as src/interface.py finds it
if [[ ! -d "$model_dir" ]]; then
    printf 'Model directory is missing: %s\n' "$model_dir" >&2
    exit 2
fi
export LLM_LOG_FILE="$PWD/logs/experiments-vllm-${SLURM_JOB_ID:-manual}.log"
if [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    export LLM_PORT="${LLM_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
fi

if ! "$1" -c "import openai" 2>/dev/null; then
    printf '%s cannot import openai; pass the python of the environment the project is installed in\n' "$1" >&2
    exit 2
fi
"$1" -m src.experiments --list
# The runner exits early only if the model server stops; then it starts again, up to three times.
for attempt in 1 2 3; do
    "$1" -m src.experiments && exit 0
    printf '\nRunner stopped (attempt %s); restarting.\n' "$attempt"
done
exit 1
