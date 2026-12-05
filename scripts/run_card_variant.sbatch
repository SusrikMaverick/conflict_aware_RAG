#!/usr/bin/env bash
#SBATCH --job-name=rag-card-variant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100:1
#SBATCH --time=04:00:00

set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
    printf 'Usage: %s quotes|random PREVIOUS_RUN NEW_RUN PYTHON_EXECUTABLE [SAMPLE_SEED]\n' "$0" >&2
    exit 2
fi

variant="$1"
previous="$2"
out="$3"
python_bin="$4"
cd -- "${SLURM_SUBMIT_DIR:-$PWD}"

case "$variant" in
    quotes)
        if [[ $# -ne 4 ]]; then
            printf 'A sample seed applies only to the random variant.\n' >&2
            exit 2
        fi
        variant_args=(--cards "$previous/d-cards" --card-view quotes)
        ;;
    random)
        variant_args=(--cards "$previous/c-cards" --random-card-counts-from "$previous/d-cards"
                      --card-sample-seed "${5:-576}")
        ;;
    *) printf 'Expected a variant of quotes or random.\n' >&2; exit 2 ;;
esac

bundle="${RAMDOCS_BUNDLE:-$previous/inputs/RAMDocs_Reproducible_Package.zip}"
control="$previous/d-answers"
config_lines=$("$python_bin" - "$control/manifest.json" "$previous/d-cards/manifest.json" <<'PY'
import json
from pathlib import Path
import sys

from src.compare import generation_settings, digest, PROMPT
from src.experiment_report import fingerprint

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if (manifest.get("status") != "complete" or manifest.get("card_variant") != "D"
        or manifest.get("subset") or manifest.get("questions") != 500):
    sys.exit("Use a completed, full 500-question D answer run as the control.")
if manifest["card_source"]["manifest_sha256"] != fingerprint(Path(sys.argv[2])):
    sys.exit("The reviewed cards must be the ones used in the D answer run.")
if (manifest["prompt_template_sha256"] != digest(PROMPT.encode("utf-8"))
        or manifest["scorer_source_sha256"] != fingerprint(Path("src/eval.py"))):
    sys.exit("The D control used a different answer prompt or scorer.")
settings = manifest["generation"]
if settings != generation_settings(settings["max_tokens"], settings["seed"]):
    sys.exit("The saved D decoding settings do not match this runner's settings.")
model = manifest["final_model"]
if not Path(model).is_dir():
    sys.exit(f"The D control's model directory is missing: {model}")
print(model)
print(settings["max_tokens"])
print(settings["seed"])
print(manifest["workers"])
PY
)
config=()
while IFS= read -r line; do
    config+=("$line")
done <<< "$config_lines"
generation=(--model "${config[0]}" --max-tokens "${config[1]}" --seed "${config[2]}" --workers "${config[3]}")

plan=$("$python_bin" -m src.compare --bundle "$bundle" --only-cards \
    "${variant_args[@]}" "${generation[@]}" --dry-run)
printf '%s\n' "$plan"
"$python_bin" - "$plan" <<'PY'
import json
import sys

plan = json.loads(sys.argv[1])
if plan["validated_questions"] != 500 or plan["available_questions"] != 500:
    sys.exit("Expected all 500 RAMDocs questions.")
PY

mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
export LLM_LOG_FILE="$out/vllm.log"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/scratch/$USER/conflict_aware_RAG/cache/vllm}"
if [[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    export LLM_PORT="${LLM_PORT:-$((20000 + SLURM_JOB_ID % 20000))}"
fi

"$python_bin" -m src.compare --bundle "$bundle" --only-cards "${variant_args[@]}" "${generation[@]}" --out "$out/answers"
"$python_bin" -m src.experiment_report --pair "$control" "$out/answers" --out "$out/comparison"
