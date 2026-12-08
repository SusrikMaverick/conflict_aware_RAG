#!/bin/sh
# One backbone's run against its live server (started with `serve`): the smoke, its
# replay and the repeat check for both methods; then, only if all three are ready,
# each method's full run and its cache-only replay; then stop the server. A step that
# fails or is not ready ends the chain (the runner also refuses a full run before
# its gates pass). Start it detached, from this folder, with P naming the Python of
# the environment that has vLLM and CONFLICT_AWARE_RAG set (README.md, Settings):
#   P=/path/to/python setsid nohup sh chain.sh KEY SNAPSHOT REVISION PORT \
#     > runs/pipeline-KEY/full.log 2>&1 < /dev/null &
# WORKERS=N before `sh` sets the full runs' requests at a time (run's default: 4).
set -u
key=$1 snapshot=$2 revision=$3 port=$4
cd "$(dirname "$0")"
P=${P:?set P to the Python of the environment that has vLLM}
: "${CONFLICT_AWARE_RAG:?set CONFLICT_AWARE_RAG to a clone of the team repository}"
W=${WORKERS:+--workers $WORKERS}
OUT=$PWD/runs/pipeline-$key
A="--served-name pipeline-$key --tokenizer $snapshot --revision $revision"
A="$A --port $port --out $OUT"
M="--method evidence_map evidence_map_memory"
step() { echo "== $(date "+%F %T %Z") $*"; }
step smoke && $P -u run_pipeline_backbone.py run $A $M --smoke &&
  step smoke-replay && $P -u run_pipeline_backbone.py run $A $M --smoke --replay &&
  step repeat-check && $P -u run_pipeline_backbone.py run $A $M --repeat-check &&
  step full-evidence_map &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map $W &&
  step replay-evidence_map &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map --replay &&
  step full-evidence_map_memory &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map_memory $W &&
  step replay-evidence_map_memory &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map_memory --replay
echo "== chain exit $?"
step stop
$P run_pipeline_backbone.py stop --out $OUT
step done
