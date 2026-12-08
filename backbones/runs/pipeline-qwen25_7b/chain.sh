#!/bin/sh
# Qwen2.5-7B calibration on beast GPU 0: the three gates, both full runs with their
# cache-only replays, then stop. A step that fails or is not ready ends the chain.
cd /home/mtopiwal/disk12/projects/cse576-backbones
P=/home/mtopiwal/disk12/envs/vllm-0.32/bin/python
Q=/home/mtopiwal/disk12/hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
OUT=$PWD/runs/pipeline-qwen25_7b
A="--served-name pipeline-qwen25_7b --tokenizer $Q --revision a09a35458c702b33eeacc393d103063234e8bc28 --port 8732 --out $OUT"
M="--method evidence_map evidence_map_memory"
step() { echo "== $(date "+%F %T %Z") $*"; }
step smoke && $P -u run_pipeline_backbone.py run $A $M --smoke &&
  step smoke-replay && $P -u run_pipeline_backbone.py run $A $M --smoke --replay &&
  step repeat-check && $P -u run_pipeline_backbone.py run $A $M --repeat-check &&
  step full-evidence_map && $P -u run_pipeline_backbone.py run $A --method evidence_map &&
  step replay-evidence_map && $P -u run_pipeline_backbone.py run $A --method evidence_map --replay &&
  step full-evidence_map_memory && $P -u run_pipeline_backbone.py run $A --method evidence_map_memory &&
  step replay-evidence_map_memory && $P -u run_pipeline_backbone.py run $A --method evidence_map_memory --replay
echo "== chain exit $?"
step stop
$P run_pipeline_backbone.py stop --out $OUT
step done
