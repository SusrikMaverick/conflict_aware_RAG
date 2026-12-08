#!/bin/sh
# Llama-3.3-70B FP8: both full runs and their cache-only replays on the relaunched
# server, under Mo's waiver of over_3pct_replies_unreadable (2026-11-26, "run it"),
# then stop. The smoke, its replay and the repeat check are the first launch's.
set -u
cd /home/mtopiwal/disk12/projects/cse576-backbones
P=/home/mtopiwal/disk12/envs/vllm-0.32/bin/python
K=llama33_70b_fp8 R=f50dbad2c84590ca17dc51e207c34321b65ff14b
S=/mnt/disk20/user/mtopiwal/hf_home/hub/models--RedHatAI--Llama-3.3-70B-Instruct-FP8-dynamic/snapshots/$R
OUT=$PWD/runs/pipeline-$K
A="--served-name pipeline-$K --tokenizer $S --revision $R --port 8732 --out $OUT"
ACC="--accept-readiness over_3pct_replies_unreadable"
step() { echo "== $(date "+%F %T %Z") $*"; }
step full-evidence_map && $P -u run_pipeline_backbone.py run $A --method evidence_map $ACC &&
  step replay-evidence_map &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map --replay &&
  step full-evidence_map_memory &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map_memory $ACC &&
  step replay-evidence_map_memory &&
  $P -u run_pipeline_backbone.py run $A --method evidence_map_memory --replay
echo "== chain exit $?"
step stop
$P run_pipeline_backbone.py stop --out $OUT
step done
