# conflict_aware_RAG

Question answering from retrieved documents that disagree: the code, data and run
records behind the CSE 576 (Fall 2026) final report. `src/` holds the Evidence-Map
pipeline and the RAMDocs harness that runs it, Plain RAG and MADAM-RAG on
Qwen2.5-72B-Instruct-AWQ, with their saved runs in `runs/`. The team's methods and
baselines, with the frozen inputs and labels of all 1,100 questions, their saved
answers and the `answer_boundary_v2` scorer, are in `xiaoyi implementation/` and
`xiaoyi_2026-11-22_supplementary_code/`. `backbones/` runs the pipeline on seven LLM
backbones, with its run records in a Hugging Face dataset, and `analysis/` holds the
analyses of the 72B runs behind Table 1, Table 6 and the numbers the text quotes about
them.

Without Sol or a GPU, go to "Reproduce the report's results": the results listed
there are rescored from the saved outputs, offline and on a CPU.

## Install (once)

The RAMDocs harness runs Qwen2.5-72B-Instruct-AWQ with vLLM on one A100-80GB on ASU
Sol. First open a terminal on a Sol GPU node: in Open OnDemand, start a VS Code job with
1× A100-80GB, 8 CPUs, 64 GB RAM. Then paste these commands in order.

```bash
# 1. Code
git clone https://github.com/SusrikMaverick/conflict_aware_RAG.git ~/projects/conflict_aware_RAG
cd ~/projects/conflict_aware_RAG
sed -i "s#/scratch/[^/]*/conflict_aware_RAG/#/scratch/$USER/conflict_aware_RAG/#g" src/interface.py pyproject.toml

# 2. Python env (8 GB, on scratch)
module load mamba/latest
mamba create -y -p /scratch/$USER/conflict_aware_RAG/envs/vllm -c conda-forge python=3.12 pip llguidance=1.7.5   # llguidance from conda: PyPI has no build for Sol's OS
source activate /scratch/$USER/conflict_aware_RAG/envs/vllm
pip install --no-cache-dir -e ".[serve]"

# 3. Model (39 GB, on scratch)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-72B-Instruct-AWQ',
                  revision='698703eae6604af048a3d2f509995dc302088217',
                  local_dir='/scratch/$USER/conflict_aware_RAG/models/Qwen2.5-72B-Instruct-AWQ')"

# 4. Benchmark (the MADAM-RAG script downloads itself on first use, at a pinned commit)
mkdir -p benchmarks/RAMDocs
curl -L -o benchmarks/RAMDocs/RAMDocs_test.jsonl \
  https://huggingface.co/datasets/HanNight/RAMDocs/resolve/9c041bfd158c603b615883d9a931b00cbc141494/RAMDocs_test.jsonl
```

## Run

Every new terminal (on a GPU node):

```bash
cd ~/projects/conflict_aware_RAG
module load mamba/latest
source activate /scratch/$USER/conflict_aware_RAG/envs/vllm

python -m src.interface   # chat in the terminal (server startup takes 5-15 min)
python -m src.pipeline --trace             # our pipeline on one question (the plan's Avatar example)
python -m src.benchmark_ramdocs_baseline   # RAMDocs plain-RAG baseline (prints 26.4; Table 1: 26.0, under answer_boundary_v2; paper: 20.6)
python -m src.benchmark_ramdocs_madam      # RAMDocs MADAM-RAG, the authors' own code (ours: 27.8, paper: 26.4)
python -m src.benchmark_ramdocs_pipeline   # RAMDocs, our pipeline (ours: 38.8)
```

Our pipeline (`src/pipeline.py`) takes `--mode`. It decides what happens to a contradiction
that nothing in the documents settles: `disagree` reports both sides, `forced` picks the
better-supported one. The RAMDocs benchmark defaults to `forced`, because RAMDocs wants one
list of answers. `--memory` lets the model's own knowledge break ties.

Quitting (Ctrl-C or Ctrl-D) stops the server. The server log is in `logs/vllm.log`.
Every command and its arguments, including how to watch a run: `commands.md`.

The benchmarks print their own match score, which gives Plain RAG 26.4. The report's
Table 1 (`tab:preliminary-results`) rescores these runs with the supplement's
`answer_boundary_v2` scorer, under which Plain RAG is 26.0 and the other two keep the
figures above (`python3 analysis/rescore_table1_v2.py`, no GPU). Table 2's 72B
fact-card block keeps the earlier scorer, and its Plain RAG row reads 26.4.

The benchmarks are resumable without changing the result. Answers go to
`runs/ramdocs-<method>-<backend>.jsonl` as they arrive, and rerunning the same command asks
only the missing questions. They run one request at a time so answers don't depend on
batching, and a resume first re-asks a few answered questions and stops if any differ. To
start over, move that file aside.

MADAM-RAG makes about 18 calls per question, so it takes about 8 hours. To run it (or the
pipeline benchmark) as a batch job that outlives the terminal, from the same activated terminal:

```bash
sbatch -p public -q public --gres=gpu:a100:1 -c 8 --mem=64G -t 12:00:00 -o runs/madam-%j.log \
  --wrap "python -m src.benchmark_ramdocs_madam"
```

## Paper setup (optional, much slower)

The MADAM-RAG paper ran Hugging Face transformers with NF4 4-bit weights, not vLLM with
AWQ. `--backend hf` on any command above does the same. It needs two more installs:

```bash
pip install --no-cache-dir -e ".[hf]"

# Full weights (136 GB, on scratch); they are quantized to NF4 on load
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-72B-Instruct',
                  revision='495f39366efef23836d0cfae4fbe635880d2be31',
                  local_dir='/scratch/$USER/conflict_aware_RAG/models/Qwen2.5-72B-Instruct')"
```

## Reproduce the report's results

Run each command from the repository root unless it says otherwise. The commands below
need Python 3.10 or newer and its standard library only, and each runs offline on a
CPU in seconds.

**Data.** The 1,100 frozen questions (500 RAMDocs, 100 RGB, 500 ConflictBank-500) and
their labels are
`xiaoyi_2026-11-22_supplementary_code/source/deliverables/Conflict_QA_Submission_v7/code/data/inputs.json`
and `evaluation.json` in the same folder. They were drawn from RGB
(github.com/chen700564/RGB, commit `65ec39e4`, `data/en_fact.json`) and ConflictBank
(huggingface.co/datasets/Warrieryes/CB_qa, revision `b3b12e1d`), as
`.../Conflict_QA_Submission_v7/docs/sources/selection_protocol.json` records, and from
RAMDocs (huggingface.co/datasets/HanNight/RAMDocs, revision `9c041bfd`), whose test
questions and documents they keep unchanged and in order. `NOTICE`
gives each source's license and full revision. The preprocessing from the raw datasets
to these frozen inputs (the ConflictBank-500 sampling and the RGB passage triples) is
not shipped, as `selection_protocol.json` also says.

**Table 1** (`tab:preliminary-results`): Plain RAG, MADAM-RAG and the pipeline with
Qwen2.5-72B-Instruct-AWQ on RAMDocs. The runs come from the harness above (one
A100-80GB) and are saved in `runs/ramdocs-*-vllm.jsonl`. The table scores them with
`answer_boundary_v2`:

```bash
python3 analysis/rescore_table1_v2.py
```

It prints every column of the table: answer match 130, 139, 194 and 194 of 500 (Plain
RAG, MADAM-RAG, the pipeline, the pipeline with memory), labeled wrong 97, 52, 173 and
173, and the strict match, parse failures, calls and tokens (`analysis/README.md`).

**The 72B paired tests and call accounting**: the McNemar tests and counts that the
results section, the abstract (p < 0.001) and the conclusion quote about these runs, and
the appendix's calls per question (`sec:formal`):

```bash
python3 analysis/ramdocs_72b_tests.py --check
python3 analysis/call_accounting.py --check
```

Each prints every value beside the report's and exits 1 under `--check` when one
differs other than as the script states (`analysis/README.md`). Four values of
`ramdocs_72b_tests.py`, the counts by misinformation document and by first document,
need RAMDocs, downloaded as for Table 6 below; without it they are skipped.

**Table 2** (`tab:benchmark-results`), its 7B block: the team's 13 methods on
Qwen2.5-7B-Instruct over all three datasets, rescored from their saved answers:

```bash
cd xiaoyi_2026-11-22_supplementary_code
python3 run.py verify
python3 run.py score --output /tmp/supplement-scores
```

`verify` checks the 157,681 packaged files against `manifest.json`. `score` rescores
all 75 rows of the supplement's results table, stops unless each equals the stored
row, and ends with `All 75 summary rows matched; 27500 predictions rescored.` The 7B
block is 39 of the 51 `Qwen2.5-7B-Instruct` rows of
`/tmp/supplement-scores/All_Full_Benchmark_Results.csv`, the table's 13 methods: the
file also holds four methods the table leaves out, and names four methods slightly
differently (for example `Astute RAG (structured)`). Generating the saved answers
again needs the models and a GPU (the supplement's `README.md`). The table's 72B
fact-card block is Zan Qureshi's: its code is on the branch
`codex/ramdocs-72b-card-review` (versions A to D are commit `ea8233ea7`; the tip only
makes the vLLM start-up timeout configurable), its input bundle on
`codex/ramdocs-repro-package` (draft PR 1), and its outputs, with a `config.json` that
records the commit they ran, on ASU Sol, not in this repository. The branch is not
merged: it imports `src.eval`, which `main` no longer has.

**The cross-backbone tables** (labels `tab:xb-*`), the paired tests against the
baselines on the same backbone and the statistics `backbones/reports/report_stats.py`
prints: `backbones/README.md`, "Reproducing the results". The tables, verdicts and those
statistics rebuild from the committed scored files
(`backbones/report_tables/make_tables.py`, `backbones/reports/report_stats.py`);
rescoring each run from its own records needs the Hugging Face dataset of run records
(123 MB). The paired tests, one table and six of the statistics also read the folder of
the baseline runs (Xiaoyi He's course folder), which the setting `BASELINE_TREE` names.
The other numbers of the cross-backbone section and appendix are listed below, under
"Numbers not rebuilt from this repository".

**Table 6** (`tab:wrong-mechanism`), where the pipeline's wrong answers come from, and
the counts the text adds to it: `python3 analysis/analysis_E_evidence_map.py --check`
(`analysis/README.md`). It needs RAMDocs (1.9 MB), downloaded first at its pinned
revision.

**Numbers not rebuilt from this repository.** The scripts above do not rebuild these
results of the report:

- The mechanism counts of the cross-backbone section, Appendix E and the conclusion:
  how the losses to Plain RAG and FaithfulRAG split by cause on Qwen3.5-35B-A3B and
  Qwen3-32B-AWQ (for example 24 of the 29 and 21 of the 41 RGB losses through the entity
  split), the split counts of each backbone, the RAMDocs subgroup cells, 2.92 against
  1.94 answers per question and the 69 of 86 forced choices that took the first
  document; also the verdicts that sit 1 to 5 question flips from the threshold. They
  come from Mo Topiwala's audit scripts, kept outside this repository, over the run
  records and Xiaoyi He's baseline records.
- The baseline side's cap and parse checks in Appendix E (for example 99% and 95% of
  Self-reflection calls capped, and 211 of 220 and 281 of 429 failed Self-reflection
  records that parse once a bold header is allowed): from the same audits, over her raw
  records and request caches (about 2.4 GB).
- The baselines on Qwen3-32B-AWQ, Qwen3.5-35B-A3B and EXAONE-3.5-7.8B: Xiaoyi He's
  external-matrix runner and its scored files are in her course folder, on no branch
  here. The pairing reads her records and scored files, and the labeled-wrong table
  reads her readout, through `BASELINE_TREE`.
- Table 2's 72B fact-card block and its "Effect of fact cards": Zan Qureshi's branch
  above. The conclusion's p = 0.064 is an exact two-sided test on the 14 questions the
  card review gained against the 5 it lost, computed by hand.
- Rick Mukherjee's run time ("210 minutes"), whose source is not in this repository
  (the runs record no timing, and `commands.md` gives about 3.5 hours), and the
  AmbigDocs overlap check (25,268 training and 3,610 development questions).
- The results section's 439 questions settled without a forced pick (36.9% right) and
  57 with one (56.1%): main's harness prints them
  (`python -m src.benchmark_ramdocs_pipeline`) from the saved run, without a model call
  once all 500 answers are saved and RAMDocs is downloaded. It imports `openai`, through
  `src/interface.py`, so it is not among the standard-library commands above.
- The label-leakage check in the results section ("no gold-label field appears in its
  inputs or saved traces"): no script here checks it. The harness passes the pipeline
  each document's text only (`src/benchmark_ramdocs_pipeline.py`).
- MADAM-RAG's labeled-wrong count in the midterm, 54 questions, which the conclusion
  sets against Table 1's 52: no script here gives 54; `analysis/rescore_table1_v2.py`
  gives the 52.
- Answers per question for MADAM-RAG and Plain RAG: the report's 1.66 and 1.83 came
  from an earlier parse of the answer lists that is not shipped and is not
  reconstructed here; the supplement's parser, which Table 1 uses, gives 1.67 and 1.84 (`analysis/ramdocs_72b_tests.py` prints its
  1.84 and 1.67 beside the report's values).
- Appendix E's waiver details (Llama-3.3-70B's repeat check with 1 of 11 calls
  unreadable without memory and 1 of 12 with it; EXAONE-3.5-7.8B's smoke gates) and
  Mistral-Small-4-119B's failed repeat check, which changed a reply in both variants:
  no script prints them; they are the `problems` of the smoke and repeat receipts
  (`backbones/runs/pipeline-*/{smoke,repeat}/*/finished.json`) in the downloaded run
  records.

## More in this repository

- `backbones/`: the Evidence-Map pipeline on seven LLM backbones (Qwen2.5-7B,
  EXAONE-3.5-7.8B, Gemma-4-31B, Llama-3.3-70B, DeepSeek-V4-Flash, Qwen3-32B and
  Qwen3.5-35B-A3B) over all 1,100 questions: the runner, its tests, the scored files, the
  paired tests against the baselines on the same backbone, the script behind the
  report's cross-backbone tables and the statistics `reports/report_stats.py` prints.
  The run records (request caches, question records, receipts) are the Hugging Face
  dataset `muhammedhunaid/conflict-aware-rag-backbone-runs`. Reproducing the results
  needs no GPU: see `backbones/README.md`.
- `analysis/`: the `answer_boundary_v2` rescore of the four 72B runs behind Table 1, the
  paired tests and counts the report quotes about them, the trace of each wrong answer
  the 72B pipeline listed back to its source document behind the report's wrong-answer
  table, and the appendix's call accounting: see `analysis/README.md`.

## Copyright and license

© 2026 Xiaoyi He, Zan Qureshi, Rick Mukherjee and Muhammed Hunaid Topiwala. Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University. Course instructor: Dr. Vivek Gupta.

The code and documentation written by the team are released under the MIT License
(`LICENSE`): `src/`, `analysis/`, the runner, tools and tests in `backbones/`, the
team's own code in `xiaoyi implementation/` and in
`xiaoyi_2026-11-22_supplementary_code/` (runners, methods, adapters, the
`answer_boundary_v2` scorer, the table and PDF scripts), and the READMEs and notes. The
MIT License does not cover the following, which keep their own terms:

- **Third-party code kept in this repository:** MADAM-RAG and TrustRAG (MIT),
  TruthfulRAG (Apache-2.0, with our changes recorded in `upstream.patch`), FaithfulRAG
  and RobustRAG (no license published upstream).
- **Benchmark data and everything derived from it**, including the frozen inputs,
  labels, prompts, run records and request caches that quote the questions or documents:
  RAMDocs (MIT), RGB (CC BY-NC-SA 4.0: non-commercial use, adaptations under the same
  license), ConflictBank (CC BY-SA 4.0, as its project README states).
- **Model files, data files and model outputs:** the Qwen, all-MiniLM-L6-v2 and spaCy
  files in the supplement; the NLTK `stopwords` and `punkt_tab` data, whose licenses
  nltk_data itself lists as unclarified; and the generated answers in the run records,
  which keep whatever terms each model's license sets for outputs. Of the models used,
  only EXAONE's license claims them: EXAONE-3.5-7.8B's outputs remain the property of its
  licensor (LG Management Development Institute Co., Ltd.), may be shared for research
  purposes only, may not be used to develop or improve other models, and are cited with
  the model's name and version. Use of Llama 3.3 follows its Acceptable Use Policy.

`NOTICE` lists every third-party item with its source, license and what we changed.
