# conflict_aware_RAG

Question answering from retrieved documents that disagree: the code, data and run
records behind the CSE 576 (Fall 2026) final report. `src/` holds the Evidence-Map
pipeline and the RAMDocs harness that runs it, Plain RAG and MADAM-RAG on
Qwen2.5-72B-Instruct-AWQ, with their saved runs in `runs/`. The team's methods and
baselines, with the frozen inputs and labels of all 1,100 questions, their saved
answers and the `answer_boundary_v2` scorer, are in `xiaoyi implementation/` and
`xiaoyi_2026-11-22_supplementary_code/`. `final_xiaoyi_implementation/` is Xiaoyi He's
final implementation, with the same frozen inputs and labels, the commands for its 11
model profiles and 13 main methods, and the saved answers of Mistral NeMo 12B and
Phi-4 14B, which its `run.py` rescores on a CPU. `backbones/` runs the pipeline on
seven LLM backbones, with its run records in a Hugging Face dataset, and `analysis/`
holds the analyses of the 72B runs behind Tables 28 and 29 and the numbers the text
quotes about them.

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
python -m src.benchmark_ramdocs_baseline   # RAMDocs plain-RAG baseline (prints 26.4; Table 29: 26.0, under answer_boundary_v2; paper: 20.6)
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
Table 29 (`tab:preliminary-results`) rescores these runs with the supplement's
`answer_boundary_v2` scorer, under which Plain RAG is 26.0 and the other two keep the
figures above (`python3 analysis/rescore_table1_v2.py`, no GPU). The 72B fact-card
comparison, Table 30 (`tab:cards72`), keeps the earlier scorer, and its Plain RAG row
reads 26.4.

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
need Python 3.10 or newer and its standard library only, and each runs on a CPU in
seconds; all run offline except `python3 scripts/fetch_third_party.py`, which downloads
five third-party files once.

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

**Table 29** (`tab:preliminary-results`): Plain RAG, MADAM-RAG and the pipeline with
Qwen2.5-72B-Instruct-AWQ on RAMDocs. The runs come from the harness above (one
A100-80GB) and are saved in `runs/ramdocs-*-vllm.jsonl`. The table scores them with
`answer_boundary_v2`:

```bash
python3 analysis/rescore_table1_v2.py
```

It prints every column of the table: answer match 130, 139, 194 and 194 of 500 (Plain
RAG, MADAM-RAG, the pipeline, the pipeline with memory), labeled wrong 97, 52, 173 and
173, and the strict match, parse failures, calls and tokens (`analysis/README.md`). The
abstract quotes two of these columns: answer match of 38.8% against MADAM-RAG's 27.8%,
and labeled wrong answers on 173 questions against 52.

**The 72B paired tests and call accounting**: the McNemar tests and counts that
Section 6.1 (`sec:pipeline72`) and Appendix L (`app:pipeline72`) quote about these runs,
and the calls per question of Appendix K (`sec:formal`):

```bash
python3 analysis/ramdocs_72b_tests.py --check
python3 analysis/call_accounting.py --check
```

Each prints every value beside the report's and exits 1 under `--check` when one
differs (`analysis/README.md`). Four values of `ramdocs_72b_tests.py`, the counts by
misinformation document and by first document, need RAMDocs, downloaded as for Table 28
below; without it they are skipped.

**Table 6** (`tab:supp-qwen25_7b`): ten configurations on Qwen2.5-7B-Instruct over all
three datasets (its other three rows are dashes), rescored from their saved answers;
Table 2 (`tab:crossmodel`) repeats three of them (Plain RAG, Docs + Cards and Memory
Cards):

```bash
python3 scripts/fetch_third_party.py   # once (network): the FaithfulRAG and RobustRAG files, see NOTICE
cd xiaoyi_2026-11-22_supplementary_code
python3 run.py verify
python3 run.py score --output /tmp/supplement-scores
```

`verify` checks the 157,681 packaged files against `manifest.json`. The first command
downloads five of them, the FaithfulRAG and RobustRAG files, at pinned upstream commits
(`NOTICE`), and `verify` stops at the first of the five until it has run. The same
first step applies to `xiaoyi implementation/`: its `run.py verify`,
`baselines generate` (including `--replay`) and `preprocess` need the fetched files, as
does the supplement's nested `Conflict_QA_Submission_v7/run.py baselines generate
--replay`; without them these commands stop with a missing-file error. The two
packages' own docs, which their manifests pin, predate this change and still describe
these files as bundled and `verify` as offline. `score` reads none of the five files and
needs no first step; it rescores all 75 rows of the supplement's results table, stops unless each equals the
stored row, and ends with `All 75 summary rows matched; 27500 predictions rescored.`
Table 6's ten filled rows come from 30 of the 51 `Qwen2.5-7B-Instruct` rows of
`/tmp/supplement-scores/All_Full_Benchmark_Results.csv`, one per method and dataset,
whose `answer_match`, `strict_set` and `labeled_wrong` columns give its M, S and W: the
file also holds seven methods the table leaves out, and names six of its methods
differently (for example `Astute RAG (structured)` for ASTUTE and
`Memory + Cards (Ours)` for Memory Cards).
Generating the saved answers again needs the models and a GPU (the supplement's
`README.md`).

**Tables 1, 11 to 14 and 20 to 25** (the NeMo and Phi-4 panels): from the saved answers,
on a CPU, with `cd final_xiaoyi_implementation && python3 run.py score --model all --output
../main-scores`; the matched controls of Tables 11 to 14 also need `--method
review_control,cardinality_review_control`. These commands do not read the FaithfulRAG and RobustRAG files; a
fresh `run.py generate` there with `faithful`, `robust`, `cardinality_select`,
`cardinality_review_control`, `quote_route`, `complete_routes` or `--method all` first
needs `python3 scripts/fetch_third_party.py`.

**Table 30** (`tab:cards72`), the 72B fact-card comparison of Section 6.2
(`sec:cards72`), is Zan Qureshi's. Its code is on the branch
`codex/ramdocs-72b-card-review` (versions A to D are commit `ea8233ea7`; the tip only
makes the vLLM start-up timeout configurable) and its input bundle on
`codex/ramdocs-repro-package` (draft PR 1). Its outputs are outside this repository:
the branch's run scripts write each run, with a `config.json` that records the commit
it ran, to a run folder kept out of git, and no branch here and no file of the Hugging
Face dataset holds them. Its Plain RAG row has a public counterpart: this repository's
saved Plain RAG run (`runs/ramdocs-baseline-vllm.jsonl`), scored with the branch's
rules (`score` in its `src/eval.py`, `assess` in its `src/compare.py`),
gives the row's 26.4, 22.8 and 97. The branch is not merged: it imports `src.eval`,
which `main` no longer has.

**The cross-backbone tables** (Tables 31 to 39, labels `tab:xb-*`), the paired tests
against the baselines on the same backbone and the statistics
`backbones/reports/report_stats.py` prints: `backbones/README.md`, "Reproducing the
results". The tables, verdicts and those statistics rebuild from the committed scored
files (`backbones/report_tables/make_tables.py`, `backbones/reports/report_stats.py`);
rescoring each run from its own records needs the Hugging Face dataset of run records
(123 MB). The paired tests, one table and six of the statistics also read the folder of
the baseline runs (Xiaoyi He's course folder), which the setting `BASELINE_TREE` names.
The other numbers of Section 6.3 (`sec:xb`) and Appendix N (`app:xb`) are listed below,
under "Numbers not rebuilt from this repository".

**Table 28** (`tab:wrong-mechanism`), where the pipeline's wrong answers come from, and
the counts Appendix L adds to it: `python3 analysis/analysis_E_evidence_map.py --check`
(`analysis/README.md`). It needs RAMDocs (1.9 MB), downloaded first at its pinned
revision.

### Additional RAMDocs experiments (Tables 45 and 46)

These experiments use all 500 RAMDocs questions and
Qwen2.5-72B-Instruct-AWQ with vLLM. We used a Linux machine with one
A100-80GB GPU. The commands below run directly in a GPU terminal.
On a Slurm cluster, you can also submit the same scripts with `sbatch`.

Use a separate checkout for the experiment revisions listed below. In
an activated Python environment, install the repository's `serve`
dependencies and download the model at the revision in the
**Install (once)** section above. Set these paths for your machine:

```bash
python -m pip install -e '.[serve]'
NLP_PYTHON="$(command -v python)"
export RAG_MODEL_DIR="/absolute/path/to/Qwen2.5-72B-Instruct-AWQ"
export VLLM_CACHE_ROOT="$HOME/.cache/vllm"
```

#### Table 45 — Quotes only and random cards

Check out `52d270068`. Use the
[card experiment instructions](https://github.com/SusrikMaverick/conflict_aware_RAG/blob/52d270068/README.md)
to obtain the RAMDocs card bundle and complete stages C and D on all
500 questions. Use your local model directory for `--model`, four
workers, seed `576`, and a 128-token final-answer limit. Set `BASE_RUN`
to the directory containing `c-cards/`, `d-cards/`, and `d-answers/`.

```bash
BASE_RUN="$PWD/runs"
export RAMDOCS_BUNDLE="$PWD/benchmarks/ramdocs_cards/RAMDocs_Reproducible_Package.zip"

bash scripts/run_card_variant.sbatch quotes \
  "$BASE_RUN" "$BASE_RUN/quotes-only" "$NLP_PYTHON"

bash scripts/run_card_variant.sbatch random \
  "$BASE_RUN" "$BASE_RUN/random-matched-576" "$NLP_PYTHON" 576
```

Each run writes `comparison/summary.json`, which compares its results
with the full reviewed-card run.

#### Table 46 — Evidence-Map Pipeline experiments

Run each variant from the repository root at the listed revision.
The benchmark loads the pinned RAMDocs test set. The reference row
uses the [saved original pipeline run](https://github.com/SusrikMaverick/conflict_aware_RAG/blob/4e93246e1/runs/ramdocs-pipeline-forced-vllm.jsonl).

| Experiment | Git revision | Variant |
| --- | --- | --- |
| Quotes during grouping | `51ec6f657` | `document-notes` |
| Quotes during card writing and grouping | `03de8a50f` | `subject-first` |
| Check whether nearly identical passages describe the same subject | `e0badf61d` | `entity` |
| Check evidence used to reject answers | `51ec6f657` | `opposing-evidence` |
| Search for omitted answers | `51ec6f657` | `missing-answers` |
| Review the pipeline's draft | `51ec6f657` | `combined-review` |

For each variant except `subject-first`, use this command with the
corresponding variant name:

```bash
bash scripts/run_evidence_variant.sbatch document-notes "$NLP_PYTHON"
```

For `subject-first`, finish the `document-notes` run first, then pass
the absolute path to its saved output:

```bash
NOTES_RUN="/path/to/runs/ramdocs-pipeline-forced-document-notes-vllm.jsonl"
bash scripts/run_evidence_variant.sbatch subject-first "$NLP_PYTHON" "$NOTES_RUN"
```

The benchmark prints **Match** as `correct`, **Strict** as
`Strict exact answer set`, and **Wrong** as `any labeled wrong answer`.
All three counts are out of 500 questions.

**Numbers not rebuilt from this repository.** The scripts above do not rebuild these
results of the report:

- The mechanism counts of Appendix N (`app:xb-mech`), two of which Appendix R repeats:
  how the losses to Plain RAG and FaithfulRAG split by cause on Qwen3.5-35B-A3B and
  Qwen3-32B-AWQ (for example 24 of the 29 and 21 of the 41 RGB losses through the entity
  split), the split counts of each backbone, the RAMDocs subgroup cells and 2.92 against
  1.94 answers per question; also Appendix N's verdicts that sit 1 to 5 question flips
  from the threshold. They come from Mo Topiwala's audit scripts, kept outside this
  repository, over the run records and Xiaoyi He's baseline records.
- The baseline side's cap and parse checks in Appendix N (for example 99% and 95% of
  Self-reflection calls capped, and 211 of 220 and 281 of 429 failed Self-reflection
  records that parse once a bold header is allowed): from the same audits, over her raw
  records and request caches (about 2.4 GB).
- The baselines on Qwen3-32B-AWQ, Qwen3.5-35B-A3B and EXAONE-3.5-7.8B: Xiaoyi He's
  external-matrix runner and its scored files are in her course folder, on no branch
  here. The pairing reads her records and scored files, and the labeled-wrong table
  reads her readout, through `BASELINE_TREE`.
- Table 30 (`tab:cards72`) and Section 6.2 (`sec:cards72`), the 72B fact-card
  comparison: Zan Qureshi's branch above. Section 6.2's p = 0.064 is an exact two-sided
  test on the 14 questions the card review gained against the 5 it lost, computed by
  hand.
- Rick Mukherjee's run time ("210 minutes"), whose source is not in this repository
  (the runs record no timing, and `commands.md` gives about 3.5 hours), and the
  AmbigDocs overlap check of his contribution row.
- Appendix L's 439 questions settled without a forced pick (36.9% right) and 57 with
  one (56.1%): main's harness prints them
  (`python -m src.benchmark_ramdocs_pipeline`) from the saved run, without a model call
  once all 500 answers are saved and RAMDocs is downloaded. It imports `openai`, through
  `src/interface.py`, so it is not among the standard-library commands above.
- The label-leakage check in Appendix L ("no gold-label field appears in its inputs or
  saved traces"): no script here checks it. The harness passes the pipeline each
  document's text only (`src/benchmark_ramdocs_pipeline.py`).
- Appendix N's waiver details (Llama-3.3-70B's repeat check with 1 of 11 calls
  unreadable without memory and 1 of 12 with it; EXAONE-3.5-7.8B's smoke gates) and
  Mistral-Small-4-119B's failed repeat check, which changed a reply in both variants:
  no script prints them; they are the `problems` of the smoke and repeat receipts
  (`backbones/runs/pipeline-*/{smoke,repeat}/*/finished.json`) in the downloaded run
  records.
- Section 6.1's replay without forced picks (162 questions right; exact McNemar
  p = 0.0076 against Plain RAG and p = 0.075 against MADAM-RAG) and the numbers that
  Section 6.4 (`sec:rq-answers`) and Appendices O to R add: they come from
  Mo Topiwala's RQ-study scripts, kept outside this repository.

## More in this repository

- `backbones/`: the Evidence-Map pipeline on seven LLM backbones (Qwen2.5-7B,
  EXAONE-3.5-7.8B, Gemma-4-31B, Llama-3.3-70B, DeepSeek-V4-Flash, Qwen3-32B and
  Qwen3.5-35B-A3B) over all 1,100 questions: the runner, its tests, the scored files, the
  paired tests against the baselines on the same backbone, the script behind the
  report's cross-backbone tables and the statistics `reports/report_stats.py` prints.
  The run records (request caches, question records, receipts) are the Hugging Face
  dataset `muhammedhunaid/conflict-aware-rag-backbone-runs`. Reproducing the results
  needs no GPU: see `backbones/README.md`.
- `analysis/`: the `answer_boundary_v2` rescore of the four 72B runs behind Table 29,
  the paired tests and counts the report quotes about them, the trace of each wrong
  answer the 72B pipeline listed back to its source document behind the report's
  wrong-answer table (Table 28), and Appendix K's call accounting: see
  `analysis/README.md`.
- `scripts/`: `fetch_third_party.py`, the fetch step above. `scripts/tests/` tests the
  fetch script offline: `python3 -m pytest scripts/tests` (needs pytest).

## Copyright and license

© 2026 Xiaoyi He, Zan Qureshi, Rick Mukherjee and Muhammed Hunaid Topiwala. Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University. Course instructor: Dr. Vivek Gupta.

The code and documentation written by the team are released under the MIT License
(`LICENSE`): `src/`, `analysis/`, `scripts/`, the runner, tools and tests in
`backbones/`, the team's own code in `xiaoyi implementation/` and in
`xiaoyi_2026-11-22_supplementary_code/` (runners, methods, adapters, the
`answer_boundary_v2` scorer, the table and PDF scripts), the team's code in
`final_xiaoyi_implementation/` (its own `LICENSE`, the same MIT terms and holders), and
the READMEs and notes. The
MIT License does not cover the following, which keep their own terms:

- **Third-party code:** MADAM-RAG and TrustRAG (MIT), llama.cpp's
  `json_schema_to_grammar.py` (MIT) and TruthfulRAG (Apache-2.0, with our changes
  recorded in `upstream.patch`), kept in this repository; FaithfulRAG and
  RobustRAG (no license published upstream), which `scripts/fetch_third_party.py`
  downloads at pinned upstream commits into the folders the baselines read, where they
  keep their upstream terms.
- **Benchmark data and everything derived from it**, including the frozen inputs,
  labels, prompts, run records and request caches that quote the questions or documents:
  RAMDocs (MIT), RGB (CC BY-NC-SA 4.0: non-commercial use, adaptations under the same
  license), ConflictBank (CC BY-SA 4.0, as its project README states).
- **Model files, data files and model outputs:** the Qwen, all-MiniLM-L6-v2 and spaCy
  files in the supplement; the tiktoken `o200k_base` file in `final_xiaoyi_implementation/`; the NLTK `stopwords` and `punkt_tab` data, whose licenses
  nltk_data itself lists as unclarified; and the generated answers in the run records,
  which keep whatever terms each model's license sets for outputs. Of the models used,
  only EXAONE's license claims them: EXAONE-3.5-7.8B's outputs remain the property of its
  licensor (LG Management Development Institute Co., Ltd.), may be shared for research
  purposes only, may not be used to develop or improve other models, and are cited with
  the model's name and version. Use of Llama 3.3 follows its Acceptable Use Policy.

`NOTICE` lists every third-party item with its source, license and what we changed.
