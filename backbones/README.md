# Evidence-Map pipeline on seven LLM backbones

This folder runs the team's Evidence-Map pipeline on seven LLM backbones and holds the
scored results behind the cross-backbone results of the CSE 576 (Fall 2026) final report.
The pipeline itself is this repository's `src/pipeline.py`. The runner pins it by sha256
and runs it unchanged, through the team's own glue for the Qwen2.5-7B pipeline rows (in
`xiaoyi_2026-11-22_supplementary_code/`). The run records themselves (request caches, one
record per question, receipts and logs: 79,825 files, 832 MB) and the earlier runner
versions are the Hugging Face dataset
[`muhammedhunaid/conflict-aware-rag-backbone-runs`](https://huggingface.co/datasets/muhammedhunaid/conflict-aware-rag-backbone-runs),
one archive per run, pinned in "Level 2" below by revision and sha256. The folder is a
snapshot of the runner's development repository, without its history; a few records are
redacted or left out (see "Redactions and omissions").

| Path | What it is |
|---|---|
| `run_pipeline_backbone.py` | The runner. `serve` starts a backbone's vLLM server with its pinned launch, `run` answers the questions through it, `stop` stops the server, and `score` scores the records with `answer_boundary_v2`, the scorer behind the report's tables |
| `reports/compare_runs.py` | Compares two scored runs question by question: answer match on each side and an exact two-sided McNemar test |
| `reports/pair_baselines.py` | Pairs a backbone's scored rows with the team's baselines on the same backbone and questions, by exact McNemar tests |
| `reports/report_stats.py` | Prints twelve cross-backbone statistics, each beside the report's value: eleven that the final report gives in Appendix N, and RobustRAG's abstentions, which only the longer form of Section 6.3 quotes; the root README lists the quoted numbers no script here rebuilds |
| `reports/report_check.py` | Prints a script's values beside the report's and gives `--check` its exit status (used by `report_stats.py` and the scripts in `../analysis/`) |
| `chain.sh` | One backbone's run from its gates to its last replay, against a live server |
| `tests/` | Tests of the runner and the tools (pytest) |
| `analysis/` | The scored files of every run and the paired tests |
| `report_tables/make_tables.py` | Builds the report's cross-backbone tables from `analysis/` and the run receipts |
| `runs/` | The records of every run: server launch, request cache, one record per question, receipts. Downloaded (Level 2); git keeps only the 14 receipts the tables read, each run's `run_manifest.json` and `full/evidence_map/finished.json` |
| `runner_versions/` | Every earlier version of the runner that a receipt names, as `<sha256>.py`. Downloaded (Level 2) |

## Backbones and pipeline variants

Every run answers the same 1,100 questions, the team's frozen inputs: RAMDocs (500), RGB
(100) and ConflictBank-500 (500). Each backbone runs two variants of the pipeline in
forced mode:

- `evidence_map`: the documents only.
- `evidence_map_memory`: the same, with the model's own knowledge as the last
  adjudication tier (the pipeline's `--memory`).

| Run folder | Model (Hugging Face) and revision | Weights | Served by | max-num-seqs | Answer match, `evidence_map`: RAMDocs / RGB / ConflictBank-500 |
|---|---|---|---|---|---|
| `pipeline-qwen25_7b` | Qwen/Qwen2.5-7B-Instruct `a09a3545` | BF16 | vLLM 0.32.0, 1 H200 | 1 | 141 / 39 / 115 |
| `pipeline-exaone_8b` | LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-AWQ `f2699f35` | AWQ 4-bit | vLLM 0.17.1, 1 L40S | 4 | 136 / 24 / 125 |
| `pipeline-gemma4_31b` | google/gemma-4-31B-it `842da379` | BF16 | vLLM 0.32.0, 1 H200 | 4 | 247 / 49 / 165 |
| `pipeline-llama33_70b_fp8` | RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic `f50dbad2` | FP8 dynamic | vLLM 0.32.0, 1 H200 | 4 | 198 / 64 / 249 |
| `pipeline-deepseek_v4_flash` | deepseek-ai/DeepSeek-V4-Flash-0731 `7872f01b` | FP8, FP4 experts | vLLM 0.32.0, 2 H200 | 4 | 227 / 64 / 205 |
| `pipeline-qwen3_32b` | Qwen/Qwen3-32B-AWQ `0499c3ac` | AWQ 4-bit | vLLM 0.32.0, 1 H200 | 8 | 174 / 44 / 127 |
| `pipeline-qwen35_35b` | Qwen/Qwen3.5-35B-A3B-GPTQ-Int4 `3af5ca29` | GPTQ Int4 | vLLM 0.32.0, 1 H200 | 8 | 213 / 55 / 118 |

RAMDocs and ConflictBank-500 are out of 500, RGB out of 100; `analysis/<run>/summary.csv`
has both variants and every metric. Also here:

- `analysis/qwen25_7b-teammate_20261115`: the team's original Qwen2.5-7B pipeline rows,
  scored by this runner from their records in this repository's supplement.
  `pipeline-qwen25_7b` reruns them as a calibration.
- `runs/pipeline-mistral_small4_119b`: Mistral-Small-4-119B's smoke and repeat-check
  records only. Its repeat check changed a reply for both variants, so it had no full
  run.
- `BACKBONES` in the runner also configures EXAONE-3.5-32B, which was never run.

Two runs went ahead after a recorded readiness waiver: EXAONE-3.5-7.8B and
Llama-3.3-70B. Each scored row's `limitation` column in `table75_rows.csv` says how its
backbone was served, which smoke problems were accepted and which readiness gates the
full run missed.

## Requirements

| To do this | You need |
|---|---|
| Rebuild the tables and statistics, compare runs, pair with the baselines, rescore any run | Python 3.10 or newer, standard library only, no GPU, on Linux or macOS (on Windows, use WSL: the runner imports the Unix-only modules `fcntl` and `pwd`) |
| Download the run records | `curl` and `sha256sum` (on macOS, `shasum -a 256`), or Python with `huggingface_hub`: 123 MB of archives, 833 MB unpacked |
| Run the tests | pytest and transformers (tested with Python 3.10.19, pytest 9.0.2, transformers 5.5.0); scipy is optional and cross-checks the exact McNemar p |
| Serve and run a backbone | A GPU host with the backbone's pinned checkpoint and vLLM (0.32.0; for EXAONE, the 0.17.1 build of the team's baseline matrix) |

`serve` starts a backbone only on the lab host that its `BACKBONES` entry names (`wolf`
or `beast`), on the GPUs that host's `RUNTIMES` entry allows; another host needs its own
`RUNTIMES` entry.

## Settings

| Variable | Needed by | What it names |
|---|---|---|
| `CONFLICT_AWARE_RAG` | The runner, `reports/pair_baselines.py` (which imports it) and the tests: each stops without it | The root of this repository, or another clone of it. The runner checks the files it pins there (`RUN_PINS`, `SCORE_PINS`) and loads the pipeline, the glue and the scorer from them. Commit `4e93246e1` of `main` matches every pin. |
| `BASELINE_TREE` | `serve` and `run` on wolf (EXAONE); `reports/pair_baselines.py`; six values of `reports/report_stats.py`; one table of `report_tables/make_tables.py` | The folder of the baseline runs (Xiaoyi He's course folder): the baselines' records and scored files, and the vLLM 0.17.1 environment and checkpoints the EXAONE run used |
| `BEAST_VLLM` | `serve` and `run` on beast | The `bin/vllm` of the vLLM 0.32.0 environment |
| `P` | `chain.sh` | The Python of the environment that has vLLM |
| `HUB_CACHES` | The beast-only tests | The Hugging Face hub caches that hold the pinned snapshots, separated by colons |

Unset, each stops what needs it with a message that names it. Scoring needs only
`CONFLICT_AWARE_RAG`; `reports/compare_runs.py` needs none of them,
`report_tables/make_tables.py` only `BASELINE_TREE`, for one table, and
`reports/report_stats.py` skips the six values that need it. A run's protocol digest
covers the vLLM path, so resuming or replaying a published run needs the paths it ran
with, which its `run_manifest.json` records.

If the runner stops with `pinned files changed`, a later commit has changed a file it
pins. Point `CONFLICT_AWARE_RAG` at a checkout of commit `4e93246e1` instead, for
example a worktree beside the clone:

```bash
git -C "$CONFLICT_AWARE_RAG" worktree add ../conflict_aware_RAG-4e93246e1 4e93246e1
export CONFLICT_AWARE_RAG="$(cd "$CONFLICT_AWARE_RAG/../conflict_aware_RAG-4e93246e1" && pwd)"
```

## Reproducing the results

Run every command from this folder (`backbones/`). There are three levels, and each
needs what the one before it needs:

| Level | What it rebuilds | What it needs |
|---|---|---|
| 1. From the committed results | Every table and verdict of the report's cross-backbone section and appendix, the statistics `reports/report_stats.py` prints, the run comparisons and the paired tests | This repository, no download; the labeled-wrong table, six of the statistics and the paired tests also read the folder of the baseline runs (`BASELINE_TREE`) |
| 2. From the run records | Every run rescored from its own records, byte for byte | The Hugging Face dataset: 123 MB to download, 833 MB unpacked |
| 3. From the models | New runs | A GPU host with the pinned checkpoints and vLLM: "How the runs were made" |

The cross-backbone section and appendix also quote numbers that no level rebuilds, such
as the mechanism counts and the baseline side's cap and parse checks: the root README
lists them under "Numbers not rebuilt from this repository".

### Level 1: from the committed results, no download

#### Rebuild the report's tables

```bash
python3 report_tables/make_tables.py --out /tmp/tables
```

It writes ten LaTeX tables (answer match, verdicts, per-backbone pairs, metrics, runs
and gates, the cross-backbone tests and labeled wrong) and prints a check log. It
asserts the counts the report quotes, so a drifted file stops it. The report prints all
but the verdicts table (`xb-verdicts.tex`), as Tables 31 to 39 in Appendix N; apart
from LaTeX comments, the output equals those tables. The labeled-wrong table
(`xb-app-wrong.tex`) also reads the baseline matrix's readout in the baseline tree and
is skipped without `BASELINE_TREE`; the other nine need only this folder (the
runs-and-gates table reads the 14 run receipts kept in git).

#### Print the statistics of `reports/report_stats.py`

```bash
python3 reports/report_stats.py --check
```

It prints twelve statistics, each beside the report's value: eleven that the final
report gives in Appendix N (`app:xb`), and RobustRAG's 291 abstentions on
EXAONE-3.5-7.8B's ConflictBank-500 questions, which only the longer form of Section 6.3
(`sec:xb`) in the report's source quotes. The final report prints the shorter form,
and its Appendix N gives the 209 questions RobustRAG answers. From
`analysis/` alone: Llama-3.3-70B's 198 of 500 on RAMDocs with its Wilson interval and
the two-proportion test against the RAMDocs paper, the 3 of Qwen3-32B-AWQ's 10
not-significant cells whose unadjusted Wald interval excludes zero, and
EXAONE-3.5-7.8B's Astute RAG cell on RGB, one question change from its threshold. With
`BASELINE_TREE` it adds the RAMDocs strict-set comparisons with Plain RAG and
RobustRAG's abstentions on EXAONE-3.5-7.8B; without it those six are skipped. `--check`
exits 1 when a value differs from the report's.

#### Compare two runs

```bash
python3 reports/compare_runs.py analysis/qwen25_7b-teammate_20261115/per_question.csv \
  analysis/pipeline-llama33_70b_fp8/per_question.csv
```

For each dataset and variant it prints answer match on each side, the questions only
one side gets right and the exact two-sided McNemar p, uncorrected. The report's
Table 34 (`tab:xb-vs7b`) compares each backbone's `evidence_map` with the team's
original Qwen2.5-7B rows and applies a Bonferroni correction over its 21 tests
(0.05/21 = 0.00238). The last line printed is the calibration gate of a same-backbone
rerun; across backbones it reads FAIL by design, and the command then exits with
status 1.

#### Pair with the baselines on the same backbone

```bash
export CONFLICT_AWARE_RAG="$(cd .. && pwd)"    # the repository root
export BASELINE_TREE=/path/to/baseline-tree
python3 reports/pair_baselines.py qwen25_7b --out /tmp/pairs/qwen25_7b
cmp /tmp/pairs/qwen25_7b/pairs.csv analysis/pairs/qwen25_7b/pairs.csv
```

Each of the two variants is paired with each baseline that ran on the same backbone,
per dataset: n, answer match on each side, the questions only the baseline gets right
(b), the questions only the pipeline gets right (c) and the exact two-sided McNemar p on
b and c, uncorrected. The report applies a Bonferroni correction per backbone: 48 tests
on Qwen2.5-7B and EXAONE-3.5-7.8B (0.05/48 = 0.00104), 42 on each Qwen3 backbone
(0.00119).

Apart from the Qwen2.5-7B baselines, which are in this repository's supplement, the
baselines' records are in the folder of the baseline runs (Xiaoyi He's course folder),
not in this repository, so `BASELINE_TREE` must name that folder:

| Backbone | What it reads from the baseline tree |
|---|---|
| `qwen25_7b` (also `--ours analysis/qwen25_7b-teammate_20261115/per_question.csv`) | Only `planning/external_matrix_20261124/protocol.json`, for the checkpoint revision. The baselines come from the supplement, as its `manifest.json` pins them. |
| `qwen3_32b`, `qwen35_35b` | Her external-matrix records, each method under its exact-replay audit: `runs/`, `analysis/` and `planning/` under `external_matrix_20261124`, and every file an audit hashed |
| `exaone_8b` | Her external-matrix records under her runner's replay receipts: the same three folders |

Before anything is paired, the tool rescores her records with the pinned scorer and
refuses unless they reproduce her own scored files (for `qwen25_7b`, the supplement's
75-row table). `pairs.csv` then comes out byte for byte. `pairs.md` and `pairs.json`
also record absolute paths, and they name a side's host (`wolf`, `beast`) only when the
vLLM its records name is the one the settings give; otherwise they give that vLLM's path.
Without `--out` the tool writes to `analysis/pairs/<backbone>`, and refuses, writing
nothing, when the `pairs.json` there pairs another file. Our side comes from this
folder's `per_question.csv` and each run's `run_manifest.json`, both in git, so pairing
needs no download.

#### Run the tests

```bash
export CONFLICT_AWARE_RAG="$(cd .. && pwd)"    # the repository root; pytest stops without it
python3 -m pytest -q tests
```

Run them from this folder. From the repository root (`python3 -m pytest backbones/tests`)
the root's own `src/` package shadows the supplement's, and the 20 tests that load the
scorer fail on `src.metrics`. Tests that need the run records, the baseline tree, a
pinned checkpoint, beast or its settings skip where those are absent; a test that reads
the run records skips with "run records not downloaded: see backbones/README.md". From a
fresh clone with only `CONFLICT_AWARE_RAG` set, 114 pass and 64 skip, and with
`BASELINE_TREE` as well 160 pass and 18 skip. With the run records (Level 2), 115 pass
and 63 skip, and with `BASELINE_TREE` 161 pass and 17 skip: the 15 beast-only tests and
the 2 that check the redacted EXAONE-7.8B records against the baseline tree.

### Level 2: from the run records

#### Download them and check them

The run records are the Hugging Face dataset
`muhammedhunaid/conflict-aware-rag-backbone-runs`: one `tar.gz` per run folder, one for
`runner_versions/`, and `SHA256SUMS`, which lists the sha256 of each archive. The lines
below pin the dataset's commit and the sha256 of `SHA256SUMS` itself (later commits of
the dataset change only its card):

```bash
REV=e1ef8b823e90899981ac065d58df6e349e152db7
SUMS=87d65b221244eebeb262d830ca494a81841420e249beddcc6cb0fe50c49b1295
D=/tmp/backbone-runs    # any folder outside the clone
```

With `curl`:

```bash
URL=https://huggingface.co/datasets/muhammedhunaid/conflict-aware-rag-backbone-runs/resolve/$REV
mkdir -p "$D" && curl -fL -o "$D/SHA256SUMS" "$URL/SHA256SUMS"
for f in $(cut -c67- "$D/SHA256SUMS"); do curl -fL -o "$D/$f" "$URL/$f"; done
```

Or with `huggingface_hub`, installed in a virtual environment, since a system Python
that is externally managed (PEP 668, as on Debian and Ubuntu) refuses `pip install`:

```bash
python3 -m venv /tmp/hf-venv && /tmp/hf-venv/bin/python -m pip install huggingface_hub
/tmp/hf-venv/bin/python -c "from huggingface_hub import snapshot_download
snapshot_download('muhammedhunaid/conflict-aware-rag-backbone-runs', repo_type='dataset',
                  revision='$REV', local_dir='$D')"
```

Then check both hashes and unpack every archive into this folder:

```bash
echo "$SUMS  $D/SHA256SUMS" | sha256sum -c -
(cd "$D" && sha256sum -c SHA256SUMS)
for f in "$D"/*.tar.gz; do tar -xzf "$f"; done
```

On macOS, `shasum -a 256 -c` does what `sha256sum -c` does. Each archive unpacks into
`runs/pipeline-<key>/` or `runner_versions/`, which `.gitignore` keeps out of git; the
14 receipts that git already holds come out with the same bytes, so `git status` stays
clean.

#### Rescore a run

`score` reads only the supplement's scorer and labels and the downloaded run folder. Point `--analysis` outside
`analysis/` (its default is `analysis/<run folder>`) and compare:

```bash
export CONFLICT_AWARE_RAG="$(cd .. && pwd)"    # the repository root
python3 run_pipeline_backbone.py score --out runs/pipeline-qwen3_32b \
  --method evidence_map evidence_map_memory --label Qwen3-32B --precision "AWQ 4-bit" \
  --analysis /tmp/rescore/pipeline-qwen3_32b
cmp /tmp/rescore/pipeline-qwen3_32b/summary.csv analysis/pipeline-qwen3_32b/summary.csv
cmp /tmp/rescore/pipeline-qwen3_32b/per_question.csv analysis/pipeline-qwen3_32b/per_question.csv
```

| Run folder | `--label` | `--precision` |
|---|---|---|
| `pipeline-qwen25_7b` | `Qwen2.5-7B-Instruct` | `BF16` |
| `pipeline-exaone_8b` | `EXAONE-3.5-7.8B-Instruct` | `AWQ 4-bit` |
| `pipeline-gemma4_31b` | `gemma-4-31B-it` | `BF16` |
| `pipeline-llama33_70b_fp8` | `Llama-3.3-70B-Instruct` | `FP8 dynamic` |
| `pipeline-deepseek_v4_flash` | `DeepSeek-V4-Flash-0731` | `FP8 + FP4 experts` |
| `pipeline-qwen3_32b` | `Qwen3-32B` | `AWQ 4-bit` |
| `pipeline-qwen35_35b` | `Qwen3.5-35B-A3B` | `GPTQ Int4` |

The team's original rows, compared with `analysis/qwen25_7b-teammate_20261115`:

```bash
python3 run_pipeline_backbone.py score \
  --out "$CONFLICT_AWARE_RAG/xiaoyi_2026-11-22_supplementary_code/source/runs/teammate_20261115" \
  --method evidence_map evidence_map_memory --model-key qwen25_7b \
  --label Qwen2.5-7B-Instruct --precision BF16 \
  --limitation "The committed Qwen2.5-7B pipeline rows (Xiaoyi's teammate_20261115 run), rescored as the reference for the beast calibration" \
  --analysis /tmp/rescore/qwen25_7b-teammate_20261115
```

`summary.csv` and `per_question.csv` come out byte for byte. `table75_rows.csv` differs
only in its `source` column, the path it was written to. `score_receipt.json` differs in
the paths it records and, where an older version of the runner scored the run, in the
`servers` and `workers` fields that version did not write.

With the records in place, the tests that read them run too (see "Run the tests").

### Level 3: from the models

Serving a backbone and running the questions need a GPU host with the backbone's pinned
checkpoint and vLLM. The next section gives the commands and the gates a run must pass.

## How the runs were made

```bash
P=/path/to/vllm-env/bin/python    # the Python of the environment that has vLLM
$P run_pipeline_backbone.py serve --served-name pipeline-qwen3_32b \
  --model-path SNAPSHOT --port 8732 --gpu-memory-utilization 0.85 --dtype bfloat16 \
  --max-num-seqs 8 --gpus 0 --out runs/pipeline-qwen3_32b
P=$P WORKERS=8 sh chain.sh qwen3_32b SNAPSHOT 0499c3ac83fdef8810b907a23894ba91e95eddd8 8732
$P run_pipeline_backbone.py score --out runs/pipeline-qwen3_32b \
  --method evidence_map evidence_map_memory --label Qwen3-32B --precision "AWQ 4-bit"
```

`serve` refuses any launch other than the backbone's pinned one (only the served name,
port and memory share may change), a GPU its host does not allow, a port of the
baselines' servers, a second live server, and a launch that would leave a GPU less
free memory than the host's headroom (16 GiB on beast, 4 GiB on wolf), checked again
once the server is up. It records the launch in `server.json`, with who else had a
process on each GPU, and returns once the server answers. `chain.sh` then runs these
steps and stops at the first that fails or is not ready:

1. **Smoke:** both variants on the 12 rows of the team's Qwen2.5-7B pilot, one request
   at a time, from an empty cache. It is not ready (exit 2) when a readiness gate fails:
   runtime errors; more than 3% of calls capped or unreadable; more than 15% of fact
   cards dropped; more than 10% of questions falling back to grouping by text; or any
   reply not fresh from this server.
2. **Smoke replay:** the same from the cache only; every record must come out identical.
3. **Repeat check:** the first smoke question again, alone, from an empty cache; its
   record must equal the smoke record.
4. **Full run** of each variant on all 1,100 questions, then its **replay** from the
   cache only. A full run refuses to start until the three gates above have passed.
   `--accept-readiness` names smoke problems to accept, and only the four that are
   model behaviour can be named (capped calls, unreadable replies, dropped cards,
   text-grouping fallback); the full run then starts if those are all the gates list,
   and the problems accepted are recorded in its receipt and in each scored row.
5. **Stop** the server (its own process group only).

Every request is cached under the sha256 of the checkpoint revision, the protocol
digest and the payload, together; a cached record is checked field by field before
reuse, an HTTP error is kept as a receipt and never retried, and a dead server or a
reply from another model stops the run. With up to 4 or 8 requests at a time a reply depends on what it was
batched with, so the records reproduce from the cache (replay), not by asking the model
again. The runner never reads the labels; only `score` does.

Exit codes: 0 done; 1 refused, nothing done; 2 smoke or repeat check not ready (the
receipt lists the problems); 3 aborted (wrong server or tokenizer, server unreachable,
or a cache or replay mismatch), with nothing wrong saved.

## Record layout

Everything under `runs/` and `runner_versions/` comes from the Hugging Face dataset
(Level 2), apart from the 14 receipts that git keeps: each run's `run_manifest.json` and
`full/evidence_map/finished.json`.

| Path | What it is |
|---|---|
| `runs/<run>/server.json` | The launch: PID, argv, the command line as `/proc` showed it, GPUs, port, model path, memory share, free memory per GPU, who else had a process on each GPU, cache settings |
| `runs/<run>/server_release.json` | Written by `stop`: the signals sent and the processes left |
| `runs/<run>/run_manifest.json` | The protocol and its digest: code, input and tokenizer hashes, revision, vLLM path and version, launch flags (not port or memory share), decoding |
| `runs/<run>/full.log` | The chain's output |
| `runs/<run>/<stage>/requests/<key>.json` | One model call: request, server response, prompt token ids, revision, protocol digest, result, seconds. Stages: `smoke`, `repeat`, `full` |
| `runs/<run>/<stage>/request_failures/<key>.json` | An HTTP error from the server, kept and never retried |
| `runs/<run>/<stage>/<variant>/questions/<question>.json` | One question: the accepted answers, status, the pipeline's full result with its per-step trace (`native`), the request count and keys, backbone, revision and protocol |
| `runs/<run>/<stage>/<variant>/finished.json` | The stage's receipt: readiness gates, problems, call counts, workers, how the server ran and the runner's sha256 (`runner_sha256`), whose source is `runner_versions/<sha256>.py` |
| `runs/<run>/<stage>/<variant>/replay.json` | The receipt of the cache-only replay |
| `analysis/<run>/summary.csv` | One row per dataset and variant; `model` is the backbone key, so the rows join the baselines' summaries |
| `analysis/<run>/per_question.csv` | One scored row per question and variant |
| `analysis/<run>/table75_rows.csv` | The same counts in the columns of the team's 75-row results table, with the `limitation` column |
| `analysis/<run>/score_receipt.json` | The metric version, the scorer files used, record counts, accepted smoke problems and the full run's own readiness misses |
| `analysis/pairs/<backbone>/pairs.csv`, `pairs.md`, `pairs.json` | The paired tests: one row per variant, baseline and dataset; the report; and the provenance (scorer files, receipts, both revisions, how each side was served) |

## Deliberate differences

On the four backbones with baselines (Qwen2.5-7B, EXAONE-3.5-7.8B, Qwen3-32B and
Qwen3.5-35B-A3B), the pipeline's runs follow the baselines' protocol: the same
questions, checkpoint revision and decoding (temperature 0, repetition penalty 1.05,
seed 576, top-p 1.0, thinking off), and the baselines' launch apart from name, port and
memory share. Each run's `limitation` text states what still differs. The Qwen2.5-7B
rerun and the Qwen3 backbones ran on vLLM 0.32 on H200, where the baselines ran on vLLM
0.17.1 on L40S; the Qwen3 backbones add kernel-selection flags that bring back the
baselines' kernel families where vLLM 0.32 would pick others, and their `BACKBONES`
entries name the kernels that still differ. Gemma-4-31B, Llama-3.3-70B and
DeepSeek-V4-Flash have no baselines and take EXAONE's batched launch (max-num-seqs 4,
8192 batched tokens, no async scheduling) in bf16. Across backbones, family, size, weight
precision, architecture and serving all differ at once, so a cross-backbone difference
is not a size effect.

## Redactions and omissions

Left out of this snapshot: the eight vLLM server logs (`runs/*/server.log`) and an
internal report on the runs; the receipts already say how each server ran.

The literal text of a teammate's university account name, which the records hold in
paths into her course tree and in the lists of who else used a GPU at launch
(`shared_with`), was replaced by `<teammate>` in these 45 files (129 occurrences). The 40
under `runs/` and `runner_versions/` are in the Hugging Face archives (three of them,
receipts the tables read, also in git), and the 5 under `analysis/` are in git:

| Folder | Redacted files |
|---|---|
| `runner_versions/` | All nine: each runner's former default path to her tree |
| `runs/pipeline-exaone_8b/` | `run_manifest.json`, `server.json`, `server.smoke-20261125T0152Z.json`: her vLLM, checkpoint and runtime paths |
| `runs/pipeline-deepseek_v4_flash/` | `server.json`, `server.attempt-20261126T1532.json`, and the `finished.json` and `replay.json` of `smoke/` and `full/` and the `finished.json` of `repeat/`, for both variants (12 files) |
| `runs/pipeline-llama33_70b_fp8/` | `server.json`, and the `finished.json` and `replay.json` of `full/` for both variants (5 files) |
| `runs/pipeline-mistral_small4_119b/` | `server.json`, `server.attempt-20261126T1500.json`, `server.attempt-20261126T1516.json`, the `finished.json` of `smoke/`, `smoke.attempt-400/` and `repeat/` and the `replay.json` of `smoke/`, for both variants (11 files) |
| `analysis/` | `pipeline-deepseek_v4_flash/score_receipt.json`, `pipeline-llama33_70b_fp8/score_receipt.json` (`servers`), and `pairs/exaone_8b/pairs.json`, `pairs/qwen3_32b/pairs.json`, `pairs/qwen35_35b/pairs.json` (paths to her records) |

The hashes recorded when the runs were made were kept unchanged, so they still refer
to the unredacted text:

- The receipts and manifests name the runner versions by sha256 (`runner_sha256`, 81
  times), and the copies in `runner_versions/` keep those names. Each copy differs from
  the source it is named for only in that one path, so it no longer hashes to its name.
- `runs/pipeline-exaone_8b/run_manifest.json` keeps its `protocol_digest`, which the
  EXAONE-7.8B question records, receipts and request-cache keys carry. It was computed
  over the unredacted protocol, so the redacted protocol in the manifest no longer
  hashes to it. Scoring compares the digest strings and is unaffected. `run --replay`
  of this run refuses, because the model path in its `server.json` is redacted.

The replacement keeps the name out of the published text but does not make it
unrecoverable: a guessed name can be checked against these hashes. No other file
records the sha256 of a redacted file, and the unredacted originals are kept privately.

Every `summary.csv` and `per_question.csv` rescored from the downloaded records, and,
with the baseline tree, every `pairs.csv`, comes out byte for byte; EXAONE-7.8B's
rebuilt `pairs.md` names its server by the redacted path instead of `wolf`.

## Licenses

The code and documentation in this folder are the team's, under the MIT License in the
repository's `LICENSE`. The run records, in `runs/` and in the Hugging Face dataset, are
not covered by it:

- The prompts in the request caches and the question records quote the benchmarks'
  questions and documents. RGB-derived text stays under CC BY-NC-SA 4.0 (non-commercial,
  adaptations under the same license) and ConflictBank-derived text under CC BY-SA 4.0;
  RAMDocs is under the MIT License.
- The replies in the request caches, and the answers derived from them, are model
  outputs and keep each model's terms. EXAONE-3.5-7.8B-Instruct-AWQ's outputs
  (`runs/pipeline-exaone_8b`, revision `f2699f35`) remain the property of its licensor,
  LG Management Development Institute Co., Ltd., may be used and shared for research
  purposes only, and may not be used to develop or improve other models; a publication
  of results from them credits the licensor and names the model and its version. Use of
  Llama 3.3 follows its Acceptable Use Policy. The Qwen, Gemma 4, DeepSeek-V4 and Mistral
  terms make no claim on outputs.
- No model weights, tokenizer files or license files of any model are in this folder
  or in the dataset.

`NOTICE` at the repository root lists every third-party item with its source and license.
