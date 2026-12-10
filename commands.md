# Commands

Every command the project uses, with its arguments. Install steps are in `README.md`.

1. [Set up a terminal](#1-set-up-a-terminal)
2. [Chat with the model](#2-chat-with-the-model)
3. [Try the pipeline on one question](#3-try-the-pipeline-on-one-question)
4. [Run a benchmark](#4-run-a-benchmark)
5. [Run every experiment](#5-run-every-experiment)
6. [Watch a run](#6-watch-a-run)
7. [Batch jobs](#7-batch-jobs)
8. [Results](#8-results)

## 1. Set up a terminal

Every new terminal, on a GPU node. Without it, `python` is not found.

```bash
cd ~/projects/conflict_aware_RAG
module load mamba/latest
source activate /scratch/$USER/conflict_aware_RAG/envs/vllm
```

The weights and vLLM's compile cache live on scratch (home has little space). `models/` and
`cache/` in the project link there, and `src/interface.py` and the batch scripts look in
them; `RAG_MODEL_DIR` points elsewhere. Both are git-ignored. To make the links again:

```bash
ln -s /scratch/$USER/conflict_aware_RAG/models models
ln -s /scratch/$USER/conflict_aware_RAG/cache cache
```

## 2. Chat with the model

```bash
python -m src.interface
```

`/reset` clears the history. Ctrl-C or Ctrl-D quits and stops the model.

## 3. Try the pipeline on one question

```bash
python -m src.pipeline --trace
```

Runs the pipeline on the built-in example ("When was Avatar released?", six documents) and
prints the answer, its status and what it cost: about 11 model calls, a minute or two once
the model has started. Do this before a full benchmark, to see that the model follows the
prompts.

| Argument | Meaning |
|---|---|
| `file` | Your own question, as a JSON file: `{"question": "...", "documents": [{"text": "..."}]}`. Without it, the Avatar example |
| `--mode disagree` (default) | A contradiction that nothing settles is reported as "sources disagree", with both sides |
| `--mode forced` | The pipeline picks the better-supported side instead, and marks the pick as forced |
| `--memory` | The model's own knowledge may break ties, as a last resort. Off by default |
| `--near-copy-entity-check` | Before labeling, checks answers that sit under different entities but come from nearly identical documents (a common way misinformation is constructed), and moves them under one entity if the model confirms it with quotes. Off by default |
| `--verify-entities` | After the map, two entities with conflicting answers stay apart only if the documents show a quoted difference other than the answer itself; otherwise they become one entity, so a document whose answer was swapped is seen as a contradiction. Off by default; kept in the final configuration if it scores at least as well on the dev set (section 5) |
| `--trace` | Also prints what every step recorded |
| `--backend` | As in section 4 |

## 4. Run a benchmark

| Command | Method | Calls per question | Time (vLLM) | Reproduced (vLLM) | Reported |
|---|---|---|---|---|---|
| `python -m src.benchmark_ramdocs_baseline` | Plain RAG, one prompt with all documents | 1 | about 40 min | 26.4 ± 3.9 (shuffled: 25.4 ± 3.8) | 20.6 |
| `python -m src.benchmark_ramdocs_madam` | MADAM-RAG, the authors' own code | 18 | about 8 h | 27.8 ± 3.9 | 26.4 |
| `python -m src.benchmark_ramdocs_pipeline` | Our pipeline (`src/pipeline.py`), forced | 8.4 (9.4 with `--memory`) | about 3.5 h | 38.8 ± 4.3 (same with `--memory`; shuffled: 35.6 ± 4.2) | |
| `python -m src.benchmark_ambigdocs_baseline` | AmbigDocs: the paper's own prompt | 1 | about 40 min (estimate) | not run yet | GPT-4 EAR 0.473 (no Qwen in the paper) |
| `python -m src.benchmark_ramdocs_pipeline --data ambigdocs` | AmbigDocs: our pipeline | about 6 (estimate) | about 3 h (estimate) | not run yet | |
| `python -m src.benchmark_conflicts_typing` | CONFLICTS: the paper's prompt for naming the conflict type | 1 | about 1 h (estimate) | not run yet | 53.1 (Qwen2.5-72B, type accuracy) |
| `python -m src.benchmark_ramdocs_pipeline --data conflicts` | CONFLICTS: our pipeline's relation labels as the conflict type | about 20 (estimate) | about 9 h (estimate) | not run yet | |

Add 5 to 25 minutes for the model to start. Rerunning a command resumes an interrupted run.
The times are for one question at a time, as these runs were measured; runs now ask 16 at
once, which is roughly 3-4 times faster (section 5).

### Arguments

`-h` prints them.

| Argument | Value | Commands | Meaning |
|---|---|---|---|
| `--backend` | `vllm` (default) | all | vLLM server, AWQ 4-bit weights. Fast. For development |
| `--backend` | `hf` | all | Hugging Face transformers, NF4 4-bit weights, as in the MADAM-RAG paper. Much slower. For final numbers |
| `--mode` | `forced` (default here) | pipeline benchmark | A contradiction that nothing settles: pick the better-supported answer. The score to compare with MADAM-RAG |
| `--mode` | `disagree` | pipeline benchmark | Report both sides and list neither. RAMDocs then counts the question as wrong; the report shows how often the pipeline was right when it did answer |
| `--memory` | (flag) | pipeline benchmark | The model's own knowledge may break ties, as a last resort. Off by default |
| `--data` | `ramdocs` (default), `dev`, `val`, `ambigdocs`, `conflicts` | RAMDocs benchmarks and the pipeline | The questions. `ramdocs`: the test set, never tune on it. `dev`: 200 RAMDocs-style questions built from AmbigDocs train; all tuning is done here. `val`: 200 built from AmbigDocs dev, held out to confirm a fixed change. Built by `src/devsets.py` on first use. `ambigdocs`: the AmbigDocs test benchmark, first 500 questions, its own score (`src/ambigdocs.py`). `conflicts`: the CONFLICTS benchmark, 458 questions, conflict-type accuracy (`src/conflicts.py`). Writes `<data>-<method>-<backend>.jsonl` |
| `--shuffle` | (flag) | all | Each question's documents in a fixed random order (seed 576 and the question's index). RAMDocs' own order is not random: document 1 is never misinformation. Writes its own file, `...-shuffled-...` |
| `--ablate` | `verify`, `map`, `explain`, `labels`, `adjudicate` (repeatable) | pipeline benchmark, `src.pipeline` | Switch one step off to measure what it adds: `verify` keeps cards whose quote isn't in the document; `map` puts every card under one entity and sense; `explain` skips looking for an explanation; `labels` calls every difference under one entity a contradiction; `adjudicate` settles contradictions by counting documents. Run on the dev set. File name gets `-no-<step>` |
| `--near-copy-entity-check` | (flag) | pipeline benchmark | Check near-identical documents filed under different entities (see section 3). Off by default. On the dev set it changed nothing (0 of 38 flagged pairs joined) |
| `--verify-entities` | (flag) | pipeline benchmark | Keep two entities apart only if a quoted detail other than the answer tells them apart (see section 3). File name gets `-verify-entities` |

`--backend hf` needs the extra installs under "Paper setup" in `README.md`.

```bash
python -m src.benchmark_ramdocs_pipeline                   # forced, the score to compare
python -m src.benchmark_ramdocs_pipeline --memory          # forced, memory may break ties
python -m src.benchmark_ramdocs_pipeline --mode disagree   # may answer "sources disagree"
python -m src.benchmark_ramdocs_pipeline --near-copy-entity-check   # forced, with the near-copy check
python -m src.benchmark_ramdocs_pipeline --shuffle          # forced, documents shuffled
python -m src.benchmark_ramdocs_pipeline --data dev   # the dev set (about 1.5 h)
python -m src.benchmark_ramdocs_pipeline --data dev --ablate map   # the same without the evidence map
python -m src.benchmark_ramdocs_baseline --shuffle          # plain RAG, documents shuffled
python -m src.benchmark_ramdocs_madam --backend hf
```

Each combination writes its own file (section 8), so they don't mix.

### AmbigDocs

```bash
python -m src.benchmark_ambigdocs_baseline           # the paper's prompt
python -m src.benchmark_ramdocs_pipeline --data ambigdocs   # our pipeline
```

The second benchmark: questions about a name several things share, one document per
entity, no misinformation documents. First 500 test questions, at most 5 documents each, shown as
"title | text". Scored with the paper's own measures, rewritten in `src/ambigdocs.py`:
entity-answer recall (EAR, the main one), answer recall, entity recall, and the share of
complete, partial, ambiguous, merged and empty answers. The score counts words anywhere in
the output, so the report also gives the output's length. Results in
`runs/ambigdocs-<method>-<backend>.jsonl`.

### CONFLICTS

```bash
python -m src.benchmark_conflicts_typing                    # the paper's typing prompt
python -m src.benchmark_ramdocs_pipeline --data conflicts   # our pipeline
```

The third benchmark: 458 questions with Google results, each labelled with its kind of
conflict (no conflict, complementary, opinions, outdated, misinformation). Scored: whether
the method names the right kind (the paper's Table 4: Qwen2.5-72B prompted, 53.1). Our
pipeline's kind is its most serious relation, mapped as in `src/conflicts.py`. The paper's
judging of the answers themselves (with Gemini and unpublished prompts) is not reproduced.
Results in `runs/conflicts-<method>-<backend>.jsonl`.

### Development and validation sets

```bash
python -m src.devsets   # build both sets and print their statistics (seconds, no GPU)
```

200 dev and 200 validation questions built with RAMDocs' recipe from AmbigDocs train and
dev, which share no question, name or passage with RAMDocs. Benchmarks build them on first
use; the files are identical every time. Prompts and thresholds are tuned on `--data dev`
only; `--data val` is run once a change is fixed. It has one document per answer
(RAMDocs: 1 to 3), so its scores are not comparable with RAMDocs'.

### Smoke test before a full run

```bash
python -u -m src.benchmark_ramdocs_pipeline --check 10 --memory 2>&1 | tee runs/check.log
```

Starts the model, runs 10 questions spread over RAMDocs with the run's settings, asks one
again, and ends with `PASS` or `FAIL`. Prints no answers and no score, and writes
nothing to the run files. About 20 to 35 min, mostly model startup.

### Keep a run going after the terminal closes

A run started the plain way stops when its terminal closes. Started like this, it keeps
going until it finishes or the session's time runs out:

```bash
setsid nohup python -m src.benchmark_ramdocs_pipeline > runs/pipeline.log 2>&1 &
```

| What | Command |
|---|---|
| Watch it (Ctrl-C stops only the viewer) | `tail -f runs/pipeline.log` |
| Is it still running? | `pgrep -af benchmark_ramdocs` |
| Stop it | `pkill -f benchmark_ramdocs_pipeline` |

For another benchmark, change the module name and the log name. Start it once only: two
runs of the same command write to the same file.

Several runs, one after another, each with its own log. This one runs RAMDocs without and
with memory:

```bash
setsid nohup sh -c 'python -m src.benchmark_ramdocs_pipeline > runs/pipeline.log 2>&1; python -m src.benchmark_ramdocs_pipeline --memory > runs/pipeline-memory.log 2>&1' > /dev/null 2>&1 &
```

| What | Command |
|---|---|
| Watch the current step | `tail -f runs/pipeline.log`, then `runs/pipeline-memory.log` |
| Stop all of it | `pkill -f "python -m src"` |

Don't edit `src/pipeline.py` or `src/benchmark_ramdocs_pipeline.py` while it runs: the later
steps would run changed code.

### Fixed in the code

These are not arguments. Changing one makes an existing run file refuse to resume.

| Setting | Value | Where |
|---|---|---|
| Decoding, baseline and MADAM-RAG | Greedy, 128 new tokens, repetition penalty 1.05 | `DECODING` in `src/ramdocs.py` |
| Decoding, our pipeline | Greedy, repetition penalty 1.05; 60 to 1024 new tokens, by step | `DECODING` and the `s.ask(...)` calls in `src/pipeline.py` |
| Pipeline thresholds (first values, not tuned) | Quote match 0.8, copy 0.8, majority on, clearly ahead 2 times, memory confidence 90 | Top of `src/pipeline.py` |
| vLLM server flags | 16 questions at once (`WORKERS`), no prefix caching. Runs made before 2026-12-09 asked one at a time | `SERVE_ARGS` in `src/ramdocs.py` |
| MADAM-RAG rounds | 3 | `ROUNDS` in `src/benchmark_ramdocs_madam.py` |
| Model folders | One per backend | `MODELS` in `src/interface.py` |

Any edit to `src/pipeline.py` or `src/benchmark_ramdocs_pipeline.py` counts as a change for
an unfinished pipeline run.

## 5. Run every experiment

```bash
python -m src.experiments --list   # the plan, what is done, hours left (no GPU)
python -m src.experiments          # run what is missing, in order, on one model server
python -m src.results              # all tables from the run files (no GPU)
```

`src/experiments.py` runs every experiment of the study in order of priority, starting the
model server once for all of them. Rerunning continues where it stopped. It first runs the
pipeline with `--verify-entities` on the dev set; the final configuration keeps entity
verification if that scores at least as well as without it (a rule fixed before the run).
The decision is saved in `runs/selection.json` and never changed. Then, with the final
configuration, every comparison with a published method first: the validation set (plain
RAG, pipeline), RAMDocs in its original order (pipeline) and shuffled (pipeline,
MADAM-RAG), AmbigDocs and CONFLICTS (each with its paper's prompt). Then the ablations on
the validation set, MADAM-RAG on the validation set, and entity verification switched the
other way on AmbigDocs and CONFLICTS. At the one-at-a-time pace of the earlier runs that is
about 58 h; asking 16 questions at once, roughly 15-19 h (an estimate; each run's progress
line shows the real pace). The first ten runs, roughly 8-11 h, give every comparison with
the published methods.

As a batch job (12-hour limit). The second line queues another job now, which starts when
the first ends and continues its work:

```bash
job=$(sbatch --parsable -o runs/experiments-%j.log scripts/run_experiments.sbatch /scratch/$USER/conflict_aware_RAG/envs/vllm/bin/python)
sbatch -d afterany:${job%%;*} -o runs/experiments-%j.log scripts/run_experiments.sbatch /scratch/$USER/conflict_aware_RAG/envs/vllm/bin/python
```

Only one runner can work at a time (a lock on `runs/.experiments.lock`); a second one stops
at once with a message. `--list` and `src.results` only read the run files, so they are safe
to use while a job runs.

On a GPU node of your own, kept running after the terminal closes:

```bash
setsid nohup sh -c 'for i in 1 2 3; do python -m src.experiments && break; done' >> runs/experiments.log 2>&1 &
```

To check the AmbigDocs score against the authors' own scorer (no GPU; the scorer needs
`nltk` with its stopwords, and `rouge-score`):

```bash
python -m src.export_ambigdocs   # exports each finished AmbigDocs run and prints our numbers in the scorer's format
cd runs/ambigdocs-official/scorer/run && python ../../../../benchmarks/AmbigDocs/reference/eval.py 0 pipeline-forced-verify-entities
```

The scorer prints R, Entity and EWR (the paper's EAR, with the answer categories), then
stops at Disambig-F1, which needs a separate reader's predictions.

`src/results.py` prints every table in Markdown and writes `runs/results.md` and
`runs/results.tex` (LaTeX, booktabs): the RAMDocs-style sets with 95% intervals, stricter
measures and cost, paired McNemar tests, scores by number of misinformation documents,
RAMDocs' document order, AmbigDocs (also with the pipeline's rejected answers removed) and
CONFLICTS (with a most-frequent-type floor), each with a paired test against the paper's
prompt, the ablations and entity verification. A missing or unfinished run shows "-". The
README's "Evaluation protocol" says what each comparison rests on.

## 6. Watch a run

The run's own terminal shows one progress line: questions answered, minutes elapsed,
minutes left. For more, open a second terminal (section 1) and use any of these. Ctrl-C
stops only the viewer.

| What | Command |
|---|---|
| Server log: loading during startup, then tokens per second | `tail -f logs/vllm.log` |
| GPU memory and load, every 5 s | `watch -n 5 nvidia-smi` |
| How many questions are saved | `wc -l runs/ramdocs-pipeline-forced-vllm.jsonl` (minus 1 for the settings line) |

Each finished question as it is saved (number of calls, question, final answer). Start it
after the run prints `vLLM ready`, with the run's own file name:

```bash
tail -n +2 -f runs/ramdocs-pipeline-forced-vllm.jsonl | python -c "
import sys, json
for line in sys.stdin:
    a = json.loads(line)
    print(f\"q{a['id']} | {a['calls']} calls | {a['question']}\n   {a['output'][:300]}\n\", flush=True)"
```

## 7. Batch jobs

A batch job runs on its own GPU node without a terminal. Submit from a set-up terminal
(section 1).

```bash
sbatch -p public -q public --gres=gpu:a100:1 -c 8 --mem=64G -t 10:00:00 -o runs/pipeline-%j.log \
  --wrap "python -m src.benchmark_ramdocs_pipeline"
```

| Argument | Meaning |
|---|---|
| `-p public -q public` | Partition and queue |
| `--gres=gpu:a100:1` | One A100 |
| `-c 8 --mem=64G` | 8 CPUs, 64 GB of RAM |
| `-t 10:00:00` | Time limit, 10 hours (use 12 for MADAM-RAG, which takes about 8) |
| `-o runs/pipeline-%j.log` | Log file; `%j` becomes the job number |
| `--wrap "..."` | The command to run |
| `--begin=02:30` | Optional: don't start before 02:30 |
| `--test-only` | Optional: check the command and print the expected start, without submitting |

Never let two runs of the same command overlap: they write to the same file. To continue a
terminal run after its session ends, submit with `--begin` set after that time.

| What | Command |
|---|---|
| Your jobs: waiting (`PD`) or running (`R`), time used and left | `squeue -u $USER -o "%.10i %.20j %.3t %.10M %.10L %R"` |
| Progress, and the score at the end | `tail -c 600 runs/pipeline-<job>.log` |
| Cancel | `scancel <job>` |

## 8. Results

Results are in `runs/ramdocs-<method>-<backend>.jsonl`: one settings line, then one line
per question.

| Method in the file name | Command |
|---|---|
| `baseline` | `src.benchmark_ramdocs_baseline` |
| `madam` | `src.benchmark_ramdocs_madam` |
| `pipeline-forced` | `src.benchmark_ramdocs_pipeline` |
| `pipeline-forced-memory` | `src.benchmark_ramdocs_pipeline --memory` |
| `pipeline-disagree` | `src.benchmark_ramdocs_pipeline --mode disagree` |
| `pipeline-disagree-memory` | `src.benchmark_ramdocs_pipeline --mode disagree --memory` |
| `pipeline-forced-near-copy-entity` | `src.benchmark_ramdocs_pipeline --near-copy-entity-check` |
| `pipeline-forced-verify-entities` | `src.benchmark_ramdocs_pipeline --verify-entities` |
| `<any pipeline>-no-<step>` | the same command with `--ablate <step>` |
| `<any of the above>-shuffled` | the same command with `--shuffle` |

A dev or validation run's file starts with `dev-` or `val-` instead of `ramdocs-`; an AmbigDocs or
CONFLICTS run's with `ambigdocs-` or `conflicts-`. `runs/selection.json` records the final
configuration chosen on the dev set (section 5); `runs/results.md` and `runs/results.tex` hold the
tables.

A pipeline line also holds the question's status, its entries (each answer with its
sources and basis) and the trace of every step.

| What | How |
|---|---|
| Print the score of a finished run again (no GPU) | Run its benchmark command again |
| Finish an interrupted run | Run its benchmark command again |
| Start a run over | Move its file aside first: `mv runs/ramdocs-pipeline-forced-vllm.jsonl runs/old-pipeline-forced.jsonl` |
