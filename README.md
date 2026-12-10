# Conflict-aware RAG

Retrieval-augmented question answering when the documents disagree. A single prompt mixes
two questions that need different handling: what kind of disagreement this is (different
entities that share a name, different senses of the question, different times,
complementary facts, opinions, or a real contradiction), which decides the form of the
answer; and who is right, which only a real contradiction raises and only quoted evidence
should settle. The pipeline keeps them apart. It is compared with plain RAG and MADAM-RAG
on RAMDocs, AmbigDocs and CONFLICTS, and on two held-out RAMDocs-style sets, with
Qwen2.5-72B-Instruct for every method.

## Method

`src/pipeline.py`, one question at a time:

| Step | What it does |
|---|---|
| 1 intake | Notes whether the question names a time and whether its answer can change |
| 2 retrieve | The documents given with the question are the collection |
| 3 extract | Each document separately: fact cards (entity, sense, answer, as-of date, claim kind, attribution, a verbatim quote) |
| 4 verify | A card is kept only if its quote is in its document |
| 5 map | Cards grouped by entity, sense and answer; near-copies count as one source |
| 5b entity verification | Two entities with conflicting answers stay apart only if quoted details other than the disputed answer tell them apart; otherwise they are one entity, and the answers a contradiction |
| 6 explain | Looks for a quoted explanation before anything is called a contradiction |
| 7 label | Each pair of answers gets one of seven relations (agree, different entity, different sense, different time, complementary, opinion, contradiction) |
| 8 adjudicate | Contradictions only: source information, other facts in the documents, a clear majority of independent sources |
| 9 answer | One entry per entity and sense, each with its sources and the reason it was kept |

```python
from src.pipeline import run
result = run(llm, question, [{"text": ...}, ...], mode="forced", verify_entities=True)
result["response"], result["entries"], result["trace"]
```

`mode="forced"` picks the better-supported side of a contradiction nothing settles;
`"disagree"` reports both sides.

## Results

Qwen2.5-72B-Instruct (AWQ) on vLLM, greedy decoding, the same documents for every method.
RAMDocs-style sets: exact match (%); AmbigDocs: entity-answer recall; CONFLICTS:
conflict-type accuracy (%). For the AmbigDocs and CONFLICTS rows, the baseline is each
paper's own prompt.

| Method | RAMDocs | RAMDocs, shuffled | Validation | AmbigDocs | CONFLICTS | Calls / question |
|---|---|---|---|---|---|---|
| Plain RAG / the paper's prompt | 26.4 | 25.4 | 32.0 | 0.493 | 50.9 | 1 |
| MADAM-RAG | 27.8 | 27.0 | 36.5 | | | 18.2 |
| Ours | **40.0** | **38.4** | **55.0** | **0.638** | 33.0 | 10.9 |

Against MADAM-RAG, ours is right on more questions in each RAMDocs-style set (exact
McNemar test, p < 1e-5). Conflict-type classification is where it falls short: on web
results it reads differently worded answers as different entities, and so rarely predicts
"no conflict". Every table, with 95% intervals, paired tests, stricter measures, cost,
ablations and the effect of each document order, is in `runs/results.md` (LaTeX:
`runs/results.tex`), built from the run files in `runs/` by `python -m src.results`.

## Reproduce

```bash
pip install -e ".[serve]"
huggingface-cli download Qwen/Qwen2.5-72B-Instruct-AWQ --revision 698703eae6604af048a3d2f509995dc302088217 \
  --local-dir models/Qwen2.5-72B-Instruct-AWQ
```

The weights (39 GB) go to `models/`, which may be a link to larger storage; `RAG_MODEL_DIR`
points elsewhere. The benchmarks download themselves at pinned versions on first use. One
A100-80GB is enough.

```bash
python -m src.experiments --list   # every run of the study and what is done (no GPU)
python -m src.experiments          # run what is missing, in order, on one vLLM server
python -m src.results              # every table (no GPU)
```

The first run selects the final configuration on the dev set (see the protocol below).
Runs are resumable: answers are saved as they arrive, and rerunning asks only the missing
questions. On SLURM, `scripts/run_experiments.sbatch` runs the same in 12-hour jobs, each
continuing where the last stopped.

Single runs:

```bash
python -m src.pipeline --trace                        # the pipeline on a built-in example
python -m src.benchmark_ramdocs_baseline              # plain RAG
python -m src.benchmark_ramdocs_madam                 # MADAM-RAG
python -m src.benchmark_ramdocs_pipeline --verify-entities           # ours
python -m src.benchmark_ambigdocs_baseline            # AmbigDocs, the paper's prompt
python -m src.benchmark_conflicts_typing              # CONFLICTS, the paper's prompt
```

`--data ramdocs|dev|val` picks the set and `--shuffle` the document order; the pipeline
also takes `--data ambigdocs|conflicts`. `--backend hf` runs Hugging Face transformers
with NF4 weights instead of vLLM, as in the MADAM-RAG paper (`pip install -e ".[hf]"`,
full weights at revision 495f39366efef23836d0cfae4fbe635880d2be31 in
`models/Qwen2.5-72B-Instruct`). Every command and option: `commands.md`.

## Files

| Path | Contents |
|---|---|
| `src/pipeline.py` | The method |
| `src/interface.py` | Starts the vLLM server (or loads the model with transformers) and sends requests |
| `src/ramdocs.py` | Shared harness: data, what a method may see, resumable runs, RAMDocs exact match |
| `src/benchmark_ramdocs_baseline.py` | Plain RAG, the MADAM-RAG paper's prompt |
| `src/benchmark_ramdocs_madam.py` | MADAM-RAG, the authors' code at a pinned hash |
| `src/benchmark_ramdocs_pipeline.py` | The pipeline on any benchmark, and a smoke test |
| `src/ambigdocs.py`, `src/benchmark_ambigdocs_baseline.py` | AmbigDocs: data, score, the paper's prompt |
| `src/conflicts.py`, `src/benchmark_conflicts_typing.py` | CONFLICTS: data, score, the paper's prompt |
| `src/devsets.py` | The dev and validation sets |
| `src/experiments.py` | Every experiment, in order, on one server |
| `src/results.py` | Every table |
| `src/export_ambigdocs.py` | AmbigDocs runs in the input format of the authors' scorer |
| `scripts/run_experiments.sbatch` | The experiments as a SLURM job |
| `runs/` | Run files (every answer with its trace and cost), `selection.json`, the tables |
| `commands.md` | Every command and option |

## Evaluation protocol

What every comparison in `src/results.py` rests on, and where each choice is made.

**Benchmarks.**
- RAMDocs (`src/ramdocs.py`): all 500 questions. In the file's order the first document is
  never misinformation (first documents: 476 correct, 24 noise, 0 misinformation), so
  position carries information; every method is also run with the documents shuffled
  (fixed seed 576, the same order for every method), where it carries none.
- AmbigDocs (`src/ambigdocs.py`): the authors' gold-document setting: the first 500 test
  questions, each with its own documents (at most 5, in a seeded order), shown as
  "title | text".
- CONFLICTS (`src/conflicts.py`): all 458 questions, at the pinned commit of the authors'
  data; each search result as URL, title, snippet, date (when readable) and its 512-token
  text window.
- Dev and validation sets (`src/devsets.py`): 200 questions each, built with RAMDocs'
  recipe from AmbigDocs train (dev, for tuning) and AmbigDocs dev (validation, held out).
  Misinformation is made by string substitution, with no model involved. They share no
  question and no document with any test set. RAMDocs and the AmbigDocs subset share 36
  questions (RAMDocs was built from AmbigDocs test); both are test sets.

**What a method sees.** The question and the documents' contents, nothing else
(`ramdocs.shown`): gold and wrong answers, document types and conflict types never reach
a method. Within a benchmark, every method gets the same documents in the same order.

**Baselines, as published.**
- Plain RAG: the MADAM-RAG paper's concatenated prompt (arXiv:2504.13079, Appendix E).
  Reproduced 26.4 on RAMDocs, reported 20.6.
- MADAM-RAG: the authors' own script at a pinned SHA-256, called as their `main()` calls
  it (the documents' texts, 3 rounds). Reproduced 27.8, reported 26.4.
- AmbigDocs: the authors' gold-only prompt and layout (their `src/eval/qa.py`), up to
  300 new tokens.
- CONFLICTS: the paper's conflict-typing prompt (arXiv:2506.08500, Figure 2) verbatim. The
  paper does not say how results are joined; they are numbered [1], [2], ....

**Model and decoding, the same for every method.** Qwen2.5-72B-Instruct (AWQ) on vLLM,
greedy, repetition penalty 1.05 (Qwen2.5's default generation setting, which the MADAM-RAG
authors' Hugging Face code applies). New tokens: 128 for the RAMDocs methods and 300 for
the AmbigDocs prompt, as in the authors' code; 300 for the CONFLICTS prompt, whose paper
gives no cap; the pipeline's steps have their own caps (60 to 1024). Runs since
2026-12-09 let vLLM batch up to 16 requests, which is not reproducible token for token;
earlier runs asked one at a time. Each run file records its data and code hashes, the
model revision, package versions, GPU, server flags and decoding.

**Scores.**
- RAMDocs-style sets: the paper's exact match (no scorer is public): every gold answer
  listed and no answer that only misinformation supports, after the authors'
  normalization, read from the "All Correct Answers" list that all three methods write.
  One function scores every method. Because extra answers cost nothing there, the tables
  add the exact answer set, the share of outputs listing a wrong answer, and the number
  of answers listed.
- AmbigDocs: the authors' answer recall, entity recall, entity-answer recall (EAR) and
  answer categories, written again because their code has no license.
  `src/export_ambigdocs.py` exports any run for their own scorer, to check that the
  numbers agree. One deliberate difference: their code shows a random 5 documents but
  scores the first 5 (different for 15 of 500 questions); here the same 5 are shown and
  scored. The measures count words anywhere in the output, and the pipeline's explanation
  names the answers it rejected, so it is also scored with those removed.
- CONFLICTS: accuracy of the conflict type. The pipeline's type comes from its relation
  labels by a rule fixed before any CONFLICTS run (`conflicts.TYPE_OF`: the highest kind
  found, in the paper's order). A row that always answers the most frequent type gives
  the floor.

**Tuning and selection.** The pipeline was frozen before any test result: its first
RAMDocs run used its first, untuned prompts, and the code since gives identical outputs
with the later options off (checked with a scripted model on 250 RAMDocs questions).
Thresholds are first values, never tuned. One change was made afterwards, entity
verification, from failures on the dev set only. It is kept if it scores at least as well
on the dev set as the pipeline without it, a rule fixed before its run; the decision is
written once to `runs/selection.json`, and that one configuration is used on every
benchmark. In the dev and validation sets every misinformation document is a copy with the
answer swapped, the case entity verification targets, so it is also switched the other
way on AmbigDocs, where every join of two entities is an error, and on CONFLICTS.

**Statistics.** 95% intervals; for two methods on the same questions, the exact McNemar
test (right or wrong) or, for AmbigDocs' EAR, the exact sign test. Calls and tokens per
question are reported for every method.
