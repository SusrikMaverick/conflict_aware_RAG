"""RAMDocs: what every method's benchmark shares. The data, the paper's score, and a
resumable run.

A method is a function `answer(llm, row)` that answers one question and returns
{"output", "calls", "prompt_tokens", "completion_tokens", "capped", ...}. `main` runs it
over the 500 questions and prints exact-match accuracy, plus the LLM calls and tokens used.

Resumable, without changing the result:
- Each answer is appended to runs/ramdocs-<method>-<backend>.jsonl as soon as it arrives,
  and a rerun asks only the questions missing from that file.
- Requests go to the model one at a time, and the vLLM server keeps no cached prompt
  prefixes, so every answer is computed the same way whatever ran before it. (With
  batching, vLLM's greedy output can depend on which other requests share the batch.)
- A resumed run first re-asks a few answered questions and stops unless they come back
  identical.
- The file's first line records everything that decides the answers (data, method,
  backend, model revision, library versions, GPU, server flags, decoding). A rerun under
  different settings refuses to add to the file.
- No score is printed until all 500 are in. Once they are, a rerun just rescores,
  without the GPU.

A method with arguments of its own adds them to `parser(title)`, parses them, and passes
the backend and `--shuffle` on to `main`.

`--shuffle` puts each question's documents in a random order, the same every time (a
fixed seed per question). RAMDocs' own order is not random: document 1 is never
misinformation and the off-topic documents come last, so a method could gain from the
order alone. A shuffled run goes to its own file, ramdocs-<method>-shuffled-<backend>.jsonl.

`--data` picks the questions: RAMDocs (the test set, default); the RAMDocs-style "dev"
(tuning) or "val" (held-out validation) set built from AmbigDocs train and dev
(`src/devsets.py`), with the same fields and scorer; or
"ambigdocs" or "conflicts", benchmarks with their own data and score (`src/ambigdocs.py`,
`src/conflicts.py`). A run goes to <data>-<method>-<backend>.jsonl.
"""
import argparse
import hashlib
import importlib
import json
import random
import re
import string
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from src.interface import LLM, MODELS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "RAMDocs" / "RAMDocs_test.jsonl"
DATA_URL = ("https://huggingface.co/datasets/HanNight/RAMDocs/resolve/"
            "9c041bfd158c603b615883d9a931b00cbc141494/RAMDocs_test.jsonl")  # unchanged since the paper

# The paper's decoding: greedy, 128 new tokens. Their Hugging Face greedy decoding still
# applied Qwen's default repetition penalty, so we set it too.
DECODING = {"temperature": 0, "max_tokens": 128, "extra_body": {"repetition_penalty": 1.05}}

# Questions asked at once; vLLM decodes them together in one batch, and reuses no cached
# prompt prefixes. Generating is limited by reading the weights from GPU memory, so a batch
# of 16 takes little longer per token than one sequence: a run is roughly 3-4 times faster.
# The price: a batch's numerics can change a few greedy outputs, so a rerun is no longer
# identical token for token. Runs before 2026-12-09 asked one question at a time
# ("--max-num-seqs 1"), which is; each run file records its setting.
WORKERS = 16
SERVE_ARGS = ["--max-num-seqs", str(WORKERS), "--no-enable-prefix-caching"]
CHECKS = 3  # answered questions re-asked when a run resumes
FAILURES = 5  # questions failing in a row that stop a run (the server is likely down)
SHUFFLE_SEED = 576  # --shuffle: each question's order comes from this seed and its index

PACKAGES = {"vllm": ["vllm"], "hf": ["transformers", "torch", "bitsandbytes", "accelerate"]}
PUNCT = set(string.punctuation + "‘’“”–—")


def normalize(s):
    """Lowercase, drop punctuation and articles, collapse spaces (as in MADAM-RAG's code)."""
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def words(answer):
    """Regex matching a normalized answer as whole words of normalized text."""
    return re.compile(rf"(?<!\S){re.escape(answer)}(?!\S)")


def score(output, gold, wrong):
    """The paper's strict exact match: the answer list has every gold answer and no
    answer that only misinformation documents support."""
    listed = re.search(r"All Correct Answers:(.*?)(?:Explanation:|$)", output, re.S | re.I)
    text = normalize(listed.group(1) if listed else output)
    gold = {normalize(g) for g in gold}
    if not all(words(g).search(text) for g in gold):
        return False
    for g in gold:  # so "football" inside "american football" doesn't count as a wrong answer
        text = words(g).sub("|", text)
    wrong = {normalize(w) for w in wrong} - gold  # 11 questions also list a gold answer as wrong
    return not any(words(w).search(text) for w in wrong)


DATASETS = {"ramdocs": "RAMDocs", "dev": "RAMDocs-style dev set", "val": "RAMDocs-style validation set",
            "ambigdocs": "AmbigDocs", "conflicts": "CONFLICTS"}  # --data: its name in reports
OWN_SCORE = {"ambigdocs": "src.ambigdocs", "conflicts": "src.conflicts"}  # benchmarks with their own data and score


def load(data="ramdocs"):
    """The rows of `data` (a key of DATASETS) and the file's SHA-256. RAMDocs is
    downloaded and the dev and validation sets built on first use."""
    if data in OWN_SCORE:
        return importlib.import_module(OWN_SCORE[data]).load()
    if data == "ramdocs":
        path = DATA
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DATA_URL, path)
    else:
        from src import devsets
        path = devsets.path(data)
        if not path.exists():
            devsets.build()
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.decode().splitlines()], hashlib.sha256(raw).hexdigest()


def shuffled(rows):
    """The rows with each question's documents in a fixed random order. A document keeps
    its labels, so the score is computed exactly as before."""
    out = []
    for i, row in enumerate(rows):
        documents = list(row["documents"])
        random.Random(f"ramdocs-{SHUFFLE_SEED}-{i}").shuffle(documents)
        out.append({**row, "documents": documents})
    return out


def settings(data_sha256, backend, method, data="ramdocs"):
    """Everything that decides the answers. A run file only takes answers made with these.
    `method` is the method's own part: its name and what fixes its prompts."""
    model = MODELS[backend]
    downloads = Path(model, ".cache", "huggingface", "download").glob("*.metadata")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return json.loads(json.dumps({
        "benchmark": DATASETS[data] if data != "ramdocs" else "RAMDocs", "data_sha256": data_sha256, "backend": backend,
        "model": model, "model_revision": sorted({p.read_text().split("\n")[0] for p in downloads}),
        "versions": {p: version(p) for p in PACKAGES[backend]}, "gpu": gpu.strip(),
        "serve_args": SERVE_ARGS if backend == "vllm" else [], "decoding": DECODING,
        **method,  # last: a method that decodes differently says so here
    }))


def read_run(path, repair=False):
    """The run file's settings and its answers by question index; (None, {}) if there are
    none yet. Ignores a partial last line (one being written, or left by a kill mid-write).
    `repair` also removes it from the file: only for the run that is about to append to it,
    never while another process may be writing."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        if repair and path.exists():
            path.write_text(text, encoding="utf-8")
    if not text:
        return None, {}
    first, *answers = text.splitlines()
    return json.loads(first)["config"], {a["id"]: a for a in map(json.loads, answers)}


# What a method is given of a question: the question, and each document's contents (its
# text; and its title, source and date where a benchmark has them). Gold and wrong answers,
# document types and answers, conflict types and every other label stay out of its reach.
CONTENTS = ("text", "title", "source", "date")


def shown(row):
    """The part of a benchmark row that a method may see."""
    return {"question": row["question"],
            "documents": [{k: d[k] for k in CONTENTS if k in d} for d in row["documents"]]}


def ask(llm, rows, i, answer):
    """Question `i`'s line for the run file, in the form `read_run` gives back."""
    return json.loads(json.dumps({"id": i, "question": rows[i]["question"], **answer(llm, shown(rows[i]))}))


def check_reproducible(llm, rows, answers, answer, path, strict):
    """Re-ask a few answered questions, spread over the run. With one question at a time
    (`strict`), resuming is only valid if they come back identical. With batching, a few
    greedy outputs can differ, so a difference is reported and the run goes on. These
    calls are neither saved nor counted."""
    ids = list(answers)[:: max(1, len(answers) // CHECKS)][:CHECKS]
    same = 0
    for i in ids:
        if ask(llm, rows, i, answer) == answers[i]:
            same += 1
        elif strict:
            sys.exit(f"Question {i} came back different after the restart, so resuming would "
                     f"mix two runs. Move {path} aside and start fresh.")
    print(f"Reproducibility check: {same} of {len(ids)} answered questions came back identical"
          + ("." if same == len(ids) else " (batched decoding can change a few outputs; continuing)."),
          file=sys.stderr)


def ask_missing(llm, rows, answers, todo, path, answer, workers=1):
    """Finish a run: after a restart, first check that answers come back the same."""
    if answers:
        check_reproducible(llm, rows, answers, answer, path, strict=workers == 1)
    run(llm, rows, todo, path, answer, workers)


def run(llm, rows, todo, path, answer, workers=1):
    """Ask the questions in `todo`, `workers` at a time, appending each answer to `path`
    as it arrives (in the order they finish; each line has its question's id)."""
    start, failed, finished = time.time(), 0, 0

    def attempt(i):
        try:
            return ask(llm, rows, i, answer)
        except Exception as e:  # left out of the file, so the next run asks it again
            return e

    with open(path, "a", encoding="utf-8") as f:
        def save(i, result):
            nonlocal failed, finished
            finished += 1
            if isinstance(result, Exception):
                print(f"\nQuestion {i} failed: {result!r}", file=sys.stderr)
                failed += 1
            else:
                f.write(json.dumps(result) + "\n")
                f.flush()
                failed = 0
            minutes = (time.time() - start) / 60
            left = minutes / finished * (len(todo) - finished)
            print(f"\r{finished}/{len(todo)} answered, {minutes:.1f} min, ~{left:.0f} min left ",
                  end="", file=sys.stderr, flush=True)
            if failed == FAILURES:
                raise RuntimeError(f"{FAILURES} questions in a row failed; is the model server still up?")

        # The first question alone: whatever a method sets up on first use is set up once.
        for i in todo[:1]:
            save(i, attempt(i))
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = {pool.submit(attempt, i): i for i in todo[1:]}
            for future in as_completed(futures):
                save(futures[future], future.result())
        finally:  # on an error or Ctrl-C, questions not yet started are dropped, not waited for
            pool.shutdown(wait=False, cancel_futures=True)
        print(file=sys.stderr)


def report(rows, answers, title, path, data="ramdocs"):
    n = len(rows)
    k = sum(score(a["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"])
            for i, a in answers.items())
    p = k / n
    ci = 1.96 * (p * (1 - p) / n) ** 0.5
    calls = sum(a["calls"] for a in answers.values())
    tokens_in = sum(a["prompt_tokens"] for a in answers.values()) / n
    tokens_out = sum(a["completion_tokens"] for a in answers.values()) / n
    capped = sum(a["capped"] for a in answers.values())
    print(f"{DATASETS[data]}, {title}: {k}/{n} correct = {100 * p:.1f} ± {100 * ci:.1f} (95% CI)")
    print(f"LLM calls: {calls} ({calls / n:.1f} per question); per question {tokens_in:.0f} "
          f"input and {tokens_out:.0f} output tokens; {capped}/{calls} calls hit their token cap")
    print(f"Outputs: {path}")


def parser(title):
    """The arguments every RAMDocs benchmark takes. A method may add its own."""
    p = argparse.ArgumentParser(description=f"RAMDocs, {title}.")
    p.add_argument("--backend", choices=list(MODELS), default="vllm",
                   help="vllm: AWQ weights, fast (default). hf: NF4 with transformers, "
                        "as in the MADAM-RAG paper, much slower.")
    p.add_argument("--shuffle", action="store_true",
                   help="put each question's documents in a fixed random order (RAMDocs' own "
                        "order is not random); writes its own run file")
    p.add_argument("--data", choices=list(DATASETS), default="ramdocs",
                   help="the questions: RAMDocs, the test set (default); dev or val, the RAMDocs-style "
                        "tuning and held-out validation sets built from AmbigDocs train/dev; "
                        "ambigdocs or conflicts, benchmarks with their own score")
    return p


def run_path(name, backend, shuffle=False, data="ramdocs"):
    """The run file of a method (by its `name`) on `data`."""
    return ROOT / "runs" / f"{data}-{name}{'-shuffled' * shuffle}-{backend}.jsonl"


def main(name, title, answer, fingerprint, backend=None, shuffle=False, data="ramdocs", llm=None):
    """Run the method `answer` over RAMDocs, or finish its interrupted run, and print the
    score. `name` goes in the run file's name, `title` in the report, and `fingerprint`
    (what fixes the method's prompts) in the run file's settings. `backend` and `shuffle`
    (and `data`) are read from the command line unless the caller has parsed them. `llm`:
    a model that is already up, to share one server between runs; without it, a server is
    started for this run and stopped after it. Returns the rows (in the order the method
    saw the documents) and the answers."""
    if backend is None:
        args = parser(title).parse_args()
        backend, shuffle, data = args.backend, args.shuffle, args.data
    path = run_path(name, backend, shuffle, data)
    if shuffle:
        name, title = f"{name}-shuffled", f"{title}, documents shuffled"
        fingerprint = {**fingerprint, "shuffle_seed": SHUFFLE_SEED}

    rows, data_sha256 = load(data)
    if shuffle:
        rows = shuffled(rows)
    config, answers = read_run(path, repair=True)
    todo = [i for i in range(len(rows)) if i not in answers]
    if todo:
        current = settings(data_sha256, backend, {"method": name, **fingerprint}, data)
        if config is None:
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"config": current}) + "\n", encoding="utf-8")
        elif config != current:
            sys.exit(f"{path} was made with different settings. Move it aside to start a new run.")
        print(f"{len(answers)} answers already in {path}; asking the other {len(todo)}.",
              file=sys.stderr)
        workers = WORKERS if backend == "vllm" else 1  # transformers answers one prompt at a time
        if llm is None:
            with LLM(backend, serve_args=SERVE_ARGS) as own:
                ask_missing(own, rows, answers, todo, path, answer, workers)
        else:
            ask_missing(llm, rows, answers, todo, path, answer, workers)
        _, answers = read_run(path)

    if len(answers) < len(rows):
        sys.exit(f"Only {len(answers)}/{len(rows)} answered; rerun to finish. "
                 "No score until every question is in.")
    if data in OWN_SCORE:
        importlib.import_module(OWN_SCORE[data]).report(rows, answers, title, path)
    else:
        report(rows, answers, title, path, data)
    return rows, answers
