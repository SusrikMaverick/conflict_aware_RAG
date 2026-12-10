"""Every experiment of the study, in order of priority, on one model server.

    python -m src.experiments          # run whatever is missing, in order, then print the results
    python -m src.experiments --list   # what is done and what is left, with estimated hours (no GPU)

The model server is started once and shared by all runs, which ask it 16 questions at
once (`ramdocs.WORKERS`). Each run is resumable as in `src/ramdocs.py`: rerunning the
command continues where it stopped, and finished runs are skipped. Runs come in order of
priority, so a session that ends early leaves the most important results. Only one runner
can work in the repository at a time (a lock on runs/.experiments.lock).

Model selection, on the dev set only. The pipeline is run once more on the dev set with
entity verification (`pipeline.verify_entity_splits`). If that scores at least as well as
the pipeline without it, which is already on the dev set, the final configuration has it;
otherwise not. The rule was fixed before the run, and the decision is written to
runs/selection.json the first time it is made and never changed afterwards, so every later
run uses the same final configuration.

Then, with the final configuration, every comparison with the published methods first:
  1. held-out validation set: plain RAG and the pipeline (a fair comparison: nothing was
     tuned on it, and its documents are in random order)
  2. RAMDocs in its original order, the paper's setting: the pipeline (if the final
     configuration is new; plain RAG and MADAM-RAG are already run)
  3. RAMDocs, documents shuffled: the pipeline (if new) and MADAM-RAG (plain RAG is run).
     In the original order the first document is never misinformation, so position
     carries information; shuffled, it carries none.
  4. AmbigDocs: the paper's prompt and the pipeline
  5. CONFLICTS: the paper's typing prompt and the pipeline
Then:
  6. ablations on the validation set: each step off in turn, and entity verification
     switched the other way
  7. MADAM-RAG on the validation set
  8. entity verification switched the other way on AmbigDocs and on CONFLICTS. The dev and
     validation sets favor it (all their misinformation is a copy with the answer swapped);
     on AmbigDocs every join of two entities is an error, and CONFLICTS has natural conflicts.
"""
import argparse
import fcntl
import json
import os
import socket
import sys
import time
import traceback
from datetime import datetime

from src import (ramdocs, benchmark_ramdocs_baseline as plain_rag, benchmark_ramdocs_madam as madam,
                 benchmark_ramdocs_pipeline as ours, benchmark_ambigdocs_baseline as ambigdocs_prompt,
                 benchmark_conflicts_typing as typing_prompt)

SELECTION = ramdocs.ROOT / "runs" / "selection.json"
LOCK = ramdocs.ROOT / "runs" / ".experiments.lock"
FINAL = {"mode": "forced"}  # the pipeline's fixed settings in every run here; verify_entities is selected
# Each experiment's hours are for one question at a time, measured on earlier runs or
# estimated from them. Asking 16 at once is expected to take a quarter to a third of that;
# each run's progress line shows the real pace.
BATCHED = (1 / 4, 1 / 3)


def expected(hours, backend):
    """The hours a run is expected to take on `backend`, as "low-high"."""
    low, high = (hours * f for f in BATCHED) if backend == "vllm" else (hours, hours)
    return f"{low:.1f}-{high:.1f}" if f"{low:.1f}" != f"{high:.1f}" else f"{low:.1f}"


class Experiment:
    def __init__(self, label, data, build, hours, shuffle=False, pipeline_run=False):
        self.label, self.data, self.build, self.hours = label, data, build, hours
        self.shuffle, self.pipeline_run = shuffle, pipeline_run

    def name(self):
        return self.build()[0]

    def path(self, backend):
        return ramdocs.run_path(self.name(), backend, self.shuffle, self.data)

    def done(self, backend):
        """How many questions the run file holds, and how many there are."""
        _, answers = ramdocs.read_run(self.path(backend))
        return len(answers), size(self.data)


def size(data, _sizes={}):
    if data not in _sizes:
        _sizes[data] = len(ramdocs.load(data)[0])
    return _sizes[data]


def configuration(verify_entities, ablate=()):
    return lambda: ours.method(FINAL["mode"], verify_entities=verify_entities, ablate=ablate)


def dev_score(name, backend):
    """Correct answers on the dev set, or None if the run is not complete."""
    rows, _ = ramdocs.load("dev")
    _, answers = ramdocs.read_run(ramdocs.run_path(name, backend, data="dev"))
    if len(answers) < len(rows):
        return None
    return sum(ramdocs.score(answers[i]["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"])
               for i in range(len(rows)))


def selection(backend, final_attempt=False, save=True):
    """The final configuration: {"verify_entities": bool, ...}, or None while undecided.
    `save=False` only looks: nothing is written (for --list, which may run while a
    session is under way)."""
    if SELECTION.exists():
        return json.loads(SELECTION.read_text())
    without = dev_score(configuration(False)()[0], backend)
    with_ = dev_score(configuration(True)()[0], backend)
    if without is None:
        sys.exit("The dev-set run without entity verification is missing; run "
                 "python -m src.benchmark_ramdocs_pipeline --data dev first.")
    if with_ is None and not final_attempt:
        return None
    decision = {"verify_entities": with_ is not None and with_ >= without,
                "dev_correct": {"without entity verification": without, "with entity verification": with_},
                "rule": "entity verification is kept if it scores at least as well on the dev set",
                "decided": datetime.now().isoformat(timespec="seconds")}
    if with_ is None:
        decision["note"] = "the run with entity verification did not finish"
    if save:
        SELECTION.parent.mkdir(exist_ok=True)
        SELECTION.write_text(json.dumps(decision, indent=1) + "\n")
    return decision


def experiments(backend, decided=None):
    """The experiments in order. The ones after the selection run depend on its outcome,
    which is read when they are reached."""
    yield Experiment("selection: dev set, pipeline with entity verification", "dev", configuration(True), 1.7,
                     pipeline_run=True)
    choice = decided or selection(backend, final_attempt=True)
    v = choice["verify_entities"]
    final = configuration(v)
    yield Experiment("validation set: plain RAG", "val", plain_rag.method, 0.3)
    yield Experiment("validation set: pipeline (final)", "val", final, 1.7, pipeline_run=True)
    yield Experiment("RAMDocs, original order: pipeline (final)", "ramdocs", final, 3.8, pipeline_run=True)
    yield Experiment("RAMDocs, shuffled: pipeline (final)", "ramdocs", final, 3.8, shuffle=True, pipeline_run=True)
    yield Experiment("RAMDocs, shuffled: MADAM-RAG", "ramdocs", madam.method, 8.0, shuffle=True)
    yield Experiment("AmbigDocs: the paper's prompt", "ambigdocs", ambigdocs_prompt.method, 0.7)
    yield Experiment("AmbigDocs: pipeline (final)", "ambigdocs", final, 3.0, pipeline_run=True)
    yield Experiment("CONFLICTS: the paper's typing prompt", "conflicts", typing_prompt.method, 1.0)
    yield Experiment("CONFLICTS: pipeline (final)", "conflicts", final, 9.0, pipeline_run=True)
    for step, hours in [("map", 2.5), ("labels", 1.2), ("adjudicate", 1.4), ("explain", 1.3), ("verify", 1.6)]:
        yield Experiment(f"ablation, validation set: without {step}", "val", configuration(v, (step,)), hours,
                         pipeline_run=True)
    yield Experiment(f"ablation, validation set: entity verification {'off' if v else 'on'}", "val",
                     configuration(not v), 1.6, pipeline_run=True)
    yield Experiment("validation set: MADAM-RAG", "val", madam.method, 3.5)
    toggled = f"entity verification {'off' if v else 'on'}"
    yield Experiment(f"AmbigDocs: pipeline, {toggled}", "ambigdocs", configuration(not v), 3.0, pipeline_run=True)
    yield Experiment(f"CONFLICTS: pipeline, {toggled}", "conflicts", configuration(not v), 9.0, pipeline_run=True)


def show(backend):
    """The plan and how far it has got. Needs no GPU."""
    decided = selection(backend, save=False)
    note = "" if decided else " (shown as if entity verification is kept; decided after the first run)"
    print(f"Final configuration: {json.dumps(decided) if decided else 'not decided yet'}{note}")
    left = 0.0
    for n, e in enumerate(experiments(backend, decided or {"verify_entities": True}), 1):
        have, total = e.done(backend)
        status = "done" if have == total else f"{have}/{total}"
        if have < total:
            left += e.hours * (1 - have / total)
        print(f"{n:2}. {e.label:62} {status:>9}   {e.path(backend).name}")
    print(f"Left: about {left:.0f} h of work one question at a time; asking {ramdocs.WORKERS} at once, roughly "
          f"{expected(left, backend)} h, plus about 15 min for the model server to start.")


def main():
    p = argparse.ArgumentParser(description="Run every experiment, in order of priority, on one model server.")
    p.add_argument("--backend", choices=list(ramdocs.MODELS), default="vllm")
    p.add_argument("--list", action="store_true", help="show what is done and what is left; no GPU needed")
    args = p.parse_args()
    if args.list:
        return show(args.backend)

    # Two runners would append to the same run files. The lock goes with the process, also
    # when it is killed, so a session that ends never blocks the next one.
    LOCK.parent.mkdir(exist_ok=True)
    lock = open(LOCK, "a+")
    try:
        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.seek(0)
        sys.exit(f"Another runner is already at work ({lock.read().strip() or 'unknown'}); "
                 "wait for it to end, or stop it, before starting this one.")
    except OSError as error:  # a file system without locks: go on unguarded
        print(f"Could not lock {LOCK} ({error}); make sure no other runner is at work.", flush=True)
    else:
        lock.truncate(0)
        lock.write(f"host {socket.gethostname()}, process {os.getpid()}, job {os.environ.get('SLURM_JOB_ID', 'none')}, "
                   f"since {datetime.now().isoformat(timespec='seconds')}\n")
        lock.flush()

    start, llm = time.time(), None
    try:
        for n, e in enumerate(experiments(args.backend), 1):
            have, total = e.done(args.backend)
            if have == total:
                continue
            if llm is None:
                llm = ramdocs.LLM(args.backend, serve_args=ramdocs.SERVE_ARGS)
            print(f"\n=== {n}. {e.label} ({have}/{total} done; expected {expected(e.hours * (1 - have / total), args.backend)} h; "
                  f"{(time.time() - start) / 3600:.1f} h into this session) ===", flush=True)
            try:
                rows, answers = ramdocs.main(*e.build(), args.backend, e.shuffle, e.data, llm=llm)
                if e.pipeline_run:
                    ours.report(rows, answers)
            except SystemExit as stop:  # an incomplete run or a settings mismatch: on to the next one
                print(f"Not finished: {stop}", flush=True)
            except RuntimeError as error:
                print(f"Stopped: {error}", flush=True)
                if getattr(llm, "_proc", None) is not None and llm._proc.poll() is not None:
                    sys.exit("The model server has stopped. Run the command again to continue.")
            except Exception:
                print(f"Failed:\n{traceback.format_exc()}", flush=True)
            sys.stdout.flush()
    finally:
        if llm is not None:
            llm.close()
    print(f"\nAll experiments attempted in {(time.time() - start) / 3600:.1f} h.\n", flush=True)
    from src import results
    results.main([])


if __name__ == "__main__":
    main()
