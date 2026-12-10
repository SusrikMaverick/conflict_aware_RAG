"""Every table of the study, from the run files. No GPU.

    python -m src.results    # prints Markdown; also writes runs/results.md and runs/results.tex

A table cell is filled only from a finished run; a missing or unfinished run shows "-".
Differences between two methods on the same questions come with an exact McNemar test
(two-sided), the paired test for two classifiers scored right or wrong on the same items.
"""
import collections
import json
import math
import re
import sys

from src import ambigdocs, conflicts, pipeline, ramdocs

BACKEND = "vllm"
OUT = ramdocs.ROOT / "runs"
METHODS = [("baseline", "Plain RAG"), ("madam", "MADAM-RAG")]  # name in the run file, name in the tables
STEPS = ["map", "labels", "adjudicate", "explain", "verify"]
SETS = [("ramdocs", False, "RAMDocs"), ("ramdocs", True, "RAMDocs, shuffled"), ("val", False, "Validation"),
        ("dev", False, "Dev (tuning)")]


# ---- Reading runs ----

def rows_of(data, _cache={}):
    if data not in _cache:
        _cache[data] = ramdocs.load(data)[0]
    return _cache[data]


def run(data, name, shuffle=False):
    """The answers of a finished run, by question index, or None."""
    _, answers = ramdocs.read_run(ramdocs.run_path(name, BACKEND, shuffle, data))
    return answers if len(answers) == len(rows_of(data)) else None


def final_name():
    """The final pipeline configuration's run name, as selected on the dev set (src/experiments.py)."""
    path = OUT / "selection.json"
    verify = json.loads(path.read_text())["verify_entities"] if path.exists() else False
    return "pipeline-forced" + "-verify-entities" * verify


def pipelines():
    """The pipeline configurations to show: the first one, and the final one if it differs."""
    final = final_name()
    names = [("pipeline-forced", "Ours" if final == "pipeline-forced" else "Ours, first version")]
    if final != "pipeline-forced":
        names.append((final, "Ours, final (+ entity verification)"))
    return names


# ---- Scores ----

def correct(data, answers):
    """Right or wrong per question, by each benchmark's own measure (AmbigDocs: EAR = 1)."""
    rows = rows_of(data)
    if data == "conflicts":
        return {i: conflicts.predicted(a) == rows[i]["conflict_type"] for i, a in answers.items()}
    if data == "ambigdocs":
        return {i: ambigdocs.score(a["output"], rows[i])["ear"] == 1 for i, a in answers.items()}
    return {i: ramdocs.score(a["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"]) for i, a in answers.items()}


def sign_test(a, b):
    """For a score per question: questions where `a` scores higher, where `b` does, and the
    exact two-sided sign-test p-value (ties left out)."""
    return mcnemar({i: a[i] > b[i] for i in a}, {i: b[i] > a[i] for i in a})


def without_rejected(record):
    """A pipeline output without the answers it rejected ("Outweighed: ..."), rebuilt from
    its entries by the code that wrote it (`pipeline.respond`, as in the pipeline benchmark)."""
    entries = [{k: v for k, v in e.items() if k != "outweighed"} for e in record["entries"]]
    answers = [a for e in entries for a in e["answers"]]
    return f"All Correct Answers: {json.dumps(answers, ensure_ascii=False)}. Explanation: {pipeline.respond(entries)}"


def mcnemar(a, b):
    """Questions only `a` got right, only `b` got right, and the exact two-sided p-value."""
    only_a = sum(a[i] and not b[i] for i in a)
    only_b = sum(b[i] and not a[i] for i in a)
    n = only_a + only_b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


def pct(k, n):
    p = k / n
    return f"{100 * p:.1f} ± {196 * (p * (1 - p) / n) ** 0.5:.1f}"


def listed(output):
    """The answers a RAMDocs-style output lists: its JSON list; failing that, the quoted
    items of the list; failing that, the list split at commas, semicolons and line breaks
    (so an answer the model quoted is never split at its own comma)."""
    m = re.search(r"All Correct Answers:\s*(\[.*?\])", output, re.S | re.I)
    if m:
        try:
            items = json.loads(m.group(1))
            if isinstance(items, list):
                return [str(x) for x in items if str(x).strip()]
        except ValueError:
            pass
    m = re.search(r"All Correct Answers:(.*?)(?:Explanation:|$)", output, re.S | re.I)
    text = (m.group(1) if m else output).strip()
    quoted = [q.strip() for q in re.findall(r'["\u201c]([^"\u201c\u201d]+)["\u201d]', text) if q.strip()]
    if quoted:
        return quoted
    text = text.strip("[]. ")
    return [x.strip(" '\"") for x in re.split(r",|;|\n", text) if x.strip(" '\"")]


def strictness(data, answers):
    """Exact answer set (every gold answer and nothing else), a wrong answer listed, and the
    number of answers listed, averaged over the questions."""
    rows, exact, wrong, items = rows_of(data), 0, 0, 0
    for i, a in answers.items():
        got = [ramdocs.normalize(x) for x in listed(a["output"])]
        got = [x for x in got if x]
        gold = [ramdocs.normalize(g) for g in rows[i]["gold_answers"]]
        bad = {ramdocs.normalize(w) for w in rows[i]["wrong_answers"]} - set(gold) - {""}
        has = lambda x, g: bool(ramdocs.words(g).search(x))  # the item states the gold answer in full
        part = lambda x, g: has(x, g) or bool(ramdocs.words(x).search(g))  # or is part of it
        exact += (bool(got) and all(any(has(x, g) for x in got) for g in gold)
                  and all(any(part(x, g) for g in gold) for x in got))
        rest = " | ".join(got)
        for g in sorted(gold, key=len, reverse=True):
            rest = ramdocs.words(g).sub("|", rest)
        wrong += any(ramdocs.words(w).search(rest) for w in bad)
        items += len(got)
    n = len(answers)
    return exact, wrong, items / n


def cost(answers):
    n = len(answers)
    return (sum(a["calls"] for a in answers.values()) / n,
            sum(a["prompt_tokens"] + a["completion_tokens"] for a in answers.values()) / n)


# ---- Tables ----

class Tables:
    def __init__(self):
        self.md, self.tex = [], []

    def add(self, title, header, body, note=""):
        self.md += [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.md += ["| " + " | ".join(map(str, r)) + " |" for r in body]
        self.md += ([f"", note] if note else []) + [""]
        esc = lambda s: str(s).replace("%", r"\%").replace("&", r"\&").replace("±", r"$\pm$").replace("_", r"\_")
        self.tex += [f"% {title}", r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule",
                     " & ".join(map(esc, header)) + r" \\", r"\midrule"]
        self.tex += [" & ".join(map(esc, r)) + r" \\" for r in body]
        self.tex += [r"\bottomrule", r"\end{tabular}", ""]


def main_table(t):
    methods = METHODS + pipelines()
    header, body = ["Method"] + [label for *_, label in SETS], []
    for name, label in methods:
        cells = []
        for data, shuffle, _ in SETS:
            answers = run(data, name, shuffle)
            cells.append(pct(sum(correct(data, answers).values()), len(answers)) if answers else "-")
        body.append([label] + cells)
    t.add("RAMDocs-style sets: exact match (%, 95% CI)", header, body,
          "Exact match: every correct answer listed and no answer that only misinformation supports. "
          "The dev set was used for tuning; the validation set and RAMDocs were not.")

    header = ["Set", "Method", "Exact match %", "Exact answer set %", "Lists a wrong answer %", "Answers listed",
              "Calls / question", "Tokens / question"]
    body = []
    for data, shuffle, set_label in SETS[1:3]:
        for name, label in methods:
            answers = run(data, name, shuffle)
            if not answers:
                continue
            n = len(answers)
            exact, wrong, items = strictness(data, answers)
            calls, tokens = cost(answers)
            body.append([set_label, label, f"{100 * sum(correct(data, answers).values()) / n:.1f}",
                         f"{100 * exact / n:.1f}", f"{100 * wrong / n:.1f}", f"{items:.2f}", f"{calls:.1f}", f"{tokens:.0f}"])
    t.add("Stricter measures and cost", header, body,
          "Exact answer set: the listed answers are the correct ones and nothing else. Gold answers per question: "
          + ", ".join(f"{label} {sum(len(r['gold_answers']) for r in rows_of(d)) / len(rows_of(d)):.2f}"
                      for d, s, label in SETS[1:3]) + ".")

    body = []
    final, final_label = pipelines()[-1]
    for data, shuffle, set_label in SETS:
        ref = run(data, final, shuffle)
        if not ref:
            continue
        mine = correct(data, ref)
        for name, label in METHODS + pipelines()[:-1]:
            other = run(data, name, shuffle)
            if other:
                a, b, p = mcnemar(mine, correct(data, other))
                body.append([set_label, f"{final_label} vs {label}", a, b, f"{p:.2g}"])
    t.add("Paired comparison (exact McNemar test)", ["Set", "Comparison", "Only ours right", "Only theirs right", "p"], body)


def misinformation_table(t):
    body = []
    for data, shuffle, set_label in SETS[1:]:
        rows = rows_of(data)
        count = [min(2, sum(d["type"] == "misinfo" for d in r["documents"])) for r in rows]
        for name, label in METHODS + pipelines():
            answers = run(data, name, shuffle)
            if not answers:
                continue
            right = correct(data, answers)
            cells = []
            for k in range(3):
                ids = [i for i in right if count[i] == k]
                cells.append(f"{100 * sum(right[i] for i in ids) / len(ids):.1f} ({len(ids)})" if ids else "-")
            body.append([set_label, label] + cells)
    t.add("Exact match by misinformation documents per question (%, questions)",
          ["Set", "Method", "None", "One", "Two or more"], body)


def order_table(t):
    rows = rows_of("ramdocs")
    body = []
    for shuffle in (False, True):
        use = ramdocs.shuffled(rows) if shuffle else rows
        first = collections.Counter(r["documents"][0]["type"] for r in use)
        last = collections.Counter(r["documents"][-1]["type"] for r in use)
        body.append(["shuffled" if shuffle else "original"]
                    + [f"{first[k]} / {last[k]}" for k in ("correct", "misinfo", "noise")])
    t.add("RAMDocs document order: type of the first / last document", ["Order", "Correct", "Misinformation", "Noise"],
          body, "In the original order no question starts with a misinformation document.")
    body = []
    for name, label in METHODS + pipelines():
        a, b = run("ramdocs", name), run("ramdocs", name, True)
        cells = [pct(sum(correct("ramdocs", x).values()), len(x)) if x else "-" for x in (a, b)]
        body.append([label] + cells)
    t.add("RAMDocs: original order vs shuffled (exact match %)", ["Method", "Original", "Shuffled"], body)


def ambigdocs_table(t):
    rows, body = rows_of("ambigdocs"), []
    prompt = run("ambigdocs", "baseline")
    prompt_ear = {i: ambigdocs.score(a["output"], rows[i])["ear"] for i, a in prompt.items()} if prompt else None
    methods = [("baseline", "The paper's prompt", None)]
    for name, label in pipelines():
        methods += [(name, label, None), (name, f"{label}, rejected answers removed", without_rejected)]
    for name, label, rewrite in methods:
        answers = run("ambigdocs", name)
        if not answers:
            body.append([label] + ["-"] * 10)
            continue
        outputs = {i: rewrite(a) if rewrite else a["output"] for i, a in answers.items()}
        scores = {i: ambigdocs.score(outputs[i], rows[i]) for i in range(len(rows))}
        n, mean = len(scores), lambda k: sum(s[k] for s in scores.values()) / len(scores)
        sd = (sum((s["ear"] - mean("ear")) ** 2 for s in scores.values()) / (n - 1)) ** 0.5
        kinds = collections.Counter(s["category"] for s in scores.values())
        words = sum(len(o.split()) for o in outputs.values()) / n
        paired = ""
        if prompt_ear and name != "baseline":
            higher, lower, p = sign_test({i: s["ear"] for i, s in scores.items()}, prompt_ear)
            paired = f"{higher} / {lower}, p = {p:.2g}"
        body.append([label, f"{mean('ear'):.3f} ± {1.96 * sd / n ** 0.5:.3f}", f"{mean('answer_recall'):.3f}",
                     f"{mean('entity_recall'):.3f}"] + [f"{100 * kinds[c] / n:.1f}" for c in ambigdocs.CATEGORIES]
                    + [f"{words:.0f}", paired])
    t.add("AmbigDocs (first 500 test questions)", ["Method", "EAR", "Answer recall", "Entity recall", "Complete %",
                                                    "Partial %", "Ambiguous %", "Merged %", "No answer %", "Words",
                                                    "EAR higher / lower than the prompt"],
          body, "Paper (gold-document setting): GPT-4 EAR 0.473. The measures count words anywhere in the output, "
                "so longer outputs can only gain; output length is given. The pipeline's explanation also names "
                "answers it rejected (\"Outweighed: ...\"); the rows marked \"rejected answers removed\" score its "
                "output without them. Last column: questions where the method's EAR is higher or lower than the "
                "paper's prompt's, with an exact two-sided sign test (ties left out).")


def conflicts_table(t):
    rows, body = rows_of("conflicts"), []
    most = collections.Counter(r["conflict_type"] for r in rows).most_common(1)[0][0]
    reference = {i: r["conflict_type"] == most for i, r in enumerate(rows)}
    prompt = run("conflicts", "typing-prompt")
    prompt_right = correct("conflicts", prompt) if prompt else None
    for name, label in [(None, f"Reference: always \"{conflicts.SHORT[most]}\""),
                        ("typing-prompt", "The paper's typing prompt")] + pipelines():
        answers = run("conflicts", name) if name else None
        if name and not answers:
            body.append([label] + ["-"] * 7)
            continue
        right = correct("conflicts", answers) if name else reference
        cells = []
        for kind in conflicts.TYPES:
            ids = [i for i in right if rows[i]["conflict_type"] == kind]
            cells.append(f"{100 * sum(right[i] for i in ids) / len(ids):.0f}" if ids else "-")
        paired = ""
        if prompt_right and name not in (None, "typing-prompt"):
            only_ours, only_prompt, p = mcnemar(right, prompt_right)
            paired = f"{only_ours} / {only_prompt}, p = {p:.2g}"
        body.append([label, pct(sum(right.values()), len(right))] + cells + [paired])
    t.add("CONFLICTS: conflict-type accuracy (%)", ["Method", "Overall"] + [conflicts.SHORT[k] for k in conflicts.TYPES]
          + ["Only this / only the prompt right"],
          body, "Paper, Table 4 (prompted): Qwen2.5-72B 53.1, GPT-4o 59.2, Gemini 2.5 Flash 65.3. Questions per kind: "
                + ", ".join(f"{conflicts.SHORT[k]} {sum(r['conflict_type'] == k for r in rows)}" for k in conflicts.TYPES)
                + ". The reference row always answers the most frequent kind. Last column: questions only this "
                  "method or only the paper's prompt gets right, with an exact McNemar test.")


def ablation_table(t):
    final, _ = pipelines()[-1]
    full = run("val", final)
    body = []
    if full:
        mine = correct("val", full)
        body.append(["Full pipeline", pct(sum(mine.values()), len(mine)), "", "", f"{cost(full)[0]:.1f}"])
        variants = [(f"{final}-no-{step}", f"without {step}") for step in STEPS]
        other = "pipeline-forced" if final != "pipeline-forced" else "pipeline-forced-verify-entities"
        variants.append((other, "entity verification " + ("off" if final != "pipeline-forced" else "on")))
        for name, label in variants:
            answers = run("val", name)
            if not answers:
                body.append([label, "-", "", "", ""])
                continue
            theirs = correct("val", answers)
            a, b, p = mcnemar(mine, theirs)
            delta = 100 * (sum(theirs.values()) - sum(mine.values())) / len(mine)
            body.append([label, pct(sum(theirs.values()), len(theirs)), f"{delta:+.1f}", f"{p:.2g}",
                         f"{cost(answers)[0]:.1f}"])
    t.add("Ablations on the validation set (exact match %)", ["Configuration", "Exact match", "Change", "p", "Calls"],
          body, "Each row switches one step off (see pipeline.ABLATIONS); p: exact McNemar test against the full pipeline.")


def verification_table(t):
    body = []
    for data, shuffle, label in SETS + [("ambigdocs", False, "AmbigDocs"), ("conflicts", False, "CONFLICTS")]:
        answers = run(data, "pipeline-forced-verify-entities", shuffle)
        if not answers:
            continue
        checks = [r for a in answers.values() for r in a["trace"].get("entity_verification", [])]
        joined = sum("joined_as" in r for r in checks)
        unread = sum(r["decision"].startswith("reply could not") for r in checks)
        questions = sum(any("joined_as" in r for r in a["trace"].get("entity_verification", [])) for a in answers.values())
        body.append([label, len(checks), joined, questions, unread])
    t.add("Entity verification", ["Set", "Entity pairs checked", "Joined", "Questions with a join", "Unreadable replies"],
          body)


def main(argv=None):
    t = Tables()
    selection = OUT / "selection.json"
    if selection.exists():
        t.md += ["Model selection (dev set): " + selection.read_text().strip().replace("\n", " "), ""]
    for table in (main_table, misinformation_table, order_table, ambigdocs_table, conflicts_table,
                  ablation_table, verification_table):
        try:
            table(t)
        except Exception as error:  # one table's problem should not hide the others
            t.md += [f"({table.__name__} failed: {error!r})", ""]
    text = "\n".join(t.md)
    print(text)
    (OUT / "results.md").write_text(text + "\n")
    (OUT / "results.tex").write_text("\n".join(t.tex) + "\n")
    print(f"Written: {OUT / 'results.md'}, {OUT / 'results.tex'}", file=sys.stderr)


if __name__ == "__main__":
    main()
