"""CONFLICTS (Cattan et al. 2025, "DRAGged into Conflicts", arXiv:2506.08500) as a
benchmark: naming the kind of conflict in a question's search results.

458 questions, each with up to 10 Google results, labelled by experts with one of five
kinds of conflict: no conflict, complementary information, conflicting opinions or
research outcomes, outdated information, misinformation. Data: github.com/google-research-
datasets/rag_conflicts, commit 81ba921 (Apache-2.0).

What is scored here: the accuracy of the predicted kind, the paper's measure for this task
(its Table 4; Qwen2.5-72B, prompted, 53.1). This is our relation labelling (step 7) put to
an outside test. The paper also judges the answers themselves (expected behaviour, answer
recall, factual grounding) with Gemini 2.5 Flash and prompts it does not publish; that part
is not reproduced, since judging with the model that wrote the answers would be biased.

Each search result is shown, as in the paper (section 5), as its URL, title, Google
snippet, publication date (if any) and the 512-token text window, one after another. Our
pipeline reads the same text, and also gets the URL and date as the document's source
information.

The pipeline names one kind per question from the relations it found between answers
(relation labelling, step 7): each relation is mapped to a kind as in TYPE_OF, and the
question takes the highest of these kinds in the paper's own order (1 to 5, from no
conflict to misinformation), which ranks the kinds by how much the answer has to change.
With no two answers to relate, "no conflict". Fixed before any result was seen.
"""
import collections
import hashlib
import json
import urllib.request
from pathlib import Path

from src.pipeline import when


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "81ba921dd684a93db41a7e9dda6b6a7c67348a88"
DATA = ROOT / "benchmarks" / "CONFLICTS" / "conflicts.jsonl"
DATA_URL = f"https://raw.githubusercontent.com/google-research-datasets/rag_conflicts/{COMMIT}/conflicts.jsonl"

TYPES = ["No conflict", "Complementary information", "Conflicting opinions and research outcomes",
         "Conflict due to outdated information", "Conflict due to misinformation"]  # the paper's 1 to 5
SHORT = {TYPES[0]: "no conflict", TYPES[1]: "complementary", TYPES[2]: "opinions", TYPES[3]: "outdated",
         TYPES[4]: "misinformation"}

TYPE_OF = {  # our relation -> the CONFLICTS kind it is
    "agree": TYPES[0],
    "different entity": TYPES[1], "different sense": TYPES[1], "complementary": TYPES[1],
    "different time": TYPES[3],
    "opinion": TYPES[2],
    "contradiction": TYPES[4],
}


def dated(result):
    """The result's publication date, or None. About half the results have none: their date
    is "NA", empty, or relative ("4 days ago") with no date to count from."""
    date = str(result.get("date") or "")
    return date if when(date) else None


def show(result):
    """A search result as the paper gives it to a model: URL, title, snippet, publication
    date (if available) and text."""
    parts = [f"URL: {result['url']}", f"Title: {result['title']}", f"Snippet: {result['snippet']}"]
    if dated(result):
        parts.append(f"Date: {dated(result)}")
    parts.append(f"Text: {result.get('short_text') or ''}")
    return "\n".join(parts)


def load():
    """The 458 questions and the file's SHA-256. A row's documents have "text" (what every
    method reads), "source" and "date"; "conflict_type" is the gold label."""
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA)
    raw = DATA.read_bytes()
    rows = []
    for line in raw.decode().splitlines():
        q = json.loads(line)
        rows.append({"question": q["question"], "conflict_type": q["conflict_type"], "origin": q["source"],
                     "correct_answer": q["correct_answer"],
                     "documents": [{"text": show(r), "source": r["url"], **({"date": dated(r)} if dated(r) else {})}
                                   for r in q["search_results"]]})
    return rows, hashlib.sha256(raw).hexdigest()


def predicted(answer):
    """The kind of conflict a run's record names: the "predicted" field a typing baseline
    writes, or, for our pipeline, the highest kind among the relations in its trace."""
    if "predicted" in answer:
        return answer["predicted"]
    kinds = [TYPE_OF[x["relation"]] for x in answer["trace"]["label"]]
    return max(kinds, key=TYPES.index) if kinds else TYPES[0]


def report(rows, answers, title, path):
    n = len(rows)
    pairs = [(rows[i]["conflict_type"], predicted(answers[i])) for i in range(n)]
    right = sum(g == p for g, p in pairs)
    acc = right / n
    ci = 1.96 * (acc * (1 - acc) / n) ** 0.5
    print(f"CONFLICTS, {title}: conflict type right in {right}/{n} = {100 * acc:.1f} ± {100 * ci:.1f} (95% CI) "
          f"(paper, Qwen2.5-72B prompted: 53.1)")
    confusion = collections.Counter(pairs)
    print("Gold kind (count): right per kind; what it was taken for")
    for g in TYPES:
        total = sum(v for (a, _), v in confusion.items() if a == g)
        if total:
            taken = ", ".join(f"{SHORT[p]} {confusion[g, p]}" for p in TYPES if confusion[g, p])
            print(f"  {SHORT[g]} ({total}): {confusion[g, g]} = {100 * confusion[g, g] / total:.0f}%; {taken}")
    unread = sum(a.get("readable") is False for a in answers.values())
    if unread:
        print(f"Replies naming no category (counted as no conflict): {unread}")
    calls = sum(a["calls"] for a in answers.values())
    print(f"LLM calls: {calls} ({calls / n:.1f} per question); per question "
          f"{sum(a['prompt_tokens'] for a in answers.values()) / n:.0f} input and "
          f"{sum(a['completion_tokens'] for a in answers.values()) / n:.0f} output tokens")
    print(f"Outputs: {path}")
