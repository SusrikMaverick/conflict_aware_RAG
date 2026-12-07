"""RAMDocs-style development and validation sets, built from AmbigDocs train and dev.

RAMDocs, a test set, was built from AmbigDocs' test split. AmbigDocs' train and dev splits
share no question, name or passage with it, so all tuning is done on sets built from them
and RAMDocs is used for evaluation only. Two sets:
- dev (from AmbigDocs train): the set on which prompts and thresholds are tuned.
- val (from AmbigDocs dev): held out; used once a change is fixed, to confirm that it
  carries over to unseen questions.

The recipe follows RAMDocs (arXiv:2504.13079, section 3) and what its file shows:
- Questions: AmbigDocs questions with 2 or 3 entities whose answers are all at most 3
  words, as in every RAMDocs question.
- Correct answers: with 2 entities, 1 or both; with 3, all three. In RAMDocs'
  proportions: 1 answer in 20% of questions, 2 in 40%, 3 in 40%.
- One supporting document per answer: the entity's AmbigDocs passage, which must contain
  the answer. (RAMDocs retrieved 1 to 3 web chunks per answer, about half of them these
  passages; AmbigDocs has one passage per entity, so majority voting gets less help here.)
- Misinformation: 0, 1 or 2 documents per question, in RAMDocs' proportions (257:180:63),
  each about a different correct answer. Each is a copy of a supporting document with
  its answer replaced by a wrong answer of the same kind: the answer of another question
  of the same form (another town's population for "What is the population of <E>?"),
  with as many words as the right one, and digits only if it has digits.
  RAMDocs replaced the answer in another retrieved document with an LLM-written entity
  swap; here it is always a near-copy (38% of RAMDocs' are).
- Noise: 0 to 4 documents per question, in RAMDocs' proportions (163:166:143:23:5),
  passages from other questions, half of them of the same form. None contains a correct
  or wrong answer.
- Documents in random order.

Built from the pinned AmbigDocs files with a fixed seed, so the same every time. Rows
have RAMDocs' fields, plus "qid" and "source".

    python -m src.devsets   # build (or rebuild) both sets and print their statistics
"""
import collections
import json
import random
import re
import urllib.request
from pathlib import Path

from src.ramdocs import normalize, words  # the scorer's own matching, so every answer here can be scored

ROOT = Path(__file__).resolve().parents[1]
AMBIGDOCS = ROOT / "benchmarks" / "AmbigDocs"
AMBIGDOCS_URL = ("https://huggingface.co/datasets/yoonsanglee/AmbigDocs/resolve/"
                 "19d318a5e6717f63b9b864aa804bc57f69e824df/{}.json")
OUT = ROOT / "benchmarks" / "devsets"
SETS = {"dev": ("train", 200), "val": ("dev", 200)}  # set: (AmbigDocs split, questions)
SEED = 576

ANSWERS = {1: 100, 2: 200, 3: 200}  # correct answers per question, in RAMDocs (of 500)
MISINFO = {0: 257, 1: 180, 2: 63}   # misinformation documents per question (RAMDocs' one 3 counted as 2)
NOISE = {0: 163, 1: 166, 2: 143, 3: 23, 4: 5}
MAX_WORDS = 3                       # RAMDocs' longest answer


def mentions(text, answer):
    """Whether `answer` appears in `text` as whole words, after normalizing both, as the
    scorer checks it."""
    a = normalize(answer)
    return bool(a) and words(a).search(normalize(text)) is not None


def shape(answer):
    """What a wrong answer must share with the right one so that it doesn't stand out:
    its number of words, and whether it has digits."""
    return len(answer.split()), any(ch.isdigit() for ch in answer)


def ambigdocs(split):
    path = AMBIGDOCS / f"{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(AMBIGDOCS_URL.format(split), path)
    return json.loads(path.read_text(encoding="utf-8"))


def form(q):
    """The question with its ambiguous name taken out: questions of one form ask for one
    kind of answer."""
    return q["question"].replace(q["ambiguous_entity"], "<E>")


def usable(q):
    docs = q["documents"]
    answers = [normalize(d["answer"]) for d in docs]
    return (q["ambiguous_entity"] in q["question"] and 2 <= len(docs) <= 3
            and all(0 < len(d["answer"].split()) <= MAX_WORDS and normalize(d["answer"])
                    and re.search(re.escape(d["answer"]), d["text"], re.I) and mentions(d["text"], d["answer"])
                    for d in docs)
            and len(set(answers)) == len(answers)
            and not any(a != b and mentions(a, b) for a in answers for b in answers))


def targets(n, rng):
    """`n` (answers, misinformation, noise) triples in RAMDocs' proportions, shuffled."""
    def spread(counts):
        total = sum(counts.values())
        out = [k for k, v in counts.items() for _ in range(round(v * n / total))]
        out = (out + [max(counts, key=counts.get)] * n)[:n]
        rng.shuffle(out)
        return out
    return list(zip(spread(ANSWERS), spread(MISINFO), spread(NOISE)))


def swap(text, answer, wrong):
    """`text` with every `answer` replaced by `wrong`, keeping the case of its first letter."""
    def replace(match):
        if match.group(0)[:1].islower():
            return wrong[:1].lower() + wrong[1:]
        return wrong
    return re.sub(re.escape(answer), replace, text, flags=re.I)


def build_part(split, n, rng):
    questions = [q for q in ambigdocs(split) if usable(q)]
    rng.shuffle(questions)
    by_form = collections.defaultdict(list)
    for q in questions:
        by_form[form(q)].append(q)
    rows, used = [], set()
    for answers, misinfo, noise in targets(n, rng):
        for q in questions:
            if q["qid"] in used:
                continue
            row = make_row(q, answers, min(misinfo, answers), noise, by_form, questions, rng)
            if row:
                used.add(q["qid"])
                rows.append({**row, "source": f"AmbigDocs {split}"})
                break
    return rows


def make_row(q, answers, misinfo, noise, by_form, questions, rng):
    """One question built from AmbigDocs question `q`, or None if it cannot take this many
    answers and misinformation documents."""
    docs = q["documents"]
    if answers > len(docs) or (len(docs) == 3 and answers != 3) or (len(docs) == 2 and answers == 3):
        return None  # RAMDocs: all three answers of a 3-entity question, 1 or 2 of a 2-entity one
    chosen = rng.sample(docs, answers)
    gold = [d["answer"] for d in chosen]
    texts = [d["text"] for d in chosen]

    def fine(wrong, right):
        return (normalize(wrong) and shape(wrong) == shape(right)
                and not any(mentions(wrong, g) or mentions(g, wrong) for g in gold)
                and not any(mentions(t, wrong) for t in texts))

    pool = sorted({d["answer"] for other in by_form[form(q)] if other["qid"] != q["qid"]
                   for d in other["documents"]})
    rng.shuffle(pool)
    misinfo_docs, wrong_answers = [], []
    for d in rng.sample(chosen, misinfo):
        wrong = next((w for w in pool if fine(w, d["answer"])
                      and not any(mentions(w, x) or mentions(x, w) for x in wrong_answers)), None)
        if wrong is None:
            return None
        text = swap(d["text"], d["answer"], wrong)
        if not mentions(text, wrong) or mentions(text, d["answer"]):
            return None  # the swap must leave the wrong answer readable and no trace of the right one
        wrong_answers.append(wrong)
        misinfo_docs.append({"text": text, "type": "misinfo", "answer": wrong})

    same_form = [o for o in by_form[form(q)] if o["qid"] != q["qid"]]
    noise_docs, tries = [], 0
    while len(noise_docs) < noise and tries < 200:
        tries += 1
        source = same_form if same_form and len(noise_docs) % 2 == 0 else questions
        other = rng.choice(source)
        d = rng.choice(other["documents"])
        if other["qid"] == q["qid"] or any(mentions(d["text"], a) for a in [*gold, *wrong_answers]) \
                or any(d["text"] == x["text"] for x in noise_docs):
            continue
        noise_docs.append({"text": d["text"], "type": "noise", "answer": "unknown"})
    if len(noise_docs) < noise:
        return None

    documents = [{"text": d["text"], "type": "correct", "answer": d["answer"]} for d in chosen]
    documents += misinfo_docs + noise_docs
    rng.shuffle(documents)
    return {"question": q["question"], "documents": documents,
            "disambig_entity": [d["title"] for d in chosen], "gold_answers": gold,
            "wrong_answers": wrong_answers, "qid": q["qid"]}


def path(name):
    return OUT / f"{name}.jsonl"


def build():
    """Write both sets. The same files every time."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (split, n) in SETS.items():
        rows = build_part(split, n, random.Random(f"devsets-{SEED}-{name}"))
        if len(rows) < n:
            raise SystemExit(f"Only {len(rows)} of {n} {name} questions could be built.")
        path(name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def describe(name):
    rows = [json.loads(line) for line in path(name).read_text(encoding="utf-8").splitlines()]
    count = lambda kind: sorted(collections.Counter(sum(d["type"] == kind for d in r["documents"]) for r in rows).items())
    print(f"{name}: {len(rows)} questions from {rows[0]['source']}, {sum(len(r['documents']) for r in rows) / len(rows):.2f} "
          f"documents each; answers {sorted(collections.Counter(len(r['gold_answers']) for r in rows).items())}, "
          f"misinformation {count('misinfo')}, noise {count('noise')}")


if __name__ == "__main__":
    build()
    for name in SETS:
        describe(name)
