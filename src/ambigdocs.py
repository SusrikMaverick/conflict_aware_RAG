"""AmbigDocs (Lee, Ye and Choi, COLM 2024, arXiv:2404.12447) as a benchmark, with its own
score.

Each question names something that several entities share ("Where is Wallace High School
located?"), and each document is about one of them. A good answer gives each entity's
answer next to its name. There are no misinformation documents: this tests keeping things with the
same name apart, not spotting lies.

The setting is the paper's "gold only" one, as the authors' code (src/eval/qa.py) sets it up:
- Questions: the first 500 of the test split (the code's GPT-4 run takes test[:500]).
- Documents: the question's own, at most 5, in a random order (fixed seed here). Each is
  shown as "title | text"; the title is the entity's full name.

The score is the authors' (src/eval/eval.py, github.com/lilys012/AmbigDocs, commit
f5770c0), written again here because that repository has no license. Over each document's
entity, for the whole output:
- answer recall: the share of the document's answer words that the output contains;
- entity recall: the same for the entity's name, minus the words of the shared name
  (for "Wallace High School (Lisburn)" only "lisburn" counts); when nothing is left, whether
  the whole name appears;
- entity-answer recall (EAR): the two multiplied, the paper's main measure;
- a category per question: complete (every answer with its entity), partial (some, none
  without entity), ambiguous (exactly one answer, without entity), merged (answers without
  their entities) or no answer.
Words are lowercased, without punctuation, articles and English stopwords, as in the
authors' code. Left out: Disambig-F1, which needs a separate RoBERTa reader.

One deliberate difference: the authors' code shows a random sample of up to 5 documents
but scores the first 5 in the file, which differ when a question has more than 5 (15 of
the 500). Here the first 5 are both shown and scored.

The score counts words found anywhere in the output, so a longer output can only gain.
The report gives the average output length next to the scores for that reason.
"""
import collections
import json
import random
import re
import string

from src import devsets

N = 500        # questions: the first N of the test split
N_DOCS = 5     # documents per question, at most
SEED = 576

# NLTK's English stopwords (nltk_data corpora/stopwords/english), without the entries that
# contain an apostrophe: words are stripped of punctuation before the check, so those can
# never match. These 153 are the same in every NLTK version.
STOPWORDS = set("""
a about above after again against ain all am an and any are aren as at be because been before being below
between both but by can couldn d did didn do does doesn doing don down during each few for from further had
hadn has hasn have haven having he her here hers herself him himself his how i if in into is isn it its
itself just ll m ma me mightn more most mustn my myself needn no nor not now o of off on once only or other
our ours ourselves out over own re s same shan she should shouldn so some such t than that the their theirs
them themselves then there these they this those through to too under until up ve very was wasn we were
weren what when where which while who whom why will with won wouldn y you your yours yourself yourselves
""".split())
PUNCTUATION = set(string.punctuation)
CATEGORIES = ["complete", "partial", "ambiguous", "merged", "no answer"]


def load():
    """The benchmark's rows and the SHA-256 of the test file. A row's documents have "text"
    ("title | text", what every method reads), "title" and "answer" (the gold labels)."""
    import hashlib
    raw = (devsets.AMBIGDOCS / "test.json")
    devsets.ambigdocs("test")  # downloads the file on first use
    data = raw.read_bytes()
    rows = []
    for q in json.loads(data)[:N]:
        docs = q["documents"][:N_DOCS]
        docs = random.Random(f"ambigdocs-{SEED}-{q['qid']}").sample(docs, len(docs))
        rows.append({"question": q["question"], "ambiguous_entity": q["ambiguous_entity"], "qid": q["qid"],
                     "documents": [{"text": f"{d['title']} | {d['text']}", "title": d["title"], "answer": d["answer"]}
                                   for d in docs]})
    return rows, hashlib.sha256(data).hexdigest()


# ---- The authors' score ----

def words(s):
    """Lowercase, no punctuation, no articles, no stopwords: the words that count."""
    s = "".join(ch for ch in s.lower() if ch not in PUNCTUATION)
    return [w for w in re.sub(r"\b(a|an|the)\b", " ", s).split() if w not in STOPWORDS]


def recall(gold, output):
    """The share of the words `gold` (a list) found in the output's words, counting repeats."""
    if not gold or not output:
        return float(gold == output)
    common = sum((collections.Counter(gold) & collections.Counter(output)).values())
    return common / len(gold)


def shared_name(row):
    name = row["ambiguous_entity"].strip().lower()
    return name.removesuffix("(disambiguation)").strip()


def entity_words(title, shared):
    """The words of an entity's name that tell it apart: the title without the shared name's words."""
    drop = set(words(shared))
    return [w for w in words(title.replace("(", "").replace(")", "")) if w not in drop]


def score(output, row):
    """Answer recall, entity recall, entity-answer recall and the category of one output."""
    output = " ".join(output.replace("\n", " ").split())
    out, shared = words(output), shared_name(row)
    answer_r, entity_r, linked, unlinked = [], [], 0, 0
    for d in row["documents"]:
        title = d["title"].replace("(", "").replace(")", "")
        name = entity_words(d["title"], shared)
        e = recall(name, out) if name else float(title.lower() in output.lower())
        answer = words(d["answer"])
        a = recall(answer, out)
        answer_r.append(a)
        entity_r.append(e)
        enough_answer = 1 / len(answer) if answer else 1.0
        enough_entity = 1 / len(name) if name else 1.0
        if a >= enough_answer and e >= enough_entity:
            linked += 1
        elif e < enough_entity and ((len(answer) <= 2 and a >= 0.5) or a > enough_answer):
            unlinked += 1
    n = len(row["documents"])
    if linked == 0 and unlinked == 0:
        category = "no answer"
    elif linked >= min(N_DOCS, n):
        category = "complete"
    elif linked == 0 and unlinked == 1:
        category = "ambiguous"
    elif unlinked == 0:
        category = "partial"
    else:
        category = "merged"
    mean = lambda xs: sum(xs) / len(xs)
    return {"answer_recall": mean(answer_r), "entity_recall": mean(entity_r),
            "ear": mean([a * e for a, e in zip(answer_r, entity_r)]), "category": category}


def report(rows, answers, title, path):
    scores = [score(answers[i]["output"], rows[i]) for i in range(len(rows))]
    n = len(scores)
    mean = lambda key: sum(s[key] for s in scores) / n
    ear = [s["ear"] for s in scores]
    sd = (sum((x - mean("ear")) ** 2 for x in ear) / (n - 1)) ** 0.5
    categories = collections.Counter(s["category"] for s in scores)
    calls = sum(a["calls"] for a in answers.values())
    length = sum(len(a["output"].split()) for a in answers.values()) / n
    print(f"AmbigDocs, {title}: entity-answer recall {mean('ear'):.3f} ± {1.96 * sd / n ** 0.5:.3f} (95% CI); "
          f"answer recall {mean('answer_recall'):.3f}; entity recall {mean('entity_recall'):.3f}")
    print("Answers: " + ", ".join(f"{c} {100 * categories[c] / n:.1f}%" for c in CATEGORIES))
    print(f"Output: {length:.0f} words on average (the score counts words anywhere, so longer can only gain)")
    print(f"LLM calls: {calls} ({calls / n:.1f} per question); per question "
          f"{sum(a['prompt_tokens'] for a in answers.values()) / n:.0f} input and "
          f"{sum(a['completion_tokens'] for a in answers.values()) / n:.0f} output tokens")
    print(f"Outputs: {path}")
