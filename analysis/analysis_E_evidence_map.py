#!/usr/bin/env python3
"""Offline re-derivation of the Evidence-Map Pipeline's RAMDocs numbers and a trace of
each listed wrong answer to its source document: the final report's wrong-answer table
(label tab:wrong-mechanism), with the RAMDocs results it rests on (tab:preliminary-results
and section sec:results).

No model calls, no `src` import. The scorer's logic is copied from src/ramdocs.py
(normalize, words, score), so the headline numbers are re-derived, not re-reported.
Near-duplicate detection mirrors src/pipeline.py `independent()` (plain() +
SequenceMatcher ratio >= COPY).

Inputs, read-only:
  runs/ramdocs-pipeline-forced-vllm.jsonl  the saved forced run, in this repository
  benchmarks/RAMDocs/RAMDocs_test.jsonl    RAMDocs at revision 9c041bfd, git-ignored:
                                           download it first (analysis/README.md)

    python3 analysis/analysis_E_evidence_map.py
"""

import collections
import json
import re
import string
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "ramdocs-pipeline-forced-vllm.jsonl"
DATA = ROOT / "benchmarks" / "RAMDocs" / "RAMDocs_test.jsonl"
COPY = 0.8  # src/pipeline.py: two docs count as one source at ratio >= COPY

# ---- scorer, logic copied from src/ramdocs.py (normalize, words, score) ----
PUNCT = set(string.punctuation + "‘’“”–—")


def normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def words(answer):
    return re.compile(rf"(?<!\S){re.escape(answer)}(?!\S)")


def listed_text(output):
    m = re.search(r"All Correct Answers:(.*?)(?:Explanation:|$)", output, re.S | re.I)
    return normalize(m.group(1) if m else output)


def score(output, gold, wrong):
    """match: lists every gold answer and no answer only a misinfo doc supports."""
    text = listed_text(output)
    gold = {normalize(g) for g in gold}
    if not all(words(g).search(text) for g in gold):
        return False
    for g in gold:
        text = words(g).sub("|", text)
    wrong = {normalize(w) for w in wrong} - gold
    return not any(words(w).search(text) for w in wrong)


def lists_wrong(output, gold, wrong):
    """Table-1 'Wrong': the answer list contains a labeled wrong answer."""
    return frag_lists_wrong(listed_text(output), gold, wrong, _already_normalized=True)


def frag_lists_wrong(fragment, gold, wrong, _already_normalized=False):
    """The scorer's wrong-detection applied to any text fragment (e.g. one entry's answer
    forms): whole-word match of a labeled wrong answer after gold is removed. Whole-word,
    not exact-string, to match ramdocs.score()."""
    text = fragment if _already_normalized else normalize(fragment)
    gold = {normalize(g) for g in gold}
    for g in gold:
        text = words(g).sub("|", text)
    wrong = {normalize(w) for w in wrong} - gold
    return any(words(w).search(text) for w in wrong)


# ---- near-duplicate test, mirroring src/pipeline.py plain()/independent().same() ----
def plain(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(re.sub(r"[^\w\s]|_", " ", text).split())


def near_dup(a, b):
    return (
        SequenceMatcher(
            None, plain(a).split(), plain(b).split(), autojunk=False
        ).ratio()
        >= COPY
    )


def main():
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    first, *lines = RUN.read_text(encoding="utf-8").splitlines()
    config = json.loads(first)["config"]
    answers = {a["id"]: a for a in map(json.loads, lines)}
    n = len(rows)

    print("=" * 70)
    print(
        "CONFIG:",
        config["method"],
        "| mode",
        config["mode"],
        "| memory",
        config["memory"],
        "|",
        config["model"].split("/")[-1],
        "|",
        config["gpu"],
    )
    print("rows:", n, "| answers:", len(answers))
    print("row keys:", list(rows[0].keys()))
    print("doc keys:", list(rows[0]["documents"][0].keys()))
    print("=" * 70)

    # ---- 1. headline re-derivation ----
    match = sum(
        score(answers[i]["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"])
        for i in answers
    )
    wrongc = sum(
        lists_wrong(
            answers[i]["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"]
        )
        for i in answers
    )
    calls = sum(a["calls"] for a in answers.values()) / n
    tin = sum(a["prompt_tokens"] for a in answers.values()) / n
    tout = sum(a["completion_tokens"] for a in answers.values()) / n
    listed_per_q = [
        len([x for e in a.get("entries", []) for x in e.get("answers", [])])
        for a in answers.values()
    ]
    gold_per_q = [len(r["gold_answers"]) for r in rows]
    print(
        f"[1] MATCH          {match}/{n} = {100*match/n:.1f}%   (report, tab:preliminary-results: 38.8 = 194)"
    )
    print(f"    WRONG          {wrongc}                 (report: 173)")
    print(f"    calls/q        {calls:.1f}               (report: 8.4)")
    print(
        f"    tokens/q       in {tin:.0f}, out {tout:.0f}   (report: ~5503 in, 726 out)"
    )
    print(
        f"    answers/q      {sum(listed_per_q)/n:.2f}            (report: 2.63; gold {sum(gold_per_q)/n:.2f})"
    )

    # ---- 2. misinfo documents and entity-swap near-copies ----
    doc_types = collections.Counter(d.get("type") for r in rows for d in r["documents"])
    q_with_misinfo = sum(
        any(d.get("type") == "misinformation" for d in r["documents"]) for r in rows
    )
    # some RAMDocs releases label the field "misinfo"; detect the actual spelling
    misinfo_label = next((t for t in doc_types if t and "mis" in t.lower()), None)
    q_with_misinfo = sum(
        any(d.get("type") == misinfo_label for d in r["documents"]) for r in rows
    )
    correct_label = next((t for t in doc_types if t and "corr" in t.lower()), None)

    misinfo_total = 0
    misinfo_nearcopy = 0  # near-dup of ANY same-q doc
    misinfo_nearcopy_correct = (
        0  # near-dup of a same-q CORRECT doc with a DIFFERENT answer (entity swap)
    )
    for r in rows:
        docs = r["documents"]
        for i, d in enumerate(docs):
            if d.get("type") != misinfo_label:
                continue
            misinfo_total += 1
            if any(
                j != i and near_dup(d["text"], e["text"]) for j, e in enumerate(docs)
            ):
                misinfo_nearcopy += 1
            if any(
                j != i
                and e.get("type") == correct_label
                and near_dup(d["text"], e["text"])
                and normalize(str(e.get("answer", "")))
                != normalize(str(d.get("answer", "")))
                for j, e in enumerate(docs)
            ):
                misinfo_nearcopy_correct += 1
    print("=" * 70)
    print(f"[2] doc types: {dict(doc_types)}")
    print(f"    misinfo label = {misinfo_label!r}; correct label = {correct_label!r}")
    print(f"    questions with >=1 misinfo doc: {q_with_misinfo}     (report: 243)")
    print(f"    misinfo docs total: {misinfo_total}")
    print(
        f"    misinfo docs that are near-copies of ANY same-q doc:        {misinfo_nearcopy} "
        f"({100*misinfo_nearcopy/max(1,misinfo_total):.0f}%)"
    )
    print("    misinfo docs that are near-copies of a CORRECT same-q doc")
    print(
        f"      with a different answer (entity-swap):                   {misinfo_nearcopy_correct} "
        f"({100*misinfo_nearcopy_correct/max(1,misinfo_total):.0f}%)   (report: 41%)"
    )

    # ---- 3. THE mechanism, scorer-faithful (whole-word wrong-detection; doc->SET of
    #         cluster entities to handle multi-card docs) ----
    def doc_entities(a, docnum):
        return {
            c.get("entity")
            for c in a.get("trace", {}).get("map", {}).get("clusters", [])
            if docnum in c.get("docs", [])
        }

    broad, split, twin_dropped, same_entity = [], [], [], []
    for i, a in answers.items():
        r = rows[i]
        if not lists_wrong(a["output"], r["gold_answers"], r["wrong_answers"]):
            continue
        docs = r["documents"]
        is_broad = is_split = is_dropped = False
        for e in a.get("entries", []):
            if not frag_lists_wrong(
                " ".join(str(x) for x in e.get("answers", [])),
                r["gold_answers"],
                r["wrong_answers"],
            ):
                continue  # this entry does not list a labeled wrong answer
            for dn in e.get("sources", []):
                if (
                    not (1 <= dn <= len(docs))
                    or docs[dn - 1].get("type") != misinfo_label
                ):
                    continue
                d = docs[dn - 1]
                twins = [
                    j + 1
                    for j, o in enumerate(docs)
                    if j + 1 != dn
                    and o.get("type") == correct_label
                    and near_dup(d["text"], o["text"])
                    and normalize(str(o.get("answer", "")))
                    != normalize(str(d.get("answer", "")))
                ]
                if not twins:
                    continue
                is_broad = True
                em = doc_entities(a, dn)
                for t in twins:
                    et = doc_entities(a, t)
                    if not et:
                        is_dropped = True
                    elif em and em.isdisjoint(et):
                        is_split = True
        if is_broad:
            broad.append(i)
            (split if is_split else twin_dropped if is_dropped else same_entity).append(
                i
            )
    print("=" * 70)
    print(
        f"[3] of {wrongc} WRONG questions (scorer-faithful whole-word wrong-detection):"
    )
    print(
        f"    BROAD  wrong answer traces to an entity-swap misinfo near-copy:      {len(broad)}"
    )
    print(
        f"    SPLIT  map put misinfo + its correct twin under DIFFERENT entities:  {len(split)}   <- the entity split (tab:wrong-mechanism)"
    )
    print(
        f"    twin dropped before the map (no verified card):                      {len(twin_dropped)}  {twin_dropped}"
    )
    print(
        f"    mapped under the SAME entity, wrong still listed:                    {len(same_entity)}"
    )
    print(
        f"    partition check: {len(split)}+{len(twin_dropped)}+{len(same_entity)} = "
        f"{len(split)+len(twin_dropped)+len(same_entity)} (== BROAD {len(broad)})"
    )
    print(f"    example SPLIT qids: {split[:12]}")

    # ---- 4. adjudication tiers, re-derived from traces (report, sec:results) ----
    bases = collections.Counter()
    reached = 0
    for a in answers.values():
        for rec in a.get("trace", {}).get("adjudicate", []):
            reached += 1
            basis = rec.get("basis", "")
            bases[basis.split(" (")[0].split(":")[0] if basis else "unsettled"] += 1
    print("=" * 70)
    print(f"[4] contradictions that reached adjudication: {reached}    (report: 91)")
    for b, c in bases.most_common():
        print(f"      {c:3}  {b}")


if __name__ == "__main__":
    main()
