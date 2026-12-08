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

    python3 analysis/analysis_E_evidence_map.py [--check]

Section 5 and the closing [check] block print each value beside the report's, through
backbones/reports/report_check.py; --check exits 1 when one differs other than as
stated.
"""

import argparse
import collections
import json
import re
import string
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backbones/reports"))
from report_check import Report  # noqa: E402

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


# ---- section 5: the report's counts that sections 1 to 4 do not print ----
BY_TYPE = (
    "53",
    "counted by the type of the documents behind the standing answer, questions 45,"
    " 163 and 409 keep an answer that only misinformation documents give; the"
    " report's 'non-misinformation answer' reads either way, and its 54 counts the"
    " standing answers that are not labeled wrong",
)


def clusters(a, docnum, key):
    """The values of `key` (entity or answer) of the map clusters holding a document."""
    return {
        c.get(key)
        for c in a.get("trace", {}).get("map", {}).get("clusters", [])
        if docnum in c.get("docs", [])
    }


def entity_swap_twins(docs, dn, correct):
    """The correct documents of the same question that document dn near-copies with a
    different answer (the test of sections 2 and 3)."""
    d = docs[dn - 1]
    return [
        j + 1
        for j, o in enumerate(docs)
        if j + 1 != dn
        and o.get("type") == correct
        and near_dup(d["text"], o["text"])
        and normalize(str(o.get("answer", ""))) != normalize(str(d.get("answer", "")))
    ]


def jaccard(a, b):
    """Token-set Jaccard similarity of two texts over the scorer's normalized words."""
    x, y = set(normalize(a).split()), set(normalize(b).split())
    return len(x & y) / len(x | y) if x | y else 1.0


def wrong_entries(a, r):
    """The answer entries that list a labeled wrong answer."""
    return [
        e
        for e in a.get("entries", [])
        if frag_lists_wrong(
            " ".join(str(x) for x in e.get("answers", [])),
            r["gold_answers"],
            r["wrong_answers"],
        )
    ]


def table6_extras(rows, answers, same_entity, broad, labels, report):
    """Jaccard near-copies, how the 17 same-entity questions kept their wrong answer,
    and what the 119 questions without an entity-swap near-copy cite."""
    misinfo, correct = labels
    where = "sec:results"
    fakes = [d for r in rows for d in r["documents"] if d.get("type") == misinfo]
    jac = sum(
        any(
            o.get("type") == correct
            and jaccard(d["text"], o["text"]) >= COPY
            and normalize(str(o.get("answer", "")))
            != normalize(str(d.get("answer", "")))
            for o in r["documents"]
            if o is not d
        )
        for r in rows
        for d in r["documents"]
        if d.get("type") == misinfo
    )
    ours = f"{jac} ({round(100 * jac / len(fakes))}%)"
    label = "misinformation documents with a Jaccard near-copy twin"
    report.value(label, ours, "117 (38%)", where)

    paths, bases, forced = collections.Counter(), collections.Counter(), 0
    for i in same_entity:
        a, r = answers[i], rows[i]
        docs, gold, wrong = r["documents"], r["gold_answers"], r["wrong_answers"]
        pairs = [
            (e, dn, t)
            for e in wrong_entries(a, r)
            for dn in e.get("sources", [])
            if 1 <= dn <= len(docs) and docs[dn - 1].get("type") == misinfo
            for t in entity_swap_twins(docs, dn, correct)
            if clusters(a, dn, "entity") & clusters(a, t, "entity")
        ]
        adjudicated = a.get("trace", {}).get("adjudicate", [])
        forced += any((x.get("basis") or "").startswith("forced") for x in adjudicated)
        fake = set().union(*(clusters(a, dn, "answer") for _, dn, _ in pairs))
        kept = [
            x
            for x in adjudicated
            if set(x.get("answers", [])) & fake and x.get("stands") in fake
        ]
        relation = [
            lb
            for lb in a.get("trace", {}).get("label", [])
            if lb.get("relation") in ("different entity", "different sense")
            and any(frag_lists_wrong(str(lb.get(k, "")), gold, wrong) for k in "ab")
        ]
        if any(t in e.get("sources", []) for e, _, t in pairs):
            paths["merged"] += 1
        elif kept:
            paths["adjudicated"] += 1
            bases[kept[0]["basis"].split(" (")[0]] += 1
        elif relation:
            paths["relation label"] += 1
        else:
            paths["none of these"] += 1
    ours = " / ".join(
        str(paths[k]) for k in ("merged", "relation label", "adjudicated")
    )
    if paths["none of these"]:
        ours += f" (and {paths['none of these']} none of these)"
    label = (
        "the 17 same-entity questions: the wrong answer listed in an entry that also"
        " cites the correct twin / a relation label kept the two apart / an"
        " adjudication tier settled for the fake"
    )
    report.value(label, ours, "8 / 6 / 3", where)
    tiers = ("other facts in the documents", "majority of independent sources")
    ours = " / ".join(str(bases.pop(k, 0)) for k in tiers)
    if bases:
        ours += f" (and {dict(bases)})"
    label = "of those adjudicated for the fake, settled by other facts / majority"
    report.value(label, ours, "2 / 1", where)
    label = "of the 17, questions with a forced pick"
    report.value(label, str(forced), "0", where)

    residual = collections.Counter()
    for i, a in answers.items():
        r = rows[i]
        if i in broad or not lists_wrong(
            a["output"], r["gold_answers"], r["wrong_answers"]
        ):
            continue
        docs = r["documents"]
        cited = {
            docs[dn - 1].get("type")
            for e in wrong_entries(a, r)
            for dn in e.get("sources", [])
            if 1 <= dn <= len(docs)
        }
        kind = (
            "misinfo" if misinfo in cited else "only" if cited == {correct} else "other"
        )
        residual[kind] += 1
    total = sum(residual.values())
    share = round(100 * total / (total + len(broad)))
    ours = f"{total} ({share}%) = {residual['misinfo']} + {residual['only']}"
    if residual["other"]:
        ours += f" + {residual['other']} citing neither"
    label = (
        "wrong questions without an entity-swap near-copy = an entry that lists the"
        " wrong answer cites a misinformation document + the entries cite only correct"
        " documents"
    )
    report.value(label, ours, "119 (69%) = 71 + 48", where)


def forced_choices(rows, answers, labels, report):
    """The standing answer of each contradiction the model's forced choice settled."""
    misinfo, where = labels[0], "sec:results"
    model = [
        (i, x)
        for i, a in answers.items()
        for x in a.get("trace", {}).get("adjudicate", [])
        if (x.get("basis") or "").startswith("forced: the model")
    ]
    label = "contradictions settled by the model's forced choice"
    report.value(label, str(len(model)), "56", where)
    not_wrong = sum(
        not frag_lists_wrong(
            str(x.get("stands")), rows[i]["gold_answers"], rows[i]["wrong_answers"]
        )
        for i, x in model
    )
    label = "of those, the standing answer is not a labeled wrong answer"
    report.value(label, str(not_wrong), "54", where)
    only_fake = 0
    for i, x in model:
        docs, found = rows[i]["documents"], answers[i]["trace"]["map"]["clusters"]
        # the standing answer's own cluster; where the map names the entity otherwise
        # (question 409), every cluster with that answer
        same = [c for c in found if c.get("answer") == x.get("stands")]
        own = [
            c
            for c in same
            if (c.get("entity"), c.get("sense")) == (x.get("entity"), x.get("sense"))
        ]
        behind = {dn for c in own or same for dn in c.get("docs", [])}
        types = {docs[dn - 1].get("type") for dn in behind if 1 <= dn <= len(docs)}
        only_fake += bool(types) and types <= {misinfo}
    label = "of those, a non-misinformation document gives the standing answer"
    report.value(label, str(len(model) - only_fake), "54", where, known=BY_TYPE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on a mismatch")
    args = parser.parse_args(argv)
    if not DATA.exists():
        sys.exit(
            f"{DATA} is missing: download RAMDocs first, as analysis/README.md says"
            " (analysis_E_evidence_map.py, Input)"
        )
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
            bases[basis.split(" (")[0] if basis else "unsettled"] += 1
    print("=" * 70)
    print(f"[4] contradictions that reached adjudication: {reached}    (report: 91)")
    for b, c in bases.most_common():
        print(f"      {c:3}  {b}")

    report = Report()
    print("=" * 70)
    print("[5] the report's further counts, each beside the report's")
    labels = (misinfo_label, correct_label)
    table6_extras(rows, answers, same_entity, set(broad), labels, report)
    forced_choices(rows, answers, labels, report)

    print("=" * 70)
    print("[check] the values sections 1 to 4 print, beside the report's")
    r, t6 = "sec:results", "tab:wrong-mechanism"
    report.value(
        "[1] answer match",
        f"{match} ({100 * match / n:.1f}%)",
        "194 (38.8%)",
        "tab:preliminary-results",
    )
    report.value("[1] labeled wrong", str(wrongc), "173", "tab:preliminary-results")
    report.value(
        "[1] calls per question", f"{calls:.1f}", "8.4", "tab:preliminary-results"
    )
    report.value(
        "[1] tokens per question, input / output",
        f"{tin:,.0f} / {tout:,.0f}",
        "5,503 / 726",
        "tab:preliminary-results",
    )
    listed = sum(listed_per_q) / n
    report.value(
        "[1] answers per question, pipeline / gold lists",
        f"{listed:.2f} / {sum(gold_per_q) / n:.2f}",
        "2.63 / 2.20",
        r,
    )
    report.value(
        "[2] questions with a misinformation document", str(q_with_misinfo), "243", r
    )
    share = round(100 * misinfo_nearcopy_correct / misinfo_total)
    report.value(
        "[2] entity-swap near-copies of the misinformation documents",
        f"{misinfo_nearcopy_correct} of {misinfo_total} ({share}%)",
        "127 of 307 (41%)",
        r,
    )
    for label, ids, quoted in (
        ("[3] wrong questions with an entity-swap near-copy source", broad, "54 (31%)"),
        ("[3] wrong questions with the entity split", split, "35 (20%)"),
    ):
        ours = f"{len(ids)} ({round(100 * len(ids) / wrongc)}%)"
        report.value(label, ours, quoted, t6)
    report.value("[3] the twin dropped before the map", str(len(twin_dropped)), "2", t6)
    report.value("[3] mapped under the same entity", str(len(same_entity)), "17", t6)
    report.value("[4] contradictions that reached adjudication", str(reached), "91", r)
    kinds = (
        "other facts in the documents",
        "majority of independent sources",
        "forced: more independent sources",
        "forced: the model's reading of the documents",
    )
    report.value(
        "[4] settled by other facts / a majority / a forced pick with more"
        " sources / the model's forced choice",
        " / ".join(str(bases[k]) for k in kinds),
        "6 / 25 / 4 / 56",
        r,
    )
    return report.close(args.check)


if __name__ == "__main__":
    sys.exit(main())
