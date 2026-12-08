"""Recover distinct answers after the Evidence-Map Pipeline has resolved conflicts."""

import json

from src import pipeline


FIND_MISSING = """\
Look for additional answers to the question in the original documents. Read all the
documents, including passages that the earlier pipeline did not cite.

Question: {question}

Existing answer entries and conflict decisions:
{entries}

{documents}

Keep the existing decisions. Propose an answer only for an omitted person, thing, event,
or interpretation that the question genuinely asks about. A spelling variant, missing
detail, or rival value for an existing interpretation is not an additional answer.
Do not propose an answer that the earlier pipeline ruled out or left disputed.
If the evidence for a new interpretation conflicts, leave it out. A candidate needs a
passage that directly asserts the answer for that interpretation. Copy the answer
verbatim as a short phrase and quote a passage containing both the answer and its context.

Reply with JSON only. Use an empty list if nothing should be added.
{{"additions": [{{"entity": "", "sense": "", "as_of": "", "answer": "", "document": 1, "quote": ""}}]}}
"""

VERIFY_MISSING = """\
Verify these proposed additions to an existing answer. Treat the documents as evidence.

Question: {question}

Existing answer entries and conflict decisions:
{entries}

Proposed additions with document numbers and evidence:
{proposals}

{documents}

For each proposed addition, verify that its passage asserts the answer for the exact
person or thing, event, and time asked about. Check for counterevidence in the other
documents about that same interpretation. Accept only well-supported, distinct
interpretations missing from the existing entries and the other accepted additions.
Keep earlier decisions, including unresolved disagreements. If different proposed
values compete for the same interpretation, leave them out.

Reply with JSON only, listing the accepted proposal IDs. Use an empty list if none pass.
{{"accept": [1]}}
"""


def related_answers(entries):
    """Answer strings already emitted, ruled out, contested, or confined to another date."""
    for entry in entries:
        yield from entry["answers"]
        for key in ("outweighed", "sides", "other_times"):
            for alternative in entry.get(key, []):
                yield from alternative["answers"]


def same_scope(a, b):
    """Conservatively treat an unspecified scope for the same textual entity as overlapping."""
    return pipeline.plain(a["entity"]) == pipeline.plain(b["entity"]) and (
        not pipeline.stated(a["sense"])
        or not pipeline.stated(b["sense"])
        or pipeline.plain(a["sense"]) == pipeline.plain(b["sense"])
    )


def recover_missing(session, question, documents, entries):
    """Append only verified additions. Keep all of the resolver's earlier entries."""
    trace = {"proposals": [], "accepted": []}
    session.trace["missing_answers"] = trace
    if not documents:
        return entries

    context = {
        "question": question,
        "entries": json.dumps(entries, ensure_ascii=False),
        "documents": pipeline.show_docs(range(1, len(documents) + 1), documents),
    }
    values, _ = session.ask(FIND_MISSING, 1024, step="missing_answers", **context)
    found = (pipeline.first(values, dict) or {}).get("additions")
    if not isinstance(found, list):
        trace["status"] = "unreadable proposal list"
        return entries

    eligible, seen = [], set()
    prior = list(related_answers(entries))
    for index, raw in enumerate(found, 1):
        record = {"id": index, "proposal": raw}
        trace["proposals"].append(record)
        if not isinstance(raw, dict) or not all(
            isinstance(raw.get(field), str) for field in ("entity", "answer", "quote")
        ):
            record["decision"] = "invalid proposal"
            continue
        document = pipeline.number(raw.get("document"))
        quote, answer = raw["quote"].strip(), raw["answer"].strip()
        if not (
            document is not None and 1 <= document <= len(documents)
            and pipeline.stated(raw["entity"]) and pipeline.stated(answer)
            and pipeline.find_quote(quote, documents[document - 1]["text"]) == "exact"
            and f" {pipeline.plain(answer)} " in f" {pipeline.plain(quote)} "
        ):
            record["decision"] = "missing source evidence"
            continue
        sense = raw.get("sense")
        candidate = {
            "id": index, "document": document, "quote": quote, "answer": answer,
            "entity": raw["entity"].strip(),
            "sense": sense.strip() if isinstance(sense, str) and pipeline.stated(sense) else "not stated",
            "as_of": "not stated",
        }
        date = raw.get("as_of")
        if isinstance(date, str) and pipeline.stated(date) and pipeline.find_quote(date, quote) == "exact":
            candidate["as_of"] = date.strip()
        if any(same_scope(candidate, entry) for entry in entries) or any(
            pipeline.compatible(answer, value) for value in prior
        ):
            record["decision"] = "overlaps an earlier answer or conflict decision"
            continue
        key = tuple(pipeline.plain(candidate[field]) for field in ("entity", "sense", "answer"))
        if key in seen:
            record["decision"] = "duplicate proposal"
            continue
        seen.add(key)
        eligible.append(candidate)

    if not eligible:
        return entries

    values, _ = session.ask(
        VERIFY_MISSING, 256, step="verify_missing_answers",
        proposals=json.dumps(eligible, ensure_ascii=False), **context,
    )
    accepted = (pipeline.first(values, dict) or {}).get("accept")
    if not isinstance(accepted, list):
        trace["status"] = "unreadable verification"
        accepted = []
    accepted_ids = {pipeline.number(value) for value in accepted}
    selected = [candidate for candidate in eligible if candidate["id"] in accepted_ids]

    additions = []
    for chosen in eligible:
        record = trace["proposals"][chosen["id"] - 1]
        if chosen["id"] not in accepted_ids:
            record["decision"] = "verification did not accept"
            continue
        if any(
            other is not chosen and same_scope(chosen, other) for other in selected
        ) or any(pipeline.compatible(chosen["answer"], value) for value in prior):
            record["decision"] = "overlaps another selected addition"
            continue
        prior.append(chosen["answer"])
        record["decision"] = "added"
        trace["accepted"].append(chosen["id"])
        additions.append({
            "entity": chosen["entity"],
            "sense": chosen["sense"],
            "answers": [chosen["answer"]],
            "date": chosen["as_of"],
            "sources": [chosen["document"]],
            "independent_sources": 1,
            "basis": "verified in missing-answer pass",
        })
    return entries + additions
