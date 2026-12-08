"""Review an Evidence-Map draft against the original documents and cards."""

import json

from src.pipeline import find_quote, first, plain, show_docs, stated


RECALL = """\
Answer this question from your own knowledge. List the distinct interpretations you know
and their possible answers. Leave anything uncertain out. This is a fallible draft that
will be checked against the documents later.

Question: {question}

Return JSON only: {{"draft": ["one possible answer with its subject identified"]}}."""

REVIEW = """\
Answer the question using the original documents. Read the documents first and form a
provisional answer for each distinct person, place, event, or other interpretation the
question fits. Then use the cards and both drafts to check for missing answers and
competing claims. The drafts and cards can be mistaken. A draft without support in the
documents is insufficient evidence.

Question: {question}

Original documents:
{documents}

Source-linked cards:
{cards}

Question-only draft from model memory:
{memory}

Earlier draft from grouping and resolving the cards:
{draft}

For each proposed answer, check that the cited passage asserts it for the exact subject,
relation, and scope of the question. Compare incompatible answers only if they refer to
the same subject, interpretation, and time. Prefer specific corroborating evidence over
repeated wording. Keep correct answers for separate subjects or interpretations, even
if they were missing in the drafts. Use one concise form per distinct answer and include
necessary precision, such as the full date or unit. Copy each answer and its supporting
quote from the cited original document.

Return JSON only. If a passage supports an answer, use this format:
{{"decision": "answer", "answers": [{{"entity": "specific subject", "sense": "event or scope",
"as_of": "time or not stated", "answer": "concise answer from quote", "document": 1,
"quote": "verbatim passage asserting the answer"}}]}}
If the documents do not support any answer, return {{"decision": "no_supported_answer", "answers": []}}.
Use "not stated" for an unstated sense or time. The as_of field is when the claim was
true or observed, distinct from an answer that happens to be a date."""


def _reviewed_entry(item, documents):
    """Convert an answer to a pipeline entry when its cited text can be checked."""
    if not isinstance(item, dict):
        return None
    entity, answer, quote = (item.get(key) for key in ("entity", "answer", "quote"))
    sense, as_of = item.get("sense", "not stated"), item.get("as_of", "not stated")
    document = item.get("document")
    if (any(not isinstance(value, str) for value in (entity, answer, quote, sense, as_of))
            or not all(stated(value) for value in (entity, answer, quote))
            or type(document) is not int or not 1 <= document <= len(documents)
            or find_quote(quote, documents[document - 1]["text"]) != "exact"
            or find_quote(answer, quote) != "exact"):
        return None
    return {
        "entity": entity.strip(),
        "sense": sense.strip() or "not stated",
        "answers": [answer.strip()],
        "date": as_of.strip() or "not stated",
        "sources": [document],
        "independent_sources": 1,
        "basis": "final document review",
        "quote": quote.strip(),
    }


def review_final(session, question, documents, cards, entries):
    """Run a question-only draft and a document-first review of the resolved answer."""
    record = {"draft": entries}
    session.trace["combined_review"] = record
    if any("sides" in entry for entry in entries):
        record["decision"] = "kept draft with an unresolved disagreement"
        return entries

    values, _ = session.ask(RECALL, 512, step="combined_recall", question=question)
    proposed = (first(values, dict) or {}).get("draft")
    memory = proposed if isinstance(proposed, list) and all(isinstance(item, str) for item in proposed) else []
    record["memory"] = memory

    card_fields = ("id", "doc", "entity", "sense", "as_of", "answer", "evidence")
    shown_cards = [{key: card[key] for key in card_fields} for card in cards]
    values, _ = session.ask(
        REVIEW, 1024, step="combined_review", question=question,
        documents=show_docs(range(1, len(documents) + 1), documents),
        cards=json.dumps(shown_cards, ensure_ascii=False),
        memory=json.dumps(memory, ensure_ascii=False),
        draft=json.dumps(entries, ensure_ascii=False),
    )
    review = first(values, dict) or {}
    record["review"] = review
    proposed = review.get("answers")
    if review.get("decision") == "no_supported_answer" and proposed == []:
        record["decision"] = "review found no supported answer"
        return []
    if review.get("decision") != "answer" or not isinstance(proposed, list) or not proposed:
        record["decision"] = "kept draft because the review reply was malformed"
        return entries

    reviewed = {}
    for item in proposed:
        entry = _reviewed_entry(item, documents)
        if entry is None:
            record["decision"] = "kept draft because a reviewed answer lacked verified source text"
            return entries
        key = tuple(plain(entry[field]) for field in ("entity", "sense", "date")) + (plain(entry["answers"][0]),)
        reviewed.setdefault(key, entry)
    record["decision"] = "accepted reviewed answer set"
    return list(reviewed.values())
