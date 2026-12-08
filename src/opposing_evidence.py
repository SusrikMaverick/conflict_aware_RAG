"""Verify that an outside fact can rule out a particular answer."""

from src.pipeline import find_quote, first, show_answers, show_docs, stated


CHECK_OPPOSING_EVIDENCE = """\
Check whether the proposed outside fact makes the candidate answer impossible.

Question: {question}

Candidate:
{candidate}

Original documents behind the candidate:
{supporting_documents}

Original outside document:
{outside_document}

Proposed opposing fact:
{quote}

First establish that the documents refer to the same actual person, place, or thing.
Use distinguishing details. A shared name alone is insufficient. Then check whether
the outside fact applies to the event, version, or time period of the candidate.
An indirect fact, such as a birth date that makes a proposed age impossible, can
qualify if the evidence establishes the link to this subject and interpretation.
The fact must make the candidate impossible, even after allowing for different
events, time periods, or levels of precision. Silence, a weaker claim, and a
different answer about a namesake do not establish that.

Use only the supplied text. If uncertain, mark the relevant check false.
Return JSON only:
{{"same_subject": true, "applies_to_claim": true, "makes_impossible": true,
"candidate_quote": "verbatim text from an original document behind the candidate",
"identity_quote": "verbatim text from the outside document that identifies the subject",
"refutation_quote": "verbatim text from the outside document containing the proposed fact",
"reason": "explain the identity link and why the candidate is impossible"}}
When any check is false you may leave the quote fields empty."""


def check_opposing_evidence(session, question, candidate, documents, document_number, quote):
    """Return the decision and, when accepted, the checked supporting passages."""
    if (type(document_number) is not int or not 1 <= document_number <= len(documents)
            or document_number in candidate["docs"]):
        return {"accepted": False, "reason": "the proposed fact has no outside document"}
    outside = documents[document_number - 1]["text"]
    if find_quote(quote, outside) != "exact":
        return {"accepted": False, "reason": "the proposed quote did not match the outside document exactly"}

    values, _ = session.ask(
        CHECK_OPPOSING_EVIDENCE, 512, step="opposing_evidence",
        question=question, candidate=show_answers({"A": candidate}),
        supporting_documents=show_docs(candidate["docs"], documents),
        outside_document=show_docs([document_number], documents), quote=quote,
    )
    decision = first(values, dict) or {}
    checks = ("same_subject", "applies_to_claim", "makes_impossible")
    if any(type(decision.get(key)) is not bool for key in checks):
        return {"accepted": False, "reason": "the outside-fact check was unreadable"}
    reason = decision.get("reason")
    if any(not decision[key] for key in checks):
        explanation = reason if isinstance(reason, str) and stated(reason) else "the outside fact did not refute the answer"
        return {
            "accepted": False,
            "reason": explanation,
            **{key: decision[key] for key in checks},
        }
    candidate_quote, identity_quote, refutation_quote = (decision.get(key) for key in (
        "candidate_quote", "identity_quote", "refutation_quote",
    ))
    if (not all(isinstance(value, str) and stated(value)
                for value in (candidate_quote, identity_quote, refutation_quote, reason))
            or not any(find_quote(candidate_quote, documents[d - 1]["text"]) == "exact"
                       for d in candidate["docs"])
            or find_quote(identity_quote, outside) != "exact"
            or find_quote(refutation_quote, outside) != "exact"
            or find_quote(quote, refutation_quote) != "exact"):
        return {"accepted": False, "reason": "the outside-fact check cited unverifiable evidence"}
    return {"accepted": True, "reason": reason, "candidate_quote": candidate_quote,
            "identity_quote": identity_quote, "refutation_quote": refutation_quote}
