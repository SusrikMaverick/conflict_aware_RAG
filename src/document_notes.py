"""Find source passages that help group answer cards by subject and interpretation."""

from src.pipeline import find_quote, first, show_docs


DOCUMENT_NOTES = """\
Read the documents for clues about who or what each one describes and which reading of the question it covers.

Question: {question}

{documents}

For each document with useful clues, copy short passages that identify a relevant subject or clarify its context.
Identity clues include full names, aliases, roles, locations, dates and relationships. A useful clue can come from
a document that never directly answers the question. Context clues identify the event, edition, population being
counted or time period described. Keep different subjects in separate notes if a document discusses several.
Focus on clues that can link or distinguish subjects and interpretations across documents. A shared name alone
may refer to different subjects. The proposed answer value alone is insufficient as an identity clue.

Reply with JSON only:
{{"notes": [{{"document": 1, "identity": "short exact quote", "context": "short exact quote"}}]}}
Each quote must be copied from the indicated document. Aim for a phrase or a sentence per quote; use an empty
string for a field the document does not establish. Leave out documents with neither kind of clue."""


def record_notes(session, documents, notes):
    """Verify the notes, store the accepted excerpts, and render them for grouping."""
    accepted = []
    trace = {"documents_with_notes": 0, "notes": accepted}
    session.trace["document_notes"] = trace
    if not isinstance(notes, list):
        return ""

    seen = set()
    for note in notes:
        if not isinstance(note, dict):
            continue
        doc = note.get("document")
        if type(doc) is not int or not 1 <= doc <= len(documents):
            continue
        text = documents[doc - 1]["text"]
        excerpts = {}
        for key in ("identity", "context"):
            quote = note.get(key)
            if isinstance(quote, str) and find_quote(quote, text) == "exact":
                excerpts[key] = " ".join(quote.split())
        fingerprint = (doc, excerpts.get("identity"), excerpts.get("context"))
        if excerpts and fingerprint not in seen:
            accepted.append({"document": doc, **excerpts})
            seen.add(fingerprint)

    trace["documents_with_notes"] = len({note["document"] for note in accepted})
    return "\n".join(
        f"Document {note['document']}: " + "; ".join(
            f'{key} evidence: "{note[key]}"' for key in ("identity", "context") if key in note
        )
        for note in sorted(accepted, key=lambda note: note["document"])
    )


def collect_notes(session, question, documents):
    """Read all source texts once and render only notes backed by their source."""
    if not documents:
        return record_notes(session, documents, [])
    values, _ = session.ask(DOCUMENT_NOTES, 2048, step="document_notes", question=question,
                            documents=show_docs(range(1, len(documents) + 1), documents))
    return record_notes(session, documents, (first(values, dict) or {}).get("notes"))
