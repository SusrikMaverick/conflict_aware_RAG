"""Supply verified subject notes to fact-card extraction."""

import json

from src import document_notes
from src.pipeline import EXTRACT


SUBJECT_GUIDANCE = """\
Source-verified subject notes for this document:
{notes}

Use the notes to distinguish people, places, works, and events before extracting answers.
For each subject the question could refer to, look for the requested fact in the original
document and keep the full answer, including its date, unit, or qualifier when stated.
Read the whole document for additional subjects that the notes missed. A note can help
identify a subject, but each answer still needs evidence from the original document
that supports the specific fact asked for. Use the usual fact-card fields below.

Document:
{document}"""

EXTRACT_WITH_SUBJECT_NOTES = EXTRACT.replace("Document:\n{document}", SUBJECT_GUIDANCE, 1)


def prepare_subject_notes(session, question, documents, *, cached_notes=None):
    """Return notes for the grouping prompt and JSON hints for each source document."""
    if cached_notes is None:
        notes_for_grouping = document_notes.collect_notes(session, question, documents)
        source = "generated"
    else:
        notes_for_grouping = document_notes.record_notes(session, documents, cached_notes)
        source = "saved"

    by_document = {}
    for note in session.trace["document_notes"]["notes"]:
        hint = {field: note[field] for field in ("identity", "context") if field in note}
        by_document.setdefault(note["document"], []).append(hint)
    session.trace["subject_first"] = {
        "notes_source": source,
        "guided_documents": sorted(by_document),
    }
    return notes_for_grouping, {
        doc: json.dumps(hints, ensure_ascii=False) for doc, hints in by_document.items()
    }
