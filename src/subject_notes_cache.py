"""Load source-linked notes from a completed RAMDocs document-notes run."""

import hashlib
import json
from pathlib import Path


def input_key(row):
    """Identify an input by its question and the original passages in order."""
    return row["question"], tuple(document["text"] for document in row["documents"])


def load_notes_cache(path, rows, data_sha256):
    """Return notes by input and the saved run's content digest.

    None means the notes must be generated for that input. A saved empty list
    represents a completed notes pass that found no usable excerpts.
    """
    raw = Path(path).read_bytes()
    lines = raw.splitlines()
    if not lines:
        raise ValueError("The document-notes run is empty.")
    header = json.loads(lines[0])
    config = header.get("config") if isinstance(header, dict) else None
    if not isinstance(config, dict) or config.get("experiment") != "document-notes":
        raise ValueError("Expected a completed document-notes run.")
    if config.get("data_sha256") != data_sha256:
        raise ValueError("The document-notes run used different RAMDocs inputs.")

    notes_by_input, seen_ids = {}, set()
    for line in lines[1:]:
        record = json.loads(line)
        index = record.get("id") if isinstance(record, dict) else None
        if type(index) is not int or index not in range(len(rows)) or index in seen_ids:
            raise ValueError(f"Invalid or duplicate question ID in the document-notes run: {index!r}.")
        seen_ids.add(index)
        row = rows[index]
        if record.get("question") != row["question"]:
            raise ValueError(f"Question {index} in the document-notes run does not match the dataset.")

        trace = record.get("trace", {})
        if not isinstance(trace, dict):
            raise ValueError(f"Question {index} has an invalid run trace.")
        notes = None
        if "document_notes" in trace:
            saved = trace["document_notes"]
            notes = saved.get("notes") if isinstance(saved, dict) else None
            if not isinstance(notes, list) or not all(isinstance(note, dict) for note in notes):
                raise ValueError(f"Question {index} has invalid saved document notes.")

        key = input_key(row)
        if key in notes_by_input and notes_by_input[key] != notes:
            # Repeated inputs with inconsistent traces are safer to regenerate.
            notes_by_input[key] = None
        else:
            notes_by_input[key] = notes

    if len(seen_ids) != len(rows):
        raise ValueError(f"The document-notes run has {len(seen_ids)}/{len(rows)} questions.")
    return notes_by_input, hashlib.sha256(raw).hexdigest()
