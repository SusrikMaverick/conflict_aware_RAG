"""Focused checks for the subject-first extraction inputs."""

import json
import unittest

from src.subject_first import EXTRACT_WITH_SUBJECT_NOTES, prepare_subject_notes


QUESTION = "When did Araki Station open?"
DOCUMENTS = [
    {"text": "Araki Station in Chiba opened on April 1, 1958."},
    {"text": "Araki Station on the Kagoshima Main Line opened on April 20, 1910."},
]
NOTES = [
    {"document": 1, "identity": "Araki Station in Chiba", "context": "opened on April 1, 1958"},
    {"document": 2, "identity": "Araki Station on the Kagoshima Main Line"},
    {"document": 1, "identity": "Araki Station on the Kagoshima Main Line"},
]


class Session:
    def __init__(self):
        self.trace = {}
        self.calls = []

    def ask(self, prompt, token_cap, **kwargs):
        self.calls.append(kwargs["step"])
        return [{"notes": NOTES}], ""


class SubjectFirstTests(unittest.TestCase):
    def test_generated_notes_only_reach_their_verified_document(self):
        session = Session()
        grouping, hints = prepare_subject_notes(session, QUESTION, DOCUMENTS)
        self.assertEqual(session.calls, ["document_notes"])
        self.assertEqual(json.loads(hints[1]), [
            {"identity": "Araki Station in Chiba", "context": "opened on April 1, 1958"},
        ])
        self.assertEqual(json.loads(hints[2]), [{"identity": NOTES[1]["identity"]}])
        self.assertIn('Document 2: identity evidence: "Araki Station on the Kagoshima Main Line"', grouping)
        self.assertEqual(session.trace["subject_first"], {
            "notes_source": "generated", "guided_documents": [1, 2],
        })

    def test_saved_notes_are_verified_without_another_model_call(self):
        session = Session()
        grouping, hints = prepare_subject_notes(session, QUESTION, DOCUMENTS, cached_notes=NOTES)
        self.assertEqual(session.calls, [])
        self.assertEqual(session.trace["subject_first"]["notes_source"], "saved")
        self.assertEqual(len(json.loads(hints[1])), 1)
        self.assertIn("Document 1", grouping)

    def test_empty_saved_notes_provide_no_hints(self):
        session = Session()
        self.assertEqual(prepare_subject_notes(session, QUESTION, DOCUMENTS, cached_notes=[]), ("", {}))
        self.assertEqual(session.calls, [])

    def test_extraction_prompt_reads_hints_before_document_and_keeps_card_fields(self):
        rendered = EXTRACT_WITH_SUBJECT_NOTES.format(
            question=QUESTION, document=DOCUMENTS[0]["text"], notes='[{"identity": "Chiba"}]',
        )
        self.assertLess(rendered.index('"identity": "Chiba"'), rendered.index(DOCUMENTS[0]["text"]))
        self.assertIn("additional subjects that the notes missed", rendered)
        self.assertIn('"entity": "", "sense": "", "answer": ""', rendered)
        self.assertIn('"evidence": "", "claim": ""', rendered)


if __name__ == "__main__":
    unittest.main()
