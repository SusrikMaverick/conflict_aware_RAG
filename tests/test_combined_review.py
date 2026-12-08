import json
import unittest

from src.combined_review import review_final
from src.pipeline import respond


class FakeSession:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []
        self.trace = {}

    def ask(self, prompt, max_tokens, *, step, **parts):
        self.calls.append((step, prompt.format(**parts), parts))
        reply = next(self.replies)
        return [reply], json.dumps(reply)


DOCS = [
    {"text": "Jordan Lee, the botanist, was born in 1934."},
    {"text": "The architect Jordan Lee was born in 1961."},
]
DRAFT = [{"entity": "Jordan Lee, the botanist", "sense": "birth", "answers": ["1934"], "sources": [1]}]
FIRST = {"entity": "Jordan Lee, the botanist", "sense": "birth", "answer": "1934", "document": 1,
         "quote": DOCS[0]["text"]}
SECOND = {"entity": "Jordan Lee, the architect", "sense": "birth", "answer": "1961", "document": 2,
          "quote": DOCS[1]["text"]}


class CombinedReviewTests(unittest.TestCase):
    def test_recovers_source_grounded_answer_missing_from_draft(self):
        session = FakeSession({"draft": ["Jordan Lee was born in 1900"]},
                              {"decision": "answer", "answers": [FIRST, SECOND, SECOND]})
        cards = [{"id": 1, "doc": 1, "entity": FIRST["entity"], "sense": "birth", "as_of": "not stated",
                  "answer": FIRST["answer"], "evidence": FIRST["quote"]}]
        output = review_final(session, "When was Jordan Lee born?", DOCS, cards, DRAFT)

        self.assertEqual(["combined_recall", "combined_review"], [call[0] for call in session.calls])
        self.assertEqual({"question": "When was Jordan Lee born?"}, session.calls[0][2])
        self.assertIn(DOCS[1]["text"], session.calls[1][1])
        for key in ("cards", "memory", "draft"):
            self.assertTrue(json.loads(session.calls[1][2][key]))
        self.assertEqual([entry["answers"] for entry in output], [["1934"], ["1961"]])
        self.assertEqual([entry["sources"] for entry in output], [[1], [2]])
        self.assertIn("Jordan Lee, the architect", respond(output))

    def test_invalid_or_incomplete_review_keeps_the_entire_draft(self):
        cases = [
            {"decision": "answer", "answers": [FIRST, {**SECOND, "document": 1}]},
            {"decision": "answer", "answers": [FIRST, {**SECOND, "answer": "1971"}]},
            {"decision": "answer", "answers": []},
        ]
        for review in cases:
            with self.subTest(review=review):
                session = FakeSession({"draft": []}, review)
                self.assertIs(review_final(session, "When was Jordan Lee born?", DOCS, [], DRAFT), DRAFT)

    def test_explicitly_unsupported_answer_can_abstain(self):
        session = FakeSession({"draft": []}, {"decision": "no_supported_answer", "answers": []})
        self.assertEqual(review_final(session, "When was Jordan Lee born?", DOCS, [], DRAFT), [])

    def test_existing_unresolved_disagreement_is_preserved(self):
        draft = [{"answers": [], "sides": [{"answers": ["1934"]}, {"answers": ["1961"]}]}]
        session = FakeSession()
        self.assertIs(review_final(session, "When was Jordan Lee born?", DOCS, [], draft), draft)
        self.assertFalse(session.calls)


if __name__ == "__main__":
    unittest.main()
