import unittest

from src.opposing_evidence import check_opposing_evidence


class FakeSession:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def ask(self, prompt, max_tokens, *, step, **parts):
        self.calls.append((step, prompt.format(**parts)))
        return [self.verdict], ""


CANDIDATE_QUOTE = "Araki Station in Chiba opened in 1958."
IDENTITY_QUOTE = "This record covers Araki Station in Chiba."
OPPOSING_QUOTE = "The station did not open until 1960."
DOCS = [
    {"text": CANDIDATE_QUOTE},
    {"text": "Araki Station on the Kagoshima Main Line opened in 1910."},
    {"text": f"{IDENTITY_QUOTE} {OPPOSING_QUOTE}"},
]
CANDIDATE = {
    "answer": "1958", "entity_name": "Araki Station in Chiba", "sense": "opening",
    "sense_unknown": False, "date": "not stated", "independent": 1, "docs": [1],
    "cards": [{"doc": 1, "claim_kind": "fact", "attributed_to": "not stated",
               "evidence": CANDIDATE_QUOTE}],
}
YES = {
    "same_subject": True, "applies_to_claim": True, "makes_impossible": True,
    "candidate_quote": CANDIDATE_QUOTE, "identity_quote": IDENTITY_QUOTE,
    "refutation_quote": OPPOSING_QUOTE, "reason": "Both discuss the opening of the Chiba station.",
}


class OpposingEvidenceTests(unittest.TestCase):
    def test_refutation_for_same_station_can_pass(self):
        session = FakeSession(YES)
        result = check_opposing_evidence(
            session, "When did Araki Station open?", CANDIDATE, DOCS, 3, OPPOSING_QUOTE,
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(result["refutation_quote"], OPPOSING_QUOTE)
        self.assertEqual(session.calls[0][0], "opposing_evidence")
        self.assertIn(CANDIDATE_QUOTE, session.calls[0][1])
        self.assertIn(IDENTITY_QUOTE, session.calls[0][1])

    def test_opening_date_for_namesake_cannot_refute_candidate(self):
        session = FakeSession({
            "same_subject": False, "applies_to_claim": False, "makes_impossible": False,
            "reason": "The outside document describes the Kagoshima station.",
        })
        result = check_opposing_evidence(
            session, "When did Araki Station open?", CANDIDATE, DOCS, 2, DOCS[1]["text"],
        )

        self.assertFalse(result["accepted"])
        self.assertFalse(result["same_subject"])
        self.assertIn("Kagoshima", result["reason"])

    def test_missing_proposed_quote_skips_the_verifier(self):
        session = FakeSession(YES)
        result = check_opposing_evidence(
            session, "When did Araki Station open?", CANDIDATE, DOCS, 2, OPPOSING_QUOTE,
        )

        self.assertFalse(result["accepted"])
        self.assertFalse(session.calls)

    def test_malformed_verdict_or_invented_quote_cannot_refute(self):
        cases = (
            {**YES, "same_subject": "true"},
            {**YES, "identity_quote": "This record covers the station in Tokyo."},
            {**YES, "candidate_quote": DOCS[1]["text"]},
            {**YES, "refutation_quote": IDENTITY_QUOTE},
        )
        for verdict in cases:
            with self.subTest(verdict=verdict):
                result = check_opposing_evidence(
                    FakeSession(verdict), "When did Araki Station open?",
                    CANDIDATE, DOCS, 3, OPPOSING_QUOTE,
                )
                self.assertFalse(result["accepted"])


if __name__ == "__main__":
    unittest.main()
