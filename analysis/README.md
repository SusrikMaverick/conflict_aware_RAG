# Analyses

These scripts re-derive, without any model call, the report's numbers about the four
saved Qwen2.5-72B-Instruct-AWQ RAMDocs runs in `runs/`. Each needs Python 3.10 or newer
and the standard library only, and runs in about a second.

| Script | What it rebuilds |
|---|---|
| `rescore_table1_v2.py` | Table 1 (`tab:preliminary-results`) under `answer_boundary_v2` |
| `ramdocs_72b_tests.py` | The paired tests and counts the results section, the abstract and the conclusion quote about those runs |
| `analysis_E_evidence_map.py` | Table 6 (`tab:wrong-mechanism`): where the pipeline's wrong answers come from, and the counts the text adds to it |
| `call_accounting.py` | The appendix's call accounting (`sec:formal`, after Proposition `prop:cost`) |

The last three print each value beside the report's, through
`backbones/reports/report_check.py`, and take `--check`, which exits 1 when a value
differs from the report's other than as the script states. `ramdocs_72b_tests.py` pairs
the runs with the exact McNemar test of `backbones/reports/compare_runs.py`. The two
that read RAMDocs's document labels need RAMDocs itself, downloaded as described under
`analysis_E_evidence_map.py` below: without it, `ramdocs_72b_tests.py` skips the four
values that need it, and `analysis_E_evidence_map.py` stops with one line that says to
download it.

## `rescore_table1_v2.py`: the 72B runs under `answer_boundary_v2`

The RAMDocs harness prints its own match score, read from the output text, under which
Plain RAG scores 26.4. The final report's preliminary comparison (Table 1, LaTeX label
`tab:preliminary-results`) scores the same four saved Qwen2.5-72B-Instruct-AWQ runs
with the supplement's `answer_boundary_v2` scorer instead, the scorer of the 7B block of
Table 2 (`tab:benchmark-results`). This script does that rescoring without any model
call or download. It parses each output's answer list with the supplement's own parser,
scores it against the supplement's RAMDocs labels, and first checks that each run holds
one answer per RAMDocs question, in RAMDocs order (by the question text). It needs
Python 3.10 or newer and the standard library only, and runs in under a second.

```bash
python3 analysis/rescore_table1_v2.py
```

It prints one row per run, in the table's columns and order:

```text
RAMDocs, 500 questions, scored with answer_boundary_v2
Method | Match % (count) | Strict % (count) | Wrong | Failed | Calls | Input tok. | Output tok.
Plain RAG | 26.0 (130) | 22.8 (114) | 97 | 19 | 1.0 | 1,510 | 111
MADAM-RAG | 27.8 (139) | 23.2 (116) | 52 | 10 | 18.2 | 11,263 | 1,731
Evidence-Map Pipeline, forced | 38.8 (194) | 28.6 (143) | 173 | 0 | 8.4 | 5,503 | 726
Evidence-Map Pipeline, forced, memory | 38.8 (194) | 28.6 (143) | 173 | 0 | 9.4 | 5,666 | 751
```

Wrong counts the questions whose answer list keeps a labeled wrong answer. Failed counts
the outputs without a readable answer list: they stay in the denominator and are never
counted as wrong. Calls and tokens are means per question.

## `ramdocs_72b_tests.py`: the paired tests behind the 72B results

```bash
python3 analysis/ramdocs_72b_tests.py --check
```

It scores every question as `rescore_table1_v2.py` does (it imports that script's
parser, scorer and run loading) and prints:

- the exact McNemar splits of the pipeline (forced, documents only) against MADAM-RAG
  and Plain RAG: 108 to 53 (p = 1.7e-05, the abstract's p < 0.001) and 112 to 48
  (p = 4.5e-07) on answer match, 81 to 54 and 82 to 53 on strict set match, both
  0.031 after Holm's correction over the four tests, and the strict set scores 28.6,
  23.2 and 22.8;
- the pipeline's 306 questions without answer match: 189 miss a gold answer and 173
  list a labeled wrong one;
- the one output that `--memory` changes;
- answers per question for Plain RAG and MADAM-RAG;
- with RAMDocs downloaded, the 257 questions without a misinformation document and the
  243 with one, the answer match of each run on both (124, 79, 81 and 70, 60, 49), and
  the first documents: 476 correct, 24 distractors, none misinformation. Without
  RAMDocs these are skipped.

Three values differ from the report, and the script says why. Answers per question are
1.84 (Plain RAG, over the 481 outputs whose answer list the parser reads) and 1.67
(MADAM-RAG, over 490) under the supplement's parser, the one Table 1 uses; the report's
1.83 and 1.66 came from an earlier parse of the answer lists that is not shipped and is
not reconstructed here.
And the memory run's traces show the memory tier tried in 45 adjudications, where the
report says that no contradiction reached it; the memory tier settled none of them,
since no adjudication has the basis "the model's memory".

## `analysis_E_evidence_map.py`: where the pipeline's wrong answers come from

The script re-derives, without any model call, the Evidence-Map Pipeline's RAMDocs
numbers from its saved run (Qwen2.5-72B-Instruct-AWQ, forced mode, 500 questions) and
traces each listed wrong answer back to its source document. It produces the numbers of
the final report's wrong-answer table (Table 6, LaTeX label `tab:wrong-mechanism`) and
re-derives the RAMDocs results that table rests on (`tab:preliminary-results` and the
section `sec:results`). It needs Python 3.10 or newer and the standard library only, and
runs in under a second.

### Input

- `runs/ramdocs-pipeline-forced-vllm.jsonl`: the saved run, in this repository.
- `benchmarks/RAMDocs/RAMDocs_test.jsonl`: RAMDocs (MIT License) at revision
  `9c041bfd158c603b615883d9a931b00cbc141494`. It is not in this repository
  (`benchmarks/` is git-ignored), so download it first, from the repository root:

```bash
mkdir -p benchmarks/RAMDocs
curl -L -o benchmarks/RAMDocs/RAMDocs_test.jsonl \
  https://huggingface.co/datasets/HanNight/RAMDocs/resolve/9c041bfd158c603b615883d9a931b00cbc141494/RAMDocs_test.jsonl
sha256sum benchmarks/RAMDocs/RAMDocs_test.jsonl
# c67f699c97349f00cf1bd08d1dbf8ca1d0cc38c306715c93a10a4f961dcf28b7
```

The script reads the documents' `type` and `answer` labels from this file, which the
pipeline itself never saw.

### Run

```bash
python3 analysis/analysis_E_evidence_map.py --check
```

It first prints the run's settings (method, mode, memory, model, GPU), the number of
RAMDocs rows and saved answers (500 each) and the fields of a row and of a document.
Then come five numbered sections. In sections 1 to 4, where the report quotes a value,
the script prints it in parentheses beside its own: on every line of section 1, for the
243 questions and the 41% of section 2, and for the 91 of section 4. Section 5 and a
closing `[check]` block print every value the report quotes beside the report's, the
block for sections 1 to 4; `--check` exits 1 when one differs other than as stated.

1. The headline, rescored with the logic of `src/ramdocs.py`: answer match 194 of 500
   (38.8%), 173 questions that list a labeled wrong answer, and per question 8.4 calls,
   5,503 input and 726 output tokens and 2.63 listed answers (2.20 in the gold lists).
2. The documents by type (1,918 correct, 541 noise, 307 misinformation) and the 243
   questions with at least one misinformation document. Of the 307 misinformation
   documents, 133 (43%) are near-copies of another document for the same question, and
   127 (41%) are near-copies of a correct document for the same question with a
   different answer: the entity-swap near-copies. A near-copy is a pair that passes the
   pipeline's own source-merging test, a word-sequence similarity of at least 0.8.
3. The 173 wrong questions: in 54, a listed wrong answer comes from an entity-swap
   near-copy (BROAD). Of those 54, the evidence map put the copy and its correct twin
   under different entities in 35 (SPLIT), the twin produced no verified card in 2
   (questions 140 and 413), and the two were mapped under the same entity in the other
   17. Then the check 35 + 2 + 17 = 54 and the first 12 SPLIT question ids.
4. The 91 contradictions that reached adjudication, by how each was settled: 56 by the
   model's own reading of the documents (a forced choice), 25 by a majority of
   independent sources, 6 by other facts in the documents and 4 by a forced pick with
   more independent sources.
5. The counts the report adds to Table 6. Token-set Jaccard similarity over the scorer's
   normalized words, at the same 0.8, finds an entity-swap twin for 117 misinformation
   documents (38%). Of the 17 same-entity questions, 8 list the wrong answer in an entry
   that also cites the correct twin, in 6 a relation label kept the two answers apart,
   and in 3 an adjudication tier settled the contradiction for the fake (2 by other
   facts, 1 by a majority); none of the 17 reached a forced pick. The other 119 wrong
   questions (69%) involve no entity-swap near-copy: in 71 an entry that lists the
   wrong answer cites a misinformation document, and in 48 those entries cite only
   correct documents. Of the 56 forced choices, 54 left standing an answer that is not
   a labeled wrong answer. Counted instead by the documents behind the standing answer,
   it is 53: in questions 45, 163 and 409 only misinformation documents give it. The
   report's "non-misinformation answer" reads either way, and the script prints both.

## `call_accounting.py`: the calls per question

```bash
python3 analysis/call_accounting.py --check
```

It counts the pipeline's model calls by the step each one's trace names (forced run,
without memory) and prints 8.38 calls per question: 1.00 intake, 5.53 extraction (one per
document, 1 to 12 documents) and 0.93 map calls (one whenever more than one card is
verified), then 0.25 explain, 0.43 relation-label and 0.24 adjudication calls, which
arise only when the map holds more than one answer cluster: 0.92 of the 8.38 (11%). No
call recalls the model's memory or asks for source information. As a consistency check
of the trace against the call log, with no report value beside it, it checks that
Proposition `prop:cost`'s count equals the recorded calls on every question, and stops
if it does not. For MADAM-RAG it prints 18.2 calls per question (3 to 39), made of two
or three debate rounds, each with one agent per document, plus one to three aggregation
calls. It reads only the runs and the supplement's inputs, so it needs no download.

## Tests

```bash
python3 -m pytest analysis/tests
```

Run them from the repository root, with pytest installed. They check every script's
`--check` on the saved runs, that a run read in place of another fails it, and that the
values needing RAMDocs are skipped without it; the tests of
`analysis_E_evidence_map.py` that read RAMDocs skip with "RAMDocs not downloaded: see
analysis/README.md", and one checks that the script stops in one line without it.
