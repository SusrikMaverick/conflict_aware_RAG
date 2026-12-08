# Analyses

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
python3 analysis/analysis_E_evidence_map.py
```

It first prints the run's settings (method, mode, memory, model, GPU), the number of
RAMDocs rows and saved answers (500 each) and the fields of a row and of a document.
Then come four numbered sections. Where the report quotes a value, the script prints it
in parentheses beside its own: on every line of section 1, for the 243 questions and
the 41% of section 2, and for the 91 of section 4. Section 3 prints no report values.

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
   17. Then the check 35 + 2 + 17 = 54 and the first 12 SPLIT question ids. The other
   119 wrong questions (173 - 54) involve no entity-swap near-copy; the script does not
   print that count.
4. The 91 contradictions that reached adjudication, by how each was settled: 60 forced,
   25 by a majority of independent sources and 6 by other facts in the documents. The
   script groups each settlement's basis by the text before its first colon, so the 60
   forced picks are not split into the two kinds the report counts apart: 56 settled by
   the model's own reading of the documents and 4 by more independent sources.
