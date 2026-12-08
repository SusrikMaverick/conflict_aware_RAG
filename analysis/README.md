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

It prints four sections, each value beside the one the report quotes:

1. The headline, rescored with the logic of `src/ramdocs.py`: 194 of 500 questions
   matched (38.8%), 173 that list a labeled wrong answer, 8.4 calls and about 5,503
   input and 726 output tokens per question.
2. The misinformation documents: 307, of which 127 (41%) are near-copies of a correct
   document for the same question with a different answer (entity-swap near-copies,
   under the pipeline's own source-merging test, a word-sequence similarity of at least
   0.8).
3. The 173 wrong questions: in 54, a listed wrong answer comes from an entity-swap
   near-copy. In 35 of those the evidence map put the copy and its correct twin under
   different entities, in 17 under the same entity, and in 2 the twin produced no
   verified card. The other 119 involve no entity-swap near-copy.
4. The 91 contradictions that reached adjudication: 60 settled by a forced choice (56
   by the model's reading of the documents, 4 by more independent sources), 25 by a
   majority of independent sources and 6 by other facts in the documents.
