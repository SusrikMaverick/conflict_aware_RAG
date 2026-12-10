Model selection (dev set): {  "verify_entities": true,  "dev_correct": {   "without entity verification": 93,   "with entity verification": 111  },  "rule": "entity verification is kept if it scores at least as well on the dev set",  "decided": "2026-12-09T02:18:38" }

### RAMDocs-style sets: exact match (%, 95% CI)

| Method | RAMDocs | RAMDocs, shuffled | Validation | Dev (tuning) |
|---|---|---|---|---|
| Plain RAG | 26.4 ± 3.9 | 25.4 ± 3.8 | 32.0 ± 6.5 | 27.5 ± 6.2 |
| MADAM-RAG | 27.8 ± 3.9 | 27.0 ± 3.9 | 36.5 ± 6.7 | - |
| Ours, first version | 38.8 ± 4.3 | 35.6 ± 4.2 | 49.0 ± 6.9 | 46.5 ± 6.9 |
| Ours, final (+ entity verification) | 40.0 ± 4.3 | 38.4 ± 4.3 | 55.0 ± 6.9 | 55.5 ± 6.9 |

Exact match: every correct answer listed and no answer that only misinformation supports. The dev set was used for tuning; the validation set and RAMDocs were not.

### Stricter measures and cost

| Set | Method | Exact match % | Exact answer set % | Lists a wrong answer % | Answers listed | Calls / question | Tokens / question |
|---|---|---|---|---|---|---|---|
| RAMDocs, shuffled | Plain RAG | 25.4 | 22.4 | 26.0 | 1.97 | 1.0 | 1620 |
| RAMDocs, shuffled | MADAM-RAG | 27.0 | 25.2 | 11.8 | 1.66 | 18.2 | 12907 |
| RAMDocs, shuffled | Ours, first version | 35.6 | 31.2 | 37.2 | 2.66 | 8.3 | 6128 |
| RAMDocs, shuffled | Ours, final (+ entity verification) | 38.4 | 33.6 | 33.6 | 2.58 | 10.9 | 8417 |
| Validation | Plain RAG | 32.0 | 29.5 | 15.0 | 1.94 | 1.0 | 1352 |
| Validation | MADAM-RAG | 36.5 | 36.0 | 10.0 | 1.71 | 13.3 | 7869 |
| Validation | Ours, first version | 49.0 | 48.0 | 25.5 | 2.33 | 6.6 | 4625 |
| Validation | Ours, final (+ entity verification) | 55.0 | 54.0 | 18.0 | 2.21 | 8.8 | 6375 |

Exact answer set: the listed answers are the correct ones and nothing else. Gold answers per question: RAMDocs, shuffled 2.20, Validation 2.20.

### Paired comparison (exact McNemar test)

| Set | Comparison | Only ours right | Only theirs right | p |
|---|---|---|---|---|
| RAMDocs | Ours, final (+ entity verification) vs Plain RAG | 115 | 47 | 9.2e-08 |
| RAMDocs | Ours, final (+ entity verification) vs MADAM-RAG | 111 | 50 | 1.7e-06 |
| RAMDocs | Ours, final (+ entity verification) vs Ours, first version | 7 | 1 | 0.07 |
| RAMDocs, shuffled | Ours, final (+ entity verification) vs Plain RAG | 100 | 35 | 1.9e-08 |
| RAMDocs, shuffled | Ours, final (+ entity verification) vs MADAM-RAG | 105 | 48 | 4.7e-06 |
| RAMDocs, shuffled | Ours, final (+ entity verification) vs Ours, first version | 17 | 3 | 0.0026 |
| Validation | Ours, final (+ entity verification) vs Plain RAG | 53 | 7 | 7.7e-10 |
| Validation | Ours, final (+ entity verification) vs MADAM-RAG | 51 | 14 | 4.5e-06 |
| Validation | Ours, final (+ entity verification) vs Ours, first version | 13 | 1 | 0.0018 |
| Dev (tuning) | Ours, final (+ entity verification) vs Plain RAG | 63 | 7 | 2.3e-12 |
| Dev (tuning) | Ours, final (+ entity verification) vs Ours, first version | 19 | 1 | 4e-05 |

### Exact match by misinformation documents per question (%, questions)

| Set | Method | None | One | Two or more |
|---|---|---|---|---|
| RAMDocs, shuffled | Plain RAG | 31.9 (257) | 17.2 (180) | 22.2 (63) |
| RAMDocs, shuffled | MADAM-RAG | 33.1 (257) | 19.4 (180) | 23.8 (63) |
| RAMDocs, shuffled | Ours, first version | 47.5 (257) | 24.4 (180) | 19.0 (63) |
| RAMDocs, shuffled | Ours, final (+ entity verification) | 48.6 (257) | 28.3 (180) | 25.4 (63) |
| Validation | Plain RAG | 45.6 (103) | 18.7 (75) | 13.6 (22) |
| Validation | MADAM-RAG | 44.7 (103) | 26.7 (75) | 31.8 (22) |
| Validation | Ours, first version | 72.8 (103) | 25.3 (75) | 18.2 (22) |
| Validation | Ours, final (+ entity verification) | 72.8 (103) | 38.7 (75) | 27.3 (22) |
| Dev (tuning) | Plain RAG | 39.8 (103) | 18.2 (77) | 0.0 (20) |
| Dev (tuning) | Ours, first version | 67.0 (103) | 29.9 (77) | 5.0 (20) |
| Dev (tuning) | Ours, final (+ entity verification) | 67.0 (103) | 49.4 (77) | 20.0 (20) |

### RAMDocs document order: type of the first / last document

| Order | Correct | Misinformation | Noise |
|---|---|---|---|
| original | 476 / 166 | 0 / 21 | 24 / 313 |
| shuffled | 363 / 341 | 46 / 52 | 91 / 107 |

In the original order no question starts with a misinformation document.

### RAMDocs: original order vs shuffled (exact match %)

| Method | Original | Shuffled |
|---|---|---|
| Plain RAG | 26.4 ± 3.9 | 25.4 ± 3.8 |
| MADAM-RAG | 27.8 ± 3.9 | 27.0 ± 3.9 |
| Ours, first version | 38.8 ± 4.3 | 35.6 ± 4.2 |
| Ours, final (+ entity verification) | 40.0 ± 4.3 | 38.4 ± 4.3 |

### AmbigDocs (first 500 test questions)

| Method | EAR | Answer recall | Entity recall | Complete % | Partial % | Ambiguous % | Merged % | No answer % | Words | EAR higher / lower than the prompt |
|---|---|---|---|---|---|---|---|---|---|---|
| The paper's prompt | 0.493 ± 0.027 | 0.575 | 0.623 | 35.6 | 43.0 | 6.6 | 13.6 | 1.2 | 65 |  |
| Ours, first version | 0.648 ± 0.027 | 0.733 | 0.797 | 56.0 | 23.2 | 1.4 | 16.8 | 2.6 | 70 | 286 / 125, p = 1.3e-15 |
| Ours, first version, rejected answers removed | 0.647 ± 0.027 | 0.732 | 0.795 | 55.8 | 23.4 | 1.4 | 16.8 | 2.6 | 70 | 285 / 125, p = 1.8e-15 |
| Ours, final (+ entity verification) | 0.638 ± 0.027 | 0.732 | 0.783 | 54.4 | 23.0 | 1.4 | 18.4 | 2.8 | 70 | 277 / 132, p = 6.2e-13 |
| Ours, final (+ entity verification), rejected answers removed | 0.637 ± 0.027 | 0.731 | 0.781 | 54.2 | 23.2 | 1.4 | 18.4 | 2.8 | 70 | 276 / 132, p = 8.4e-13 |

Paper (gold-document setting): GPT-4 EAR 0.473. The measures count words anywhere in the output, so longer outputs can only gain; output length is given. The pipeline's explanation also names answers it rejected ("Outweighed: ..."); the rows marked "rejected answers removed" score its output without them. Last column: questions where the method's EAR is higher or lower than the paper's prompt's, with an exact two-sided sign test (ties left out).

### CONFLICTS: conflict-type accuracy (%)

| Method | Overall | no conflict | complementary | opinions | outdated | misinformation | Only this / only the prompt right |
|---|---|---|---|---|---|---|---|
| Reference: always "no conflict" | 35.2 ± 4.4 | 100 | 0 | 0 | 0 | 0 |  |
| The paper's typing prompt | 50.9 ± 4.6 | 82 | 27 | 50 | 21 | 0 |  |
| Ours, first version | 32.8 ± 4.3 | 20 | 71 | 9 | 40 | 20 | 78 / 161, p = 8.5e-08 |
| Ours, final (+ entity verification) | 33.0 ± 4.3 | 20 | 66 | 10 | 48 | 20 | 83 / 165, p = 2.1e-07 |

Paper, Table 4 (prompted): Qwen2.5-72B 53.1, GPT-4o 59.2, Gemini 2.5 Flash 65.3. Questions per kind: no conflict 161, complementary 115, opinions 115, outdated 62, misinformation 5. The reference row always answers the most frequent kind. Last column: questions only this method or only the paper's prompt gets right, with an exact McNemar test.

### Ablations on the validation set (exact match %)

| Configuration | Exact match | Change | p | Calls |
|---|---|---|---|---|
| Full pipeline | 55.0 ± 6.9 |  |  | 8.8 |
| without map | 49.0 ± 6.9 | -6.0 | 0.043 | 9.0 |
| without labels | 52.0 ± 6.9 | -3.0 | 0.18 | 8.4 |
| without adjudicate | 55.0 ± 6.9 | +0.0 | 1 | 8.6 |
| without explain | 54.5 ± 6.9 | -0.5 | 1 | 8.4 |
| without verify | 55.0 ± 6.9 | +0.0 | 1 | 8.8 |
| entity verification off | 49.0 ± 6.9 | -6.0 | 0.0018 | 6.6 |

Each row switches one step off (see pipeline.ABLATIONS); p: exact McNemar test against the full pipeline.

### Entity verification

| Set | Entity pairs checked | Joined | Questions with a join | Unreadable replies |
|---|---|---|---|---|
| RAMDocs | 1083 | 70 | 57 | 6 |
| RAMDocs, shuffled | 1093 | 79 | 63 | 10 |
| Validation | 329 | 34 | 30 | 0 |
| Dev (tuning) | 348 | 37 | 32 | 2 |
| AmbigDocs | 962 | 76 | 63 | 4 |
| CONFLICTS | 946 | 197 | 115 | 13 |

