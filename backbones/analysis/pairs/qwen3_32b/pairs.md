# qwen3_32b: our pipeline vs Xiaoyi's baselines, paired

## evidence_map

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 127 (25.4%) | 131 (26.2%) | 63 | 59 | 0.786 |
| Plain RAG | RAMDocs | 500 | 174 (34.8%) | 127 (25.4%) | 41 | 88 | 4.27e-05 |
| Plain RAG | RGB | 100 | 44 (44.0%) | 79 (79.0%) | 41 | 6 | 1.77e-07 |
| MADAM-RAG | ConflictBank-500 | 500 | 127 (25.4%) | 109 (21.8%) | 56 | 74 | 0.136 |
| MADAM-RAG | RAMDocs | 500 | 174 (34.8%) | 166 (33.2%) | 68 | 76 | 0.56 |
| MADAM-RAG | RGB | 100 | 44 (44.0%) | 87 (87.0%) | 46 | 3 | 6.98e-11 |
| Self-reflection | ConflictBank-500 | 500 | 127 (25.4%) | 93 (18.6%) | 59 | 93 | 0.00723 |
| Self-reflection | RAMDocs | 500 | 174 (34.8%) | 140 (28.0%) | 62 | 96 | 0.00845 |
| Self-reflection | RGB | 100 | 44 (44.0%) | 73 (73.0%) | 36 | 7 | 8.96e-06 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 127 (25.4%) | 120 (24.0%) | 60 | 67 | 0.595 |
| Astute RAG (structured) | RAMDocs | 500 | 174 (34.8%) | 170 (34.0%) | 73 | 77 | 0.807 |
| Astute RAG (structured) | RGB | 100 | 44 (44.0%) | 76 (76.0%) | 42 | 10 | 9.06e-06 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 127 (25.4%) | 192 (38.4%) | 116 | 51 | 5.33e-07 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 174 (34.8%) | 88 (17.6%) | 29 | 115 | 2.55e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 44 (44.0%) | 73 (73.0%) | 37 | 8 | 1.54e-05 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 127 (25.4%) | 139 (27.8%) | 89 | 77 | 0.393 |
| TrustRAG (adapted) | RAMDocs | 500 | 174 (34.8%) | 49 (9.8%) | 23 | 148 | 1.48e-23 |
| TrustRAG (adapted) | RGB | 100 | 44 (44.0%) | 73 (73.0%) | 44 | 15 | 0.000204 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 127 (25.4%) | 144 (28.8%) | 96 | 79 | 0.226 |
| RobustRAG (keyword) | RAMDocs | 500 | 174 (34.8%) | 57 (11.4%) | 17 | 134 | 9.74e-24 |
| RobustRAG (keyword) | RGB | 100 | 44 (44.0%) | 63 (63.0%) | 33 | 14 | 0.00794 |

## evidence_map_memory

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 127 (25.4%) | 131 (26.2%) | 63 | 59 | 0.786 |
| Plain RAG | RAMDocs | 500 | 173 (34.6%) | 127 (25.4%) | 41 | 87 | 5.88e-05 |
| Plain RAG | RGB | 100 | 46 (46.0%) | 79 (79.0%) | 39 | 6 | 5.42e-07 |
| MADAM-RAG | ConflictBank-500 | 500 | 127 (25.4%) | 109 (21.8%) | 56 | 74 | 0.136 |
| MADAM-RAG | RAMDocs | 500 | 173 (34.6%) | 166 (33.2%) | 69 | 76 | 0.618 |
| MADAM-RAG | RGB | 100 | 46 (46.0%) | 87 (87.0%) | 44 | 3 | 2.46e-10 |
| Self-reflection | ConflictBank-500 | 500 | 127 (25.4%) | 93 (18.6%) | 59 | 93 | 0.00723 |
| Self-reflection | RAMDocs | 500 | 173 (34.6%) | 140 (28.0%) | 63 | 96 | 0.0109 |
| Self-reflection | RGB | 100 | 46 (46.0%) | 73 (73.0%) | 35 | 8 | 4.19e-05 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 127 (25.4%) | 120 (24.0%) | 60 | 67 | 0.595 |
| Astute RAG (structured) | RAMDocs | 500 | 173 (34.6%) | 170 (34.0%) | 73 | 76 | 0.87 |
| Astute RAG (structured) | RGB | 100 | 46 (46.0%) | 76 (76.0%) | 40 | 10 | 2.39e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 127 (25.4%) | 192 (38.4%) | 116 | 51 | 5.33e-07 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 173 (34.6%) | 88 (17.6%) | 29 | 114 | 4.09e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 46 (46.0%) | 73 (73.0%) | 36 | 9 | 6.57e-05 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 127 (25.4%) | 139 (27.8%) | 89 | 77 | 0.393 |
| TrustRAG (adapted) | RAMDocs | 500 | 173 (34.6%) | 49 (9.8%) | 23 | 147 | 2.57e-23 |
| TrustRAG (adapted) | RGB | 100 | 46 (46.0%) | 73 (73.0%) | 43 | 16 | 0.000584 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 127 (25.4%) | 144 (28.8%) | 96 | 79 | 0.226 |
| RobustRAG (keyword) | RAMDocs | 500 | 173 (34.6%) | 57 (11.4%) | 18 | 134 | 4.15e-23 |
| RobustRAG (keyword) | RGB | 100 | 46 (46.0%) | 63 (63.0%) | 32 | 15 | 0.0186 |

Answer match (answer_boundary_v2) on the same questions; Baseline only: the baseline right and ours wrong; Ours only: the reverse. Exact two-sided McNemar p on those two counts, uncorrected: 42 tests here, Bonferroni threshold 0.05/42 = 0.00119. Failed answers per side are in pairs.csv.

- Ours: `/mnt/disk12/user/mtopiwal/projects/cse576-backbones/analysis/pipeline-qwen3_32b/per_question.csv`.
- Baselines: her external-matrix records, each method under its exact-replay audit with every file it hashed unchanged, rescored to her per_question_engine.csv with no mismatch.
- Not paired: truthfulrag_label_free (no records; her status needs_review). Her statuses are from Model_Method_Matrix.csv.
- Revision 0499c3ac83fdef8810b907a23894ba91e95eddd8 on both sides.
- Served: ours vLLM 0.32.0 on beast, max-num-seqs 8; baselines vLLM 0.17.1 on wolf, max-num-seqs 8.
