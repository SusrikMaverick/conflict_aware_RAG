# qwen35_35b: our pipeline vs Xiaoyi's baselines, paired

## evidence_map

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 118 (23.6%) | 116 (23.2%) | 59 | 61 | 0.927 |
| Plain RAG | RAMDocs | 500 | 213 (42.6%) | 169 (33.8%) | 51 | 95 | 0.000339 |
| Plain RAG | RGB | 100 | 55 (55.0%) | 77 (77.0%) | 29 | 7 | 0.000313 |
| MADAM-RAG | ConflictBank-500 | 500 | 118 (23.6%) | 106 (21.2%) | 47 | 59 | 0.285 |
| MADAM-RAG | RAMDocs | 500 | 213 (42.6%) | 163 (32.6%) | 51 | 101 | 6.13e-05 |
| MADAM-RAG | RGB | 100 | 55 (55.0%) | 63 (63.0%) | 26 | 18 | 0.291 |
| Self-reflection | ConflictBank-500 | 500 | 118 (23.6%) | 111 (22.2%) | 55 | 62 | 0.579 |
| Self-reflection | RAMDocs | 500 | 213 (42.6%) | 170 (34.0%) | 55 | 98 | 0.000637 |
| Self-reflection | RGB | 100 | 55 (55.0%) | 70 (70.0%) | 27 | 12 | 0.0237 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 118 (23.6%) | 99 (19.8%) | 56 | 75 | 0.115 |
| Astute RAG (structured) | RAMDocs | 500 | 213 (42.6%) | 196 (39.2%) | 81 | 98 | 0.232 |
| Astute RAG (structured) | RGB | 100 | 55 (55.0%) | 82 (82.0%) | 34 | 7 | 2.53e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 118 (23.6%) | 197 (39.4%) | 125 | 46 | 1.25e-09 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 213 (42.6%) | 116 (23.2%) | 36 | 133 | 2.81e-14 |
| FaithfulRAG (adapted) | RGB | 100 | 55 (55.0%) | 86 (86.0%) | 35 | 4 | 3.35e-07 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 118 (23.6%) | 81 (16.2%) | 51 | 88 | 0.00215 |
| TrustRAG (adapted) | RAMDocs | 500 | 213 (42.6%) | 69 (13.8%) | 28 | 172 | 1.8e-26 |
| TrustRAG (adapted) | RGB | 100 | 55 (55.0%) | 77 (77.0%) | 32 | 10 | 0.000941 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 118 (23.6%) | 149 (29.8%) | 99 | 68 | 0.02 |
| RobustRAG (keyword) | RAMDocs | 500 | 213 (42.6%) | 62 (12.4%) | 19 | 170 | 1.65e-31 |
| RobustRAG (keyword) | RGB | 100 | 55 (55.0%) | 74 (74.0%) | 29 | 10 | 0.00338 |

## evidence_map_memory

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 117 (23.4%) | 116 (23.2%) | 59 | 60 | 1 |
| Plain RAG | RAMDocs | 500 | 211 (42.2%) | 169 (33.8%) | 51 | 93 | 0.000585 |
| Plain RAG | RGB | 100 | 55 (55.0%) | 77 (77.0%) | 30 | 8 | 0.000472 |
| MADAM-RAG | ConflictBank-500 | 500 | 117 (23.4%) | 106 (21.2%) | 47 | 58 | 0.329 |
| MADAM-RAG | RAMDocs | 500 | 211 (42.2%) | 163 (32.6%) | 51 | 99 | 0.00011 |
| MADAM-RAG | RGB | 100 | 55 (55.0%) | 63 (63.0%) | 26 | 18 | 0.291 |
| Self-reflection | ConflictBank-500 | 500 | 117 (23.4%) | 111 (22.2%) | 56 | 62 | 0.645 |
| Self-reflection | RAMDocs | 500 | 211 (42.2%) | 170 (34.0%) | 55 | 96 | 0.00106 |
| Self-reflection | RGB | 100 | 55 (55.0%) | 70 (70.0%) | 28 | 13 | 0.0275 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 117 (23.4%) | 99 (19.8%) | 56 | 74 | 0.136 |
| Astute RAG (structured) | RAMDocs | 500 | 211 (42.2%) | 196 (39.2%) | 81 | 96 | 0.293 |
| Astute RAG (structured) | RGB | 100 | 55 (55.0%) | 82 (82.0%) | 34 | 7 | 2.53e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 117 (23.4%) | 197 (39.4%) | 127 | 47 | 1.08e-09 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 211 (42.2%) | 116 (23.2%) | 37 | 132 | 1.02e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 55 (55.0%) | 86 (86.0%) | 35 | 4 | 3.35e-07 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 117 (23.4%) | 81 (16.2%) | 51 | 87 | 0.00275 |
| TrustRAG (adapted) | RAMDocs | 500 | 211 (42.2%) | 69 (13.8%) | 28 | 170 | 5.32e-26 |
| TrustRAG (adapted) | RGB | 100 | 55 (55.0%) | 77 (77.0%) | 32 | 10 | 0.000941 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 117 (23.4%) | 149 (29.8%) | 100 | 68 | 0.0165 |
| RobustRAG (keyword) | RAMDocs | 500 | 211 (42.2%) | 62 (12.4%) | 20 | 169 | 1.42e-30 |
| RobustRAG (keyword) | RGB | 100 | 55 (55.0%) | 74 (74.0%) | 29 | 10 | 0.00338 |

Answer match (answer_boundary_v2) on the same questions; Baseline only: the baseline right and ours wrong; Ours only: the reverse. Exact two-sided McNemar p on those two counts, uncorrected: 42 tests here, Bonferroni threshold 0.05/42 = 0.00119. Failed answers per side are in pairs.csv.

- Ours: `/mnt/disk12/user/mtopiwal/projects/cse576-backbones/analysis/pipeline-qwen35_35b/per_question.csv`.
- Baselines: her external-matrix records, each method under its exact-replay audit with every file it hashed unchanged, rescored to her per_question_engine.csv with no mismatch.
- Not paired: truthfulrag_label_free (no records; her status Queued). Her statuses are from Model_Method_Matrix.csv.
- Revision 3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b on both sides.
- Served: ours vLLM 0.32.0 on beast, max-num-seqs 8; baselines vLLM 0.17.1 on wolf, max-num-seqs 8.
