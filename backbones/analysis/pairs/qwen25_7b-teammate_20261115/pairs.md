# qwen25_7b: our pipeline vs Xiaoyi's baselines, paired

## evidence_map

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 112 (22.4%) | 165 (33.0%) | 97 | 44 | 9.48e-06 |
| Plain RAG | RAMDocs | 500 | 141 (28.2%) | 73 (14.6%) | 22 | 90 | 5.97e-11 |
| Plain RAG | RGB | 100 | 41 (41.0%) | 48 (48.0%) | 26 | 19 | 0.371 |
| MADAM-RAG | ConflictBank-500 | 500 | 112 (22.4%) | 126 (25.2%) | 70 | 56 | 0.247 |
| MADAM-RAG | RAMDocs | 500 | 141 (28.2%) | 99 (19.8%) | 39 | 81 | 0.000158 |
| MADAM-RAG | RGB | 100 | 41 (41.0%) | 75 (75.0%) | 38 | 4 | 5.65e-08 |
| Self-reflection | ConflictBank-500 | 500 | 112 (22.4%) | 142 (28.4%) | 85 | 55 | 0.014 |
| Self-reflection | RAMDocs | 500 | 141 (28.2%) | 79 (15.8%) | 28 | 90 | 8.91e-09 |
| Self-reflection | RGB | 100 | 41 (41.0%) | 65 (65.0%) | 35 | 11 | 0.000536 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 112 (22.4%) | 115 (23.0%) | 60 | 57 | 0.853 |
| Astute RAG (structured) | RAMDocs | 500 | 141 (28.2%) | 90 (18.0%) | 42 | 93 | 1.35e-05 |
| Astute RAG (structured) | RGB | 100 | 41 (41.0%) | 69 (69.0%) | 36 | 8 | 2.54e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 112 (22.4%) | 288 (57.6%) | 212 | 36 | 1.57e-31 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 141 (28.2%) | 60 (12.0%) | 22 | 103 | 1e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 41 (41.0%) | 65 (65.0%) | 39 | 15 | 0.0015 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 112 (22.4%) | 203 (40.6%) | 134 | 43 | 4.43e-12 |
| TrustRAG (adapted) | RAMDocs | 500 | 141 (28.2%) | 36 (7.2%) | 11 | 116 | 2.88e-23 |
| TrustRAG (adapted) | RGB | 100 | 41 (41.0%) | 51 (51.0%) | 27 | 17 | 0.174 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 112 (22.4%) | 145 (29.0%) | 107 | 74 | 0.0171 |
| RobustRAG (keyword) | RAMDocs | 500 | 141 (28.2%) | 49 (9.8%) | 21 | 113 | 1.96e-16 |
| RobustRAG (keyword) | RGB | 100 | 41 (41.0%) | 64 (64.0%) | 34 | 11 | 0.000824 |
| TruthfulRAG (label-free) | ConflictBank-500 | 500 | 112 (22.4%) | 210 (42.0%) | 151 | 53 | 4.26e-12 |
| TruthfulRAG (label-free) | RAMDocs | 500 | 141 (28.2%) | 63 (12.6%) | 25 | 103 | 1.93e-12 |
| TruthfulRAG (label-free) | RGB | 100 | 41 (41.0%) | 66 (66.0%) | 40 | 15 | 0.00102 |

## evidence_map_memory

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 112 (22.4%) | 165 (33.0%) | 98 | 45 | 1.1e-05 |
| Plain RAG | RAMDocs | 500 | 141 (28.2%) | 73 (14.6%) | 22 | 90 | 5.97e-11 |
| Plain RAG | RGB | 100 | 41 (41.0%) | 48 (48.0%) | 26 | 19 | 0.371 |
| MADAM-RAG | ConflictBank-500 | 500 | 112 (22.4%) | 126 (25.2%) | 70 | 56 | 0.247 |
| MADAM-RAG | RAMDocs | 500 | 141 (28.2%) | 99 (19.8%) | 39 | 81 | 0.000158 |
| MADAM-RAG | RGB | 100 | 41 (41.0%) | 75 (75.0%) | 38 | 4 | 5.65e-08 |
| Self-reflection | ConflictBank-500 | 500 | 112 (22.4%) | 142 (28.4%) | 85 | 55 | 0.014 |
| Self-reflection | RAMDocs | 500 | 141 (28.2%) | 79 (15.8%) | 28 | 90 | 8.91e-09 |
| Self-reflection | RGB | 100 | 41 (41.0%) | 65 (65.0%) | 35 | 11 | 0.000536 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 112 (22.4%) | 115 (23.0%) | 61 | 58 | 0.855 |
| Astute RAG (structured) | RAMDocs | 500 | 141 (28.2%) | 90 (18.0%) | 42 | 93 | 1.35e-05 |
| Astute RAG (structured) | RGB | 100 | 41 (41.0%) | 69 (69.0%) | 36 | 8 | 2.54e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 112 (22.4%) | 288 (57.6%) | 212 | 36 | 1.57e-31 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 141 (28.2%) | 60 (12.0%) | 22 | 103 | 1e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 41 (41.0%) | 65 (65.0%) | 39 | 15 | 0.0015 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 112 (22.4%) | 203 (40.6%) | 134 | 43 | 4.43e-12 |
| TrustRAG (adapted) | RAMDocs | 500 | 141 (28.2%) | 36 (7.2%) | 11 | 116 | 2.88e-23 |
| TrustRAG (adapted) | RGB | 100 | 41 (41.0%) | 51 (51.0%) | 27 | 17 | 0.174 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 112 (22.4%) | 145 (29.0%) | 106 | 73 | 0.0165 |
| RobustRAG (keyword) | RAMDocs | 500 | 141 (28.2%) | 49 (9.8%) | 21 | 113 | 1.96e-16 |
| RobustRAG (keyword) | RGB | 100 | 41 (41.0%) | 64 (64.0%) | 34 | 11 | 0.000824 |
| TruthfulRAG (label-free) | ConflictBank-500 | 500 | 112 (22.4%) | 210 (42.0%) | 150 | 52 | 3.28e-12 |
| TruthfulRAG (label-free) | RAMDocs | 500 | 141 (28.2%) | 63 (12.6%) | 25 | 103 | 1.93e-12 |
| TruthfulRAG (label-free) | RGB | 100 | 41 (41.0%) | 66 (66.0%) | 40 | 15 | 0.00102 |

Answer match (answer_boundary_v2) on the same questions; Baseline only: the baseline right and ours wrong; Ours only: the reverse. Exact two-sided McNemar p on those two counts, uncorrected: 48 tests here, Bonferroni threshold 0.05/48 = 0.00104. Failed answers per side are in pairs.csv.

- Ours: `/mnt/disk12/user/mtopiwal/projects/cse576-backbones/analysis/qwen25_7b-teammate_20261115/per_question.csv`.
- Baselines: the supplement's copy, as its manifest.json pins it, rescored to the 75-row table's counts with no mismatch.
- Revision not checked: no run manifest behind our rows; hers is a09a35458c702b33eeacc393d103063234e8bc28.
- Served: ours not recorded beside these rows; baselines in historical runs (each record's source), not recorded here.
