# qwen25_7b: our pipeline vs Xiaoyi's baselines, paired

## evidence_map

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 115 (23.0%) | 165 (33.0%) | 99 | 49 | 4.83e-05 |
| Plain RAG | RAMDocs | 500 | 141 (28.2%) | 73 (14.6%) | 24 | 92 | 1.42e-10 |
| Plain RAG | RGB | 100 | 39 (39.0%) | 48 (48.0%) | 27 | 18 | 0.233 |
| MADAM-RAG | ConflictBank-500 | 500 | 115 (23.0%) | 126 (25.2%) | 67 | 56 | 0.367 |
| MADAM-RAG | RAMDocs | 500 | 141 (28.2%) | 99 (19.8%) | 41 | 83 | 0.000204 |
| MADAM-RAG | RGB | 100 | 39 (39.0%) | 75 (75.0%) | 41 | 5 | 4.41e-08 |
| Self-reflection | ConflictBank-500 | 500 | 115 (23.0%) | 142 (28.4%) | 86 | 59 | 0.0305 |
| Self-reflection | RAMDocs | 500 | 141 (28.2%) | 79 (15.8%) | 31 | 93 | 2.2e-08 |
| Self-reflection | RGB | 100 | 39 (39.0%) | 65 (65.0%) | 36 | 10 | 0.000156 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 115 (23.0%) | 115 (23.0%) | 56 | 56 | 1 |
| Astute RAG (structured) | RAMDocs | 500 | 141 (28.2%) | 90 (18.0%) | 46 | 97 | 2.41e-05 |
| Astute RAG (structured) | RGB | 100 | 39 (39.0%) | 69 (69.0%) | 39 | 9 | 1.52e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 115 (23.0%) | 288 (57.6%) | 210 | 37 | 1.54e-30 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 141 (28.2%) | 60 (12.0%) | 23 | 104 | 1.7e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 39 (39.0%) | 65 (65.0%) | 40 | 14 | 0.000535 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 115 (23.0%) | 203 (40.6%) | 135 | 47 | 4.71e-11 |
| TrustRAG (adapted) | RAMDocs | 500 | 141 (28.2%) | 36 (7.2%) | 12 | 117 | 8.55e-23 |
| TrustRAG (adapted) | RGB | 100 | 39 (39.0%) | 51 (51.0%) | 30 | 18 | 0.111 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 115 (23.0%) | 145 (29.0%) | 107 | 77 | 0.0322 |
| RobustRAG (keyword) | RAMDocs | 500 | 141 (28.2%) | 49 (9.8%) | 23 | 115 | 6.53e-16 |
| RobustRAG (keyword) | RGB | 100 | 39 (39.0%) | 64 (64.0%) | 37 | 12 | 0.00047 |
| TruthfulRAG (label-free) | ConflictBank-500 | 500 | 115 (23.0%) | 210 (42.0%) | 147 | 52 | 1.08e-11 |
| TruthfulRAG (label-free) | RAMDocs | 500 | 141 (28.2%) | 63 (12.6%) | 25 | 103 | 1.93e-12 |
| TruthfulRAG (label-free) | RGB | 100 | 39 (39.0%) | 66 (66.0%) | 43 | 16 | 0.000584 |

## evidence_map_memory

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 112 (22.4%) | 165 (33.0%) | 101 | 48 | 1.69e-05 |
| Plain RAG | RAMDocs | 500 | 142 (28.4%) | 73 (14.6%) | 24 | 93 | 8.89e-11 |
| Plain RAG | RGB | 100 | 39 (39.0%) | 48 (48.0%) | 27 | 18 | 0.233 |
| MADAM-RAG | ConflictBank-500 | 500 | 112 (22.4%) | 126 (25.2%) | 67 | 53 | 0.235 |
| MADAM-RAG | RAMDocs | 500 | 142 (28.4%) | 99 (19.8%) | 41 | 84 | 0.00015 |
| MADAM-RAG | RGB | 100 | 39 (39.0%) | 75 (75.0%) | 41 | 5 | 4.41e-08 |
| Self-reflection | ConflictBank-500 | 500 | 112 (22.4%) | 142 (28.4%) | 86 | 56 | 0.0147 |
| Self-reflection | RAMDocs | 500 | 142 (28.4%) | 79 (15.8%) | 30 | 93 | 1.08e-08 |
| Self-reflection | RGB | 100 | 39 (39.0%) | 65 (65.0%) | 36 | 10 | 0.000156 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 112 (22.4%) | 115 (23.0%) | 59 | 56 | 0.852 |
| Astute RAG (structured) | RAMDocs | 500 | 142 (28.4%) | 90 (18.0%) | 45 | 97 | 1.52e-05 |
| Astute RAG (structured) | RGB | 100 | 39 (39.0%) | 69 (69.0%) | 39 | 9 | 1.52e-05 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 112 (22.4%) | 288 (57.6%) | 212 | 36 | 1.57e-31 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 142 (28.4%) | 60 (12.0%) | 23 | 105 | 1.03e-13 |
| FaithfulRAG (adapted) | RGB | 100 | 39 (39.0%) | 65 (65.0%) | 40 | 14 | 0.000535 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 112 (22.4%) | 203 (40.6%) | 136 | 45 | 8.02e-12 |
| TrustRAG (adapted) | RAMDocs | 500 | 142 (28.4%) | 36 (7.2%) | 12 | 118 | 4.7e-23 |
| TrustRAG (adapted) | RGB | 100 | 39 (39.0%) | 51 (51.0%) | 30 | 18 | 0.111 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 112 (22.4%) | 145 (29.0%) | 108 | 75 | 0.0178 |
| RobustRAG (keyword) | RAMDocs | 500 | 142 (28.4%) | 49 (9.8%) | 22 | 115 | 2.15e-16 |
| RobustRAG (keyword) | RGB | 100 | 39 (39.0%) | 64 (64.0%) | 37 | 12 | 0.00047 |
| TruthfulRAG (label-free) | ConflictBank-500 | 500 | 112 (22.4%) | 210 (42.0%) | 149 | 51 | 2.5e-12 |
| TruthfulRAG (label-free) | RAMDocs | 500 | 142 (28.4%) | 63 (12.6%) | 25 | 104 | 1.2e-12 |
| TruthfulRAG (label-free) | RGB | 100 | 39 (39.0%) | 66 (66.0%) | 43 | 16 | 0.000584 |

Answer match (answer_boundary_v2) on the same questions; Baseline only: the baseline right and ours wrong; Ours only: the reverse. Exact two-sided McNemar p on those two counts, uncorrected: 48 tests here, Bonferroni threshold 0.05/48 = 0.00104. Failed answers per side are in pairs.csv.

- Ours: `/mnt/disk12/user/mtopiwal/projects/cse576-backbones/analysis/pipeline-qwen25_7b/per_question.csv`.
- Baselines: the supplement's copy, as its manifest.json pins it, rescored to the 75-row table's counts with no mismatch.
- Revision a09a35458c702b33eeacc393d103063234e8bc28 on both sides.
- Served: ours vLLM 0.32.0 on beast, max-num-seqs 1; baselines in historical runs (each record's source), not recorded here.
