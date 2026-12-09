# exaone_8b: our pipeline vs Xiaoyi's baselines, paired

## evidence_map

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 125 (25.0%) | 179 (35.8%) | 122 | 68 | 0.000109 |
| Plain RAG | RAMDocs | 500 | 136 (27.2%) | 56 (11.2%) | 24 | 104 | 4.58e-13 |
| Plain RAG | RGB | 100 | 24 (24.0%) | 52 (52.0%) | 34 | 6 | 8.36e-06 |
| MADAM-RAG | ConflictBank-500 | 500 | 125 (25.0%) | 140 (28.0%) | 98 | 83 | 0.298 |
| MADAM-RAG | RAMDocs | 500 | 136 (27.2%) | 50 (10.0%) | 25 | 111 | 3.94e-14 |
| MADAM-RAG | RGB | 100 | 24 (24.0%) | 54 (54.0%) | 35 | 5 | 1.38e-06 |
| Self-reflection | ConflictBank-500 | 500 | 125 (25.0%) | 116 (23.2%) | 83 | 92 | 0.545 |
| Self-reflection | RAMDocs | 500 | 136 (27.2%) | 46 (9.2%) | 23 | 113 | 1.82e-15 |
| Self-reflection | RGB | 100 | 24 (24.0%) | 54 (54.0%) | 37 | 7 | 5.3e-06 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 125 (25.0%) | 138 (27.6%) | 92 | 79 | 0.359 |
| Astute RAG (structured) | RAMDocs | 500 | 136 (27.2%) | 62 (12.4%) | 32 | 106 | 1.87e-10 |
| Astute RAG (structured) | RGB | 100 | 24 (24.0%) | 46 (46.0%) | 32 | 10 | 0.000941 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 125 (25.0%) | 280 (56.0%) | 192 | 37 | 1.98e-26 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 136 (27.2%) | 60 (12.0%) | 24 | 100 | 3.19e-12 |
| FaithfulRAG (adapted) | RGB | 100 | 24 (24.0%) | 54 (54.0%) | 34 | 4 | 6.04e-07 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 125 (25.0%) | 163 (32.6%) | 110 | 72 | 0.00594 |
| TrustRAG (adapted) | RAMDocs | 500 | 136 (27.2%) | 40 (8.0%) | 19 | 115 | 6.14e-18 |
| TrustRAG (adapted) | RGB | 100 | 24 (24.0%) | 36 (36.0%) | 23 | 11 | 0.0576 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 125 (25.0%) | 67 (13.4%) | 47 | 105 | 2.9e-06 |
| RobustRAG (keyword) | RAMDocs | 500 | 136 (27.2%) | 39 (7.8%) | 20 | 117 | 7.16e-18 |
| RobustRAG (keyword) | RGB | 100 | 24 (24.0%) | 40 (40.0%) | 29 | 13 | 0.0195 |
| TruthfulRAG (label-free) | ConflictBank-500 | 500 | 125 (25.0%) | 232 (46.4%) | 163 | 56 | 2.61e-13 |
| TruthfulRAG (label-free) | RAMDocs | 500 | 136 (27.2%) | 57 (11.4%) | 28 | 107 | 4.44e-12 |
| TruthfulRAG (label-free) | RGB | 100 | 24 (24.0%) | 64 (64.0%) | 44 | 4 | 1.51e-09 |

## evidence_map_memory

| Baseline | Dataset | n | Ours answer match | Baseline answer match | Baseline only | Ours only | McNemar p |
|---|---|---|---|---|---|---|---|
| Plain RAG | ConflictBank-500 | 500 | 125 (25.0%) | 179 (35.8%) | 122 | 68 | 0.000109 |
| Plain RAG | RAMDocs | 500 | 136 (27.2%) | 56 (11.2%) | 24 | 104 | 4.58e-13 |
| Plain RAG | RGB | 100 | 24 (24.0%) | 52 (52.0%) | 34 | 6 | 8.36e-06 |
| MADAM-RAG | ConflictBank-500 | 500 | 125 (25.0%) | 140 (28.0%) | 98 | 83 | 0.298 |
| MADAM-RAG | RAMDocs | 500 | 136 (27.2%) | 50 (10.0%) | 25 | 111 | 3.94e-14 |
| MADAM-RAG | RGB | 100 | 24 (24.0%) | 54 (54.0%) | 35 | 5 | 1.38e-06 |
| Self-reflection | ConflictBank-500 | 500 | 125 (25.0%) | 116 (23.2%) | 82 | 91 | 0.543 |
| Self-reflection | RAMDocs | 500 | 136 (27.2%) | 46 (9.2%) | 23 | 113 | 1.82e-15 |
| Self-reflection | RGB | 100 | 24 (24.0%) | 54 (54.0%) | 37 | 7 | 5.3e-06 |
| Astute RAG (structured) | ConflictBank-500 | 500 | 125 (25.0%) | 138 (27.6%) | 92 | 79 | 0.359 |
| Astute RAG (structured) | RAMDocs | 500 | 136 (27.2%) | 62 (12.4%) | 32 | 106 | 1.87e-10 |
| Astute RAG (structured) | RGB | 100 | 24 (24.0%) | 46 (46.0%) | 32 | 10 | 0.000941 |
| FaithfulRAG (adapted) | ConflictBank-500 | 500 | 125 (25.0%) | 280 (56.0%) | 192 | 37 | 1.98e-26 |
| FaithfulRAG (adapted) | RAMDocs | 500 | 136 (27.2%) | 60 (12.0%) | 24 | 100 | 3.19e-12 |
| FaithfulRAG (adapted) | RGB | 100 | 24 (24.0%) | 54 (54.0%) | 34 | 4 | 6.04e-07 |
| TrustRAG (adapted) | ConflictBank-500 | 500 | 125 (25.0%) | 163 (32.6%) | 109 | 71 | 0.00567 |
| TrustRAG (adapted) | RAMDocs | 500 | 136 (27.2%) | 40 (8.0%) | 19 | 115 | 6.14e-18 |
| TrustRAG (adapted) | RGB | 100 | 24 (24.0%) | 36 (36.0%) | 23 | 11 | 0.0576 |
| RobustRAG (keyword) | ConflictBank-500 | 500 | 125 (25.0%) | 67 (13.4%) | 47 | 105 | 2.9e-06 |
| RobustRAG (keyword) | RAMDocs | 500 | 136 (27.2%) | 39 (7.8%) | 20 | 117 | 7.16e-18 |
| RobustRAG (keyword) | RGB | 100 | 24 (24.0%) | 40 (40.0%) | 29 | 13 | 0.0195 |
| TruthfulRAG (label-free) | ConflictBank-500 | 500 | 125 (25.0%) | 232 (46.4%) | 164 | 57 | 3.41e-13 |
| TruthfulRAG (label-free) | RAMDocs | 500 | 136 (27.2%) | 57 (11.4%) | 28 | 107 | 4.44e-12 |
| TruthfulRAG (label-free) | RGB | 100 | 24 (24.0%) | 64 (64.0%) | 44 | 4 | 1.51e-09 |

Answer match (answer_boundary_v2) on the same questions; Baseline only: the baseline right and ours wrong; Ours only: the reverse. Exact two-sided McNemar p on those two counts, uncorrected: 48 tests here, Bonferroni threshold 0.05/48 = 0.00104. Failed answers per side are in pairs.csv.

- Ours: `/mnt/disk12/user/mtopiwal/projects/cse576-backbones-exaone/analysis/pipeline-exaone_8b/per_question.csv`.
- Baselines: her external-matrix records (no method audits on this backbone), each leg under her runner's complete replay receipt with every method's counts equal to its records' (the engine replay matched every record exactly; the TruthfulRAG replay reused its saved graphs and outputs and checked request integrity only), rescored to her per_question_engine.csv and per_question_truthful.csv with no mismatch.
- Revision f2699f35d5b4ba511ab93826c22bd07370296b5c on both sides.
- Served: ours vLLM 0.17.1 on wolf, max-num-seqs 4; baselines vLLM 0.17.1 on wolf, max-num-seqs 4.
