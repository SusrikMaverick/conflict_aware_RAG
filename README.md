# conflict_aware_RAG

Runs Qwen2.5-72B-Instruct-AWQ with vLLM on one A100-80GB on ASU Sol.

## Install (once)

First open a terminal on a Sol GPU node: in Open OnDemand, start a VS Code job with
1× A100-80GB, 8 CPUs, 64 GB RAM. Then paste these commands in order.

```bash
# 1. Code
git clone https://github.com/SusrikMaverick/conflict_aware_RAG.git ~/projects/conflict_aware_RAG
cd ~/projects/conflict_aware_RAG
sed -i "s#/scratch/smukhe61/#/scratch/$USER/#g" src/interface.py pyproject.toml

# 2. Python env (8 GB, on scratch)
module load mamba/latest
mamba create -y -p /scratch/$USER/conflict_aware_RAG/envs/vllm -c conda-forge python=3.12 pip llguidance=1.7.5   # llguidance from conda: PyPI has no build for Sol's OS
source activate /scratch/$USER/conflict_aware_RAG/envs/vllm
pip install --no-cache-dir -e ".[serve]"

# 3. Model (39 GB, on scratch)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-72B-Instruct-AWQ',
                  revision='698703eae6604af048a3d2f509995dc302088217',
                  local_dir='/scratch/$USER/conflict_aware_RAG/models/Qwen2.5-72B-Instruct-AWQ')"

# 4. Benchmark (the MADAM-RAG script downloads itself on first use, at a pinned commit)
mkdir -p benchmarks/RAMDocs
curl -L -o benchmarks/RAMDocs/RAMDocs_test.jsonl \
  https://huggingface.co/datasets/HanNight/RAMDocs/resolve/9c041bfd158c603b615883d9a931b00cbc141494/RAMDocs_test.jsonl
```

## Run

Every new terminal (on a GPU node):

```bash
cd ~/projects/conflict_aware_RAG
module load mamba/latest
source activate /scratch/$USER/conflict_aware_RAG/envs/vllm

python -m src.interface   # chat in the terminal (server startup takes 5-15 min)
python -m src.pipeline --trace             # our pipeline on one question (the plan's Avatar example)
python -m src.benchmark_ramdocs_baseline   # RAMDocs plain-RAG baseline (ours: 26.0, paper: 20.6)
python -m src.benchmark_ramdocs_madam      # RAMDocs MADAM-RAG, the authors' own code (ours: 27.8, paper: 26.4)
python -m src.benchmark_ramdocs_pipeline   # RAMDocs, our pipeline (ours: 38.8)
```

Our pipeline (`src/pipeline.py`) takes `--mode`. It decides what happens to a contradiction
that nothing in the documents settles: `disagree` reports both sides, `forced` picks the
better-supported one. The RAMDocs benchmark defaults to `forced`, because RAMDocs wants one
list of answers. `--memory` lets the model's own knowledge break ties.

Quitting (Ctrl-C or Ctrl-D) stops the server. The server log is in `logs/vllm.log`.
Every command and its arguments, including how to watch a run: `commands.md`.

The benchmarks print their own match score, which gives Plain RAG 26.4. The report scores
every method with the supplement's `answer_boundary_v2` scorer, under which Plain RAG is
26.0 and the other two keep the figures above.

The benchmarks are resumable without changing the result. Answers go to
`runs/ramdocs-<method>-<backend>.jsonl` as they arrive, and rerunning the same command asks
only the missing questions. They run one request at a time so answers don't depend on
batching, and a resume first re-asks a few answered questions and stops if any differ. To
start over, move that file aside.

MADAM-RAG makes about 18 calls per question, so it takes about 8 hours. To run it (or the
pipeline benchmark) as a batch job that outlives the terminal, from the same activated terminal:

```bash
sbatch -p public -q public --gres=gpu:a100:1 -c 8 --mem=64G -t 12:00:00 -o runs/madam-%j.log \
  --wrap "python -m src.benchmark_ramdocs_madam"
```

## Paper setup (optional, much slower)

The MADAM-RAG paper ran Hugging Face transformers with NF4 4-bit weights, not vLLM with
AWQ. `--backend hf` on any command above does the same. It needs two more installs:

```bash
pip install --no-cache-dir -e ".[hf]"

# Full weights (136 GB, on scratch); they are quantized to NF4 on load
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen2.5-72B-Instruct',
                  revision='495f39366efef23836d0cfae4fbe635880d2be31',
                  local_dir='/scratch/$USER/conflict_aware_RAG/models/Qwen2.5-72B-Instruct')"
```

## More in this repository

- `backbones/`: the Evidence-Map pipeline on seven LLM backbones (Qwen2.5-7B,
  EXAONE-3.5-7.8B, Gemma-4-31B, Llama-3.3-70B, DeepSeek-V4-Flash, Qwen3-32B and
  Qwen3.5-35B-A3B) over all 1,100 questions, with every run record, the scored files, the
  paired tests against the baselines on the same backbone and the script behind the
  report's cross-backbone tables. Rescoring needs no GPU: see `backbones/README.md`.
- `analysis/`: the trace of each wrong answer the 72B pipeline listed back to its source
  document, behind the report's wrong-answer table: see `analysis/README.md`.

## Copyright and license

© 2026 Xiaoyi He, Zan Qureshi, Rick Mukherjee and Muhammed Hunaid Topiwala. Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University. Course instructor: Dr. Vivek Gupta.

The code and documentation written by the team are released under the MIT License
(`LICENSE`): `src/`, `analysis/`, the runner, tools and tests in `backbones/`, the
team's own code in `xiaoyi implementation/` and in
`xiaoyi_2026-11-22_supplementary_code/` (runners, methods, adapters, the
`answer_boundary_v2` scorer, the table and PDF scripts), and the READMEs and notes. The
MIT License does not cover the following, which keep their own terms:

- **Third-party code kept in this repository:** MADAM-RAG and TrustRAG (MIT),
  TruthfulRAG (Apache-2.0, with our changes recorded in `upstream.patch`), FaithfulRAG
  and RobustRAG (no license published upstream).
- **Benchmark data and everything derived from it**, including the frozen inputs,
  labels, prompts, run records and request caches that quote the questions or documents:
  RAMDocs (MIT), RGB (CC BY-NC-SA 4.0: non-commercial use, adaptations under the same
  license), ConflictBank (CC BY-SA 4.0, as its project README states).
- **Model files, data files and model outputs:** the Qwen, all-MiniLM-L6-v2 and spaCy
  files in the supplement; the NLTK `stopwords` and `punkt_tab` data, whose licenses
  nltk_data itself lists as unclarified; and the generated answers in the run records,
  which keep whatever terms each model's license sets for outputs. Of the models used,
  only EXAONE's license claims them: EXAONE-3.5-7.8B's outputs remain the property of its
  licensor (LG Management Development Institute Co., Ltd.), may be shared for research
  purposes only, may not be used to develop or improve other models, and are cited with
  the model's name and version. Use of Llama 3.3 follows its Acceptable Use Policy.

`NOTICE` lists every third-party item with its source, license and what we changed.
