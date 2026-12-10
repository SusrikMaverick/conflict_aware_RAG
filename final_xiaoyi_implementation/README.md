# Final Xiaoyi implementation — ConflictQA

Run `run.py` from this directory, or give its absolute path from any directory. Python 3.10 or newer is required. `list`, `verify`, `demo` and saved-output `score` use the standard library only. No server, model weights or API key is needed for those commands.

```sh
cd conflict_aware_RAG/final_xiaoyi_implementation
python run.py list
python run.py demo
python run.py score --model m12 --output ../nemo-scores
```

The demo creates a uniquely named directory under the sibling `outputs/` folder. Every explicit output must be new and outside this immutable package. Existing outputs are never overwritten or reused for another model.

For exact commands for all 11 model profiles, 13 main methods, two matched controls and two additional routes, see [Run commands](docs/Run_Commands.md) and [all 187 concrete model/method commands](docs/All_Model_Method_Commands.md).

## Model aliases and methods

`--model` selects the language-model backbone and its serving configuration. `--method` selects the answering pipeline run with that model. For example, `--model m12 --method scope_review` means Scope Review using the registered NeMo configuration. Model aliases are local CLI names; exact served aliases and revision/hash declarations are in `configs/models.json`.

| `--model` | Model | Recorded build |
|---|---|---|
| `m12` | Mistral NeMo Instruct2407 12B | GGUF Q4_0; native llama.cpp |
| `p14` | Phi-4 14B | GGUF Q4_K_M; native llama.cpp |
| `g12` | Gemma 3 12B IT | GGUF Q4_K_M; native llama.cpp |
| `l8` | Llama 3.1 8B Instruct | GGUF; exact quantization not verified |
| `d8` | DeepSeek-R1 8B | GGUF; exact variant and quantization not verified |
| `qwen3_32b` | Qwen3-32B | AWQ Int4; BF16 compute; vLLM |
| `qwen35_35b` | Qwen3.5-35B-A3B | GPTQ Int4; BF16 compute; vLLM |
| `exaone_8b` | EXAONE-3.5-7.8B-Instruct | AWQ Int4; FP16 compute; vLLM |
| `exaone_32b` | EXAONE-3.5-32B-Instruct | AWQ Int4; FP16 compute; vLLM |
| `qwen25_7b` | Qwen2.5-7B-Instruct | BF16; vLLM |
| `qwen25_32b_bf16` | Qwen2.5-32B-Instruct | BF16; vLLM |

The **13 main configurations** are Plain + seven external adaptations + five methods developed in this project. The external entries below are adaptations to this shared task and output contract, not exact reproductions of the original papers' results. Two matched controls and two additional route methods are selectable separately; `--method all` selects only the 13 main configurations.

| `--method` | Method | Category | What it does |
|---|---|---|---|
| `plain` | Plain RAG | Generic baseline | Answer directly from the supplied document context. |
| `madam` | MADAM-RAG | External adaptation | Debate evidence from different documents and aggregate the resulting answers. |
| `reflection` | Self-reflection | External adaptation | Produce a draft, then review and refine it in two cycles. |
| `astute` | ASTUTE | External adaptation | Generate internal knowledge, consolidate it with documents twice, then answer. |
| `faithful` | FaithfulRAG | External adaptation | Generate self-facts, align them to document chunks, then answer using the aligned facts and documents. |
| `robust` | RobustRAG keyword | External adaptation | Answer documents separately, aggregate keyword hints, then answer or abstain. |
| `trust` | TrustRAG | External adaptation | Filter document content, generate internal memory, consolidate, then answer. |
| `truthful` | TruthfulRAG label-free | External adaptation | Build a per-question graph, retrieve facts, apply entropy filtering without reference answers, then answer. |
| `cards` | Docs + Cards | Ours — main | Extract per-document evidence cards, then answer from the original documents plus cards. |
| `memory_cards` | Memory Cards | Ours — main | Recall fallible model memory, then answer with documents, cards and the configured inherited draft chain. |
| `scope_review` | Scope Review | Ours — main | Audit each pooled candidate for question fit and conflict, retaining directly fitting accepted candidates without unresolved conflict. |
| `memory_guard` | Memory Guard | Ours — main | Apply scope-pool review, then restore Plain when the fixed memory-consistency guard is triggered. |
| `cardinality_select` | Cardinality Select | Ours — main | Add Faithful candidates and select answer IDs with a single, multiple or uncertain answer mode. |
| `review_control` | Review control (scope pool) | Matched control | Perform generic answer-set review on the same candidate pool used by Scope Review. |
| `cardinality_review_control` | Review control (expanded pool) | Matched control | Perform generic answer-set review on the Faithful-expanded pool used by Cardinality Select. |
| `quote_route` | QuoteRoute | Ours — additional route | Use the candidate graph to switch to the Faithful draft when the base selection has invalid quotes and that draft passes quote/scope checks. |
| `complete_routes` | CompleteRoutes | Ours — additional route | Extend QuoteRoute with literal-presence review and empty-set recovery. |

These are pipeline choices, not claims that every registered model has a bundled result cache. See the commands and capability limits below.

## Code tour for the demo

In the repository, open `final_xiaoyi_implementation/` (checkout location: `conflict_aware_RAG/final_xiaoyi_implementation/`). Every path and link below starts inside that release directory. A trailing `/` marks a folder; other entries are files. `run.py` is the command-line entry point.

“Ours” and “External” below identify method implementations, not separate LLM checkpoints. The methods use the selected shared backbone; acquire LLM/encoder weights separately under their upstream terms.

| Category | Main path(s) | Contents |
|---|---|---|
| Entry and dispatch | [run.py](run.py), [conflictqa/](conflictqa/) | Start a run and choose its model and method. |
| Shared LLM profiles | [configs/models.json](configs/models.json) | The models we use are configured here. |
| Ours: Cards / Memory Cards | [engine/library/src/source_cards.py](engine/library/src/source_cards.py), [engine/library/src/card_pipeline.py](engine/library/src/card_pipeline.py), [engine/library/src/answer_review.py](engine/library/src/answer_review.py) | Our card-based methods are implemented here. |
| Ours: selectors and routes | [policies/](policies/), [conflictqa/routes.py](conflictqa/routes.py) | Our candidate review, selection and routing are implemented here. |
| External methods | [engine/library/src/baseline_engine.py](engine/library/src/baseline_engine.py), [engine/truthful_adapter.py](engine/truthful_adapter.py), [engine/library/upstream/](engine/library/upstream/), [engine/third_party/TruthfulRAG/](engine/third_party/TruthfulRAG/) | Our adaptations of external methods are implemented here. |
| Question data and labels | [data/inputs.json](data/inputs.json), [evaluation/labels.json](evaluation/labels.json) | These files contain questions, documents and evaluation labels. |
| Saved predictions and tables | [records/m12.json](records/m12.json), [records/p14.json](records/p14.json), [results/](results/) | Saved NeMo and Phi predictions and result tables are stored here. |
| Demo and frozen route code | [cached_demo/](cached_demo/), [cached_demo/run.py](cached_demo/run.py), [cached_demo/runs/20261209T045607Z_finish_rounds/round-03/code/policies.py](cached_demo/runs/20261209T045607Z_finish_rounds/round-03/code/policies.py) | The saved demo and frozen route selectors are stored here. |
| Scoring | [conflictqa/scoring.py](conflictqa/scoring.py) | Our evaluation metrics are computed here. |
| Commands and setup | [docs/Run_Commands.md](docs/Run_Commands.md), [docs/All_Model_Method_Commands.md](docs/All_Model_Method_Commands.md) | Setup instructions and model/method commands are listed here. |

The directory tree below is a reference for those locations.

```text
conflict_aware_RAG/
└── final_xiaoyi_implementation/
    ├── run.py
    ├── configs/
    │   └── models.json
    ├── conflictqa/
    │   ├── cli.py
    │   ├── generation.py
    │   ├── routes.py
    │   └── scoring.py
    ├── engine/
    │   ├── truthful_adapter.py
    │   ├── library/
    │   │   ├── src/
    │   │   │   ├── source_cards.py
    │   │   │   ├── card_pipeline.py
    │   │   │   ├── answer_review.py
    │   │   │   └── baseline_engine.py
    │   │   └── upstream/
    │   └── third_party/TruthfulRAG/
    ├── policies/
    │   ├── scoped_candidate_methods.py
    │   ├── candidate_guard_rules.py
    │   ├── ten_methods_round2_20261203.py
    │   └── route_graph.py
    ├── data/
    │   └── inputs.json
    ├── evaluation/
    │   └── labels.json
    ├── cached_demo/
    │   ├── run.py
    │   └── runs/20261209T045607Z_finish_rounds/round-03/code/policies.py
    └── docs/
```

The cached demo is dispatched by `conflictqa/cli.py` to [cached_demo/run.py](cached_demo/run.py); it replays saved inputs/graphs and selectors with zero LLM calls. `python run.py demo` writes the selected display to a newly created sibling output, such as `../outputs/demo-<timestamp>-<id>/Selected_Demo.json`. This file is created at runtime, not stored inside the package. An explicit `--output ../devatha-demo` instead writes `../devatha-demo/Selected_Demo.json`.

A short demo narration:

> First, I choose the backbone with `--model` and the pipeline with `--method`; the tables above explain both. The input contains the question and its documents, while reference labels stay separate for evaluation. Our card-based fresh pipelines build evidence cards and candidates before review or route selection; this demo replays the saved QuoteRoute case and makes no live LLM call. The selected prediction is written to the new output directory as `Selected_Demo.json`, and scoring is a separate command for completed runs or bundled accepted predictions.

## Choose a demonstration

```sh
python run.py demo --model qwen35_35b --method quote_route \
  --question-id ramdocs-0130-0c24f4852e8a --output ../devatha-demo
```

This replays and verifies the full frozen 180-record matrix, then displays the selected case and writes `Selected_Demo.json`. The model is Qwen3.5-35B-A3B; methods are QuoteRoute, CompleteRoutes and the Memory Cards anchor, on 60 previously observed questions. Three registered fallback records remain. It makes zero model calls and does not rescore answers or regenerate cards/graphs. `--dataset RGB --limit 2` filters the displayed selection; the audited full replay remains intact. An unavailable model cache is an error, never a fallback.

## Reproduce the accepted main results on a CPU

```sh
python run.py score --model all --output ../main-scores
python run.py score --model p14 --method scope_review --dataset RGB --output ../phi-rgb
python run.py score --model all --method review_control,cardinality_review_control \
  --output ../matched-control-scores
```

Bundled accepted saved outputs cover NeMo (`m12`) and Phi-4 (`p14`), each on all 1,100 prepared questions and all 13 main configurations. The two matched controls are available explicitly; `--method all` means the 13 main configurations. Scoring writes Match, Strict, Listed-Wrong, answer-level exact-alias precision/recall/F1, failures and abstentions. Failed questions remain in denominators. These are historical saved results; this command creates no new inference or scientific evidence. Other registered models have fresh-dispatch metadata, but no bundled main-score cache.

## Run a chosen model and method

Fresh inference requires an **already running** compatible vLLM or llama.cpp server. This entry point does not download weights, install packages or start/stop a server. Inspect a plan first:

```sh
python run.py generate --model m12 --method scope_review --dataset RGB --limit 1 --dry-run
```

Dry-run lists the exact parent workflows, local encoders and missing dependencies without HTTP, optional model imports or output writes. It is a dependency plan, not a live service check.

For an existing native llama.cpp service advertising the registered NeMo alias `local-m12`, start with one Plain question:

```sh
python run.py generate --model m12 --method plain --dataset RGB --limit 1 \
  --base-url http://127.0.0.1:8738/v1 --output ../nemo-plain-fresh
```

For an existing vLLM service and its exact local tokenizer snapshot:

```sh
python run.py generate --model qwen35_35b --method cards --dataset RGB --limit 1 \
  --base-url http://127.0.0.1:8721/v1 \
  --tokenizer-dir /path/to/exact/Qwen3.5-35B-A3B-GPTQ-Int4 --output ../qwen-cards-fresh
```

The port numbers are examples for existing services, not a claim a service is running. Defaults bound each fresh run to 1,000 logical model requests and 1,800 seconds; override `--max-calls` and `--wall-seconds` explicitly for larger runs. A stopped/failed run retains stage files and request failures. Resume is not provided; use a new output directory rather than resampling or mixing cache identities.

Use comma-separated methods, or `--method all`. Selecting Scope Review/Memory Guard generates new same-model Plain, Cards, Memory Cards and Answer Agreement parents; Cardinality also generates Faithful candidates and thus requires its CPU encoder. Memory Cards executes the canonical inherited draft chain, including the configured round-4 reset. No packaged prediction or another model's cards is used for fresh inference. Generation reads question/documents only; labels are loaded by a separate scoring command.

```sh
python run.py score --run-dir ../nemo-plain-fresh --output ../nemo-plain-scored
```

Custom questions can be supplied with `generate --input questions.json`; each object must contain only `question_id`, `question`, `documents`, with documents containing exactly `doc_id` and `text` (no metadata field), and nonempty document IDs. Default benchmark labels require the complete frozen question and document content, not merely a matching question ID. For custom evaluation, use `score --run-dir RUN --labels separate-labels.json --output NEW_DIR`. The labels file must cover every question in the completed run before dataset/method/limit filters; dataset name `All` is reserved for aggregate results. A completed run must contain every declared question/method cell; incomplete matrices are rejected rather than silently dropped. The labels format is illustrated in `evaluation/labels.json`.

Fresh QuoteRoute and CompleteRoutes are also available as `--method quote_route,complete_routes`. These are additional methods outside the 13 main configurations. They regenerate same-model Plain, Faithful, Cards and Memory Cards parents, build the original candidate graph with a 6,144-token cap and apply the frozen selectors. They require the MiniLM CPU encoder. They do not reuse the cached demonstration graph. Graph failures retain the original Memory Cards fallback; failed parent stages propagate as errors. See the command reference for budgets and scope. No fresh route model call was performed to validate this release.

## Models, methods and dependencies

`configs/models.json` records 11 existing model identities. The main methods are Plain, MADAM, Self-reflection, ASTUTE, Faithful, Robust keyword, Trust, Truthful label-free, Docs + Cards, Memory Cards, Scope Review, Memory Guard and Cardinality Select. The seven external algorithms are adaptations, not exact reproductions of their published scores. Scope/Guard use the scope-pool review control; Cardinality uses a distinct expanded-pool control.

For another checkpoint, copy and edit `configs/custom.example.json`, then use `--model custom --model-config your-model.json`. Set the exact served alias, revision, backend, tokenizer and context. For vLLM also supply the existing local `--tokenizer-dir`; for native llama.cpp the tokenizer URI identifies the exact GGUF. Custom configuration never overrides a registered model silently.

Fresh clients need the packages in `engine/requirements-client.txt`. Truthful additionally needs `engine/requirements-truthful.txt` and `--logprobs`; the server must return OpenAI-shaped per-token `top_logprobs`. The native transport supports that shape where provided by llama.cpp; no probability approximation is substituted. Faithful/Truthful need `--encoder-dir` containing `all-MiniLM-L6-v2`; Trust needs `sup-simcse-bert-base-uncased`. Exact recorded encoder revisions are in `provenance/embedding_revision.json` and `simcse_revision.json`. Keep CPU encoder/client and GPU server environments separate. The requirements are retained from the canonical client; they are not a newly validated universal environment lock for every registered backbone. Static preflight checks tokenizer metadata/vocabulary and encoder weights or all declared weight-index shards before any backend request. File completeness does not verify weight format, exact revision or numerical compatibility. Quoted `~` resource paths are expanded consistently. These encoder/checkpoint resources are not included, downloaded or authenticated by this release.

For optional CPU encoders, use a separate Python 3.12 client environment. The canonical client requires a separate CPU PyTorch install; `requirements-client.txt` does not provide it. Example setup (these commands were not executed by the audit):

```sh
python3.12 -m venv ../qa-client
../qa-client/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
../qa-client/bin/python -m pip install -r engine/requirements-client.txt
# Add this only for Truthful:
../qa-client/bin/python -m pip install -r engine/requirements-truthful.txt
```

This is the retained canonical CPU dependency route, not a new clean-environment certification for every backbone. Keep any vLLM/llama.cpp server environment separate; choose a compatible exact tokenizer/runtime for the checkpoint. The CLI never runs these setup commands automatically.

Only compatible vLLM and native llama.cpp contracts are implemented; an arbitrary chat-only API is insufficient. Before inference, `/v1/models` must advertise the exact configured alias. Every model response also checks its alias and token count. **An alias is not cryptographic verification of remote checkpoint weights.** Checkpoint/GGUF revisions are recorded declarations; operators must verify their loaded files and server configuration. Local tokenizer metadata/files are fingerprinted into new run identities. Fresh results may differ across hardware, batching and serving settings.

## What was checked

CPU checks reproduced 180 exact cached records and all main/control table metrics. Candidate construction matched all 1,100 frozen Phi inputs; 3,300 saved selector decisions and 1,100 guards preserved statuses/answers. Both transport wire contracts and a nonempty 13-method parent/selector dispatch were checked with in-process stubs. Encoder math and Truthful graph/entropy internals were outside those stub checks. No fresh GPU inference, server startup or cross-machine GPU reproducibility is certified. See [capabilities](docs/Capabilities.md).

`run.py` at this root is the supported current interface. `cached_demo/` retains the frozen historical replay payload and source notices. The current package is organized from current runtime dependencies, not an old midterm package with added methods.

Own-code and third-party terms remain separate: see `LICENSE`, `NOTICE` and [data/source notes](docs/Provenance.md). LLM and encoder checkpoints are acquired separately. The small bundled spaCy/NLTK runtime assets are retained. The saved main results remain the accepted NeMo/Phi snapshot; later cross-model or route experiment results are not silently substituted.

## Course copyright and data sources

Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.

Course instructor: Dr. Vivek Gupta.

©2026 Xiaoyi He, Zan Qureshi, Rick Mukherjee and Muhammed Hunaid Topiwala.

Own code uses the [MIT License](LICENSE); third-party code and data retain the terms recorded in [NOTICE](NOTICE). FaithfulRAG and RobustRAG have no published upstream license recorded by the source audit; the team MIT license does not grant rights to those files. Those files are not kept here: from the repository root, `python3 scripts/fetch_third_party.py` downloads them at pinned upstream commits into `engine/library/upstream/`, which a fresh `run.py generate` with `faithful`, `robust`, `cardinality_select`, `cardinality_review_control`, `quote_route`, `complete_routes` or `--method all` needs; `list`, `verify`, `demo` and `score` do not. `run.py verify` covers the packaged files; rerunning `python3 scripts/fetch_third_party.py` checks the five fetched files and exits 1 if one changed.

Prepared data: [RAMDocs](https://huggingface.co/datasets/HanNight/RAMDocs) (500; MIT), [RGB](https://github.com/chen700564/RGB) (100; CC BY-NC-SA 4.0), and [ConflictBank](https://huggingface.co/datasets/Warrieryes/CB_qa) (500; CC BY-SA 4.0 as recorded upstream). Inputs are in `data/inputs.json`; reference labels are separate in `evaluation/labels.json`. RGB/ConflictBank sampling reconstruction is not included; the exact frozen 1,100 question/document records are included. Dataset terms apply to quotations in saved outputs as well.
