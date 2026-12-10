# Run commands

Run these commands from `conflict_aware_RAG/final_xiaoyi_implementation`. CPU replay/scoring needs Python 3.10+ only. Fresh inference needs a separate compatible client environment, exact local resources, and an already running server; see the root README for pinned client dependencies. The commands below are explicit launch templates, validated offline for argument parsing and dependency selection. They were not executed against real models during packaging. Paths and example ports must match your own resources/service.

A fresh `generate` with `faithful`, `robust`, `cardinality_select`, `cardinality_review_control`, `quote_route`, `complete_routes` or `--method all` first needs `python3 scripts/fetch_third_party.py`, run once from the repository root: it downloads the FaithfulRAG and RobustRAG files, which publish no license and are not kept in this repository. `run.py verify` covers the packaged files; rerunning `python3 scripts/fetch_third_party.py` checks the five fetched files and exits 1 if one changed.

## CPU demo and accepted saved results

```sh
python run.py demo
python run.py demo --model qwen35_35b --method quote_route --question-id ramdocs-0130-0c24f4852e8a --output ../devatha-route-demo
python run.py score --model all --output ../accepted-main-scores
python run.py score --model all --method review_control,cardinality_review_control --output ../accepted-control-scores
```

The demo is the exact cached 60-question/180-record replay, with three original fallback records and zero LLM calls. Saved main/control scoring exists only for m12 and p14 on all 1,100 questions. Other model profiles do not imply a saved score cache. Fresh route generation is separate below.

## Model identities and prerequisites

Every configured alias must be advertised by `/v1/models`; responses and local tokenizer token counts are checked. Aliases do not authenticate remote weight bytes. `configs/models.json` is the complete revision record. The GGUF profiles record exact SHA256 declarations; obtain a file with that hash under the original model terms, and run its compatible native llama.cpp server. No GGUF repository filename was retained, so a hash alone is not a download recipe. For a different file use an explicit custom profile.

| Profile | Backend / advertised alias | Checkpoint or GGUF SHA256 | Saved main score |
|---|---|---|---|
| `m12` — Mistral NeMo Instruct2407 12B (GGUF Q4_0) | llamacpp / `local-m12` | `sha256:b559938ab7a0392fc9ea9675b82280f2a15669ec3e0e0fc491c9cb0a7681cf94` | yes |
| `p14` — Phi-4 14B (GGUF Q4_K_M) | llamacpp / `local-p14` | `sha256:fd7b6731c33c57f61767612f56517460ec2d1e2e5a3f0163e0eb3d8d8cb5df20` | yes |
| `g12` — Gemma 3 12B IT (GGUF Q4_K_M) | llamacpp / `local-g12` | `sha256:13576eb6dd8d9d04b4da04d015ff343968628d3c2984195569d9d3585651d4f1` | no |
| `l8` — Llama 3.1 8B Instruct (exact GGUF quantization unverified) | llamacpp / `local-l8` | `sha256:667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29` | no |
| `d8` — DeepSeek-R1 8B (exact variant/quantization unverified) | llamacpp / `local-deepseek-llama-8b` | `sha256:6340dc3229b0d08ea9cc49b75d4098702983e17b4c096d57afbbf2ffc813f2be` | no |
| `qwen3_32b` | vllm / `qwen3_32b` | `Qwen/Qwen3-32B-AWQ` | no |
| `qwen35_35b` | vllm / `qwen35_35b` | `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | no |
| `exaone_8b` | vllm / `exaone_8b` | `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-AWQ` | no |
| `exaone_32b` | vllm / `exaone_32b` | `LGAI-EXAONE/EXAONE-3.5-32B-Instruct-AWQ` | no |
| `qwen25_7b` | vllm / `qwen25_7b` | `Qwen/Qwen2.5-7B-Instruct` | no |
| `qwen25_32b_bf16` | vllm / `qwen25_32b_bf16` | `Qwen/Qwen2.5-32B-Instruct` | no |

For vLLM, acquire each exact checkpoint/tokenizer revision from its Hugging Face model page; the configured runtime must support its architecture and `enable_thinking=false`. The retained transformers 4.49 client is the canonical main-panel route, not a universal Qwen3/Qwen3.5/EXAONE compatibility certificate. Incompatible tokenizer/server contracts must fail rather than substitute a model. Use a separately tested compatible client/runtime for a newer architecture.

Optional CPU encoders are separate snapshots under a common directory, for example `/path/to/encoders/all-MiniLM-L6-v2` and `/path/to/encoders/sup-simcse-bert-base-uncased`:

- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, for Faithful, Truthful, Cardinality and routes.
- [SimCSE](https://huggingface.co/princeton-nlp/sup-simcse-bert-base-uncased/tree/2d82fab19ac3a73a20dd20333d27eb8a52d6e97f), revision `2d82fab19ac3a73a20dd20333d27eb8a52d6e97f`, for Trust.

Acquire complete tokenizer/config and weight files (or weight index plus every shard), using the snapshot/revision download controls of the upstream model host. Respect its license/access terms. The CLI loads only local files with offline flags; it never downloads missing resources. Preserve model card/license files alongside resources. Static completeness checks are not cryptographic or numerical verification. For authenticated services, export `LOCAL_QA_API_KEY` in your shell; do not put tokens in commands or config files.

Acquire the two CPU encoder snapshots after installing the separate client dependencies (download instructions only):

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', local_dir='/path/to/encoders/all-MiniLM-L6-v2')"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='princeton-nlp/sup-simcse-bert-base-uncased', revision='2d82fab19ac3a73a20dd20333d27eb8a52d6e97f', local_dir='/path/to/encoders/sup-simcse-bert-base-uncased')"
```

For a vLLM tokenizer snapshot, use the same `snapshot_download` call with the exact checkpoint and revision from `configs/models.json`, `local_dir=/path/to/tokenizers/PROFILE`, and `ignore_patterns=['*.safetensors', '*.bin', '*.gguf']` when only acquiring client tokenizer files. The separately operated inference server still needs the checkpoint weights and a compatible backend build. This release starts no server and provides no universal server-install command across the eleven different architectures.

## Every model: one-question Plain smoke and full 1,100 Plain

Each first line is an offline plan. Remove `--dry-run` only after resource/service checks. The second line executes fresh inference for all frozen inputs (`--dataset all --limit 1100`). Each output path must be new. Full Plain uses 2,200 logical requests as a finite allowance, greater than 1,100 needed one-per-question; the 86,400-second wall limit is a cap, not a runtime guarantee.

### m12

```sh
python run.py generate --model m12 --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8738/v1 --max-calls 10 --wall-seconds 600 --output ../m12-plain-one --dry-run
python run.py generate --model m12 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 2200 --wall-seconds 86400 --output ../m12-plain-full1100
```

### p14

```sh
python run.py generate --model p14 --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8738/v1 --max-calls 10 --wall-seconds 600 --output ../p14-plain-one --dry-run
python run.py generate --model p14 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 2200 --wall-seconds 86400 --output ../p14-plain-full1100
```

### g12

```sh
python run.py generate --model g12 --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8738/v1 --max-calls 10 --wall-seconds 600 --output ../g12-plain-one --dry-run
python run.py generate --model g12 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 2200 --wall-seconds 86400 --output ../g12-plain-full1100
```

### l8

```sh
python run.py generate --model l8 --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8738/v1 --max-calls 10 --wall-seconds 600 --output ../l8-plain-one --dry-run
python run.py generate --model l8 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 2200 --wall-seconds 86400 --output ../l8-plain-full1100
```

### d8

```sh
python run.py generate --model d8 --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8738/v1 --max-calls 10 --wall-seconds 600 --output ../d8-plain-one --dry-run
python run.py generate --model d8 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 2200 --wall-seconds 86400 --output ../d8-plain-full1100
```

### qwen3_32b

```sh
python run.py generate --model qwen3_32b --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 10 --wall-seconds 600 --output ../qwen3_32b-plain-one --dry-run
python run.py generate --model qwen3_32b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 2200 --wall-seconds 86400 --output ../qwen3_32b-plain-full1100
```

### qwen35_35b

```sh
python run.py generate --model qwen35_35b --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 10 --wall-seconds 600 --output ../qwen35_35b-plain-one --dry-run
python run.py generate --model qwen35_35b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 2200 --wall-seconds 86400 --output ../qwen35_35b-plain-full1100
```

### exaone_8b

```sh
python run.py generate --model exaone_8b --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 10 --wall-seconds 600 --output ../exaone_8b-plain-one --dry-run
python run.py generate --model exaone_8b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 2200 --wall-seconds 86400 --output ../exaone_8b-plain-full1100
```

### exaone_32b

```sh
python run.py generate --model exaone_32b --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 10 --wall-seconds 600 --output ../exaone_32b-plain-one --dry-run
python run.py generate --model exaone_32b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 2200 --wall-seconds 86400 --output ../exaone_32b-plain-full1100
```

### qwen25_7b

```sh
python run.py generate --model qwen25_7b --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 10 --wall-seconds 600 --output ../qwen25_7b-plain-one --dry-run
python run.py generate --model qwen25_7b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 2200 --wall-seconds 86400 --output ../qwen25_7b-plain-full1100
```

### qwen25_32b_bf16

```sh
python run.py generate --model qwen25_32b_bf16 --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 10 --wall-seconds 600 --output ../qwen25_32b_bf16-plain-one --dry-run
python run.py generate --model qwen25_32b_bf16 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 2200 --wall-seconds 86400 --output ../qwen25_32b_bf16-plain-full1100
```

Every model/method pairing has a ready-to-edit concrete command in [All model/method commands](All_Model_Method_Commands.md).

## Every method and control

The commands below use the registered m12 native profile. For any of the other ten profiles, replace `--model m12` and its `--base-url` with that profile's model command above, and add that profile's `--tokenizer-dir` for vLLM. Model identity and all parents are regenerated together. `--method all` selects only the 13 main configurations; controls and routes are explicit additions.

These full-input finite allowances are deliberately roomy, not predicted exact costs: 200,000 requests / 604,800 seconds for a single multi-stage method, 500,000 / 604,800 for all 13. Request counts depend on document/candidate counts and Truthful graph behavior. They prevent the old 1,000-request default from stopping a full 1,100 run; completion still requires sufficient service resources and passing contexts. No resume or automatic retry is provided.

| CLI method | Meaning | Required optional resources | Main source |
|---|---|---|---|
| `plain` | Plain RAG | none | `engine/library/src/baseline_engine.py` |
| `madam` | MADAM adaptation | none | `engine/library/src/baseline_engine.py` |
| `reflection` | Self-reflection | none | `engine/library/src/baseline_engine.py` |
| `astute` | ASTUTE adaptation | none | `engine/library/src/baseline_engine.py` |
| `faithful` | Faithful adaptation | MiniLM | `engine/library/src/baseline_engine.py` |
| `robust` | Robust keyword | spaCy/NLTK assets | `engine/library/src/baseline_engine.py` |
| `trust` | Trust adaptation | SimCSE | `engine/library/src/baseline_engine.py` |
| `truthful` | Truthful label-free | MiniLM; Truthful dependencies; --logprobs and real top-logprobs backend | `engine/truthful_adapter.py` |
| `cards` | Docs + Cards | none | `engine/library/src/card_pipeline.py; engine/library/src/answer_review.py` |
| `memory_cards` | Memory Cards | none | `engine/library/src/card_pipeline.py; engine/library/src/answer_review.py` |
| `scope_review` | Scope Review | none | `policies/scoped_candidate_methods.py; policies/candidate_guard_rules.py` |
| `memory_guard` | Memory Guard | none | `policies/scoped_candidate_methods.py; policies/candidate_guard_rules.py` |
| `cardinality_select` | Cardinality Select | MiniLM | `policies/ten_methods_round2_20261203.py` |
| `review_control` | Scope-pool review control | none | `policies/scoped_candidate_methods.py; policies/candidate_guard_rules.py` |
| `cardinality_review_control` | Expanded-pool review control | MiniLM | `policies/ten_methods_round2_20261203.py` |
| `quote_route` | QuoteRoute (additional) | MiniLM | `conflictqa/routes.py; policies/route_graph.py; cached_demo frozen selectors` |
| `complete_routes` | CompleteRoutes (additional) | MiniLM | `conflictqa/routes.py; policies/route_graph.py; cached_demo frozen selectors` |

```sh
python run.py generate --model m12 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-plain-full1100
python run.py generate --model m12 --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-madam-full1100
python run.py generate --model m12 --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-reflection-full1100
python run.py generate --model m12 --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-astute-full1100
python run.py generate --model m12 --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../m12-faithful-full1100
python run.py generate --model m12 --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-robust-full1100
python run.py generate --model m12 --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../m12-trust-full1100
python run.py generate --model m12 --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../m12-truthful-full1100
python run.py generate --model m12 --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-cards-full1100
python run.py generate --model m12 --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-memory_cards-full1100
python run.py generate --model m12 --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-scope_review-full1100
python run.py generate --model m12 --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-memory_guard-full1100
python run.py generate --model m12 --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../m12-cardinality_select-full1100
python run.py generate --model m12 --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../m12-review_control-full1100
python run.py generate --model m12 --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../m12-cardinality_review_control-full1100
python run.py generate --model m12 --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../m12-quote_route-full1100
python run.py generate --model m12 --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../m12-complete_routes-full1100
```

Full 13-method matrix (requires both CPU encoders and Truthful probability support):

```sh
python run.py generate --model m12 --method all --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --logprobs --max-calls 500000 --wall-seconds 604800 --output ../m12-all13-full1100
```

For a small selected question, use `--question-id ramdocs-0130-0c24f4852e8a --limit 1`; for a dataset use `--dataset RAMDocs`, `RGB` or `ConflictBank-500`. Omit `--limit` to select the whole requested dataset. Fresh QuoteRoute/CompleteRoutes require the same-model upstream drafts and a new graph call for each nonempty eligible candidate pool; graph errors retain the frozen anchor fallback and failed parents remain errors. These paths were checked against saved prompts/graphs and a local nonempty contract fixture, not with new GPU inference.

## Score a newly generated model run

```sh
python run.py score --run-dir ../m12-plain-full1100 --output ../m12-plain-full1100-scored
python run.py score --run-dir ../m12-quote_route-full1100 --method quote_route --output ../m12-quote-route-scored
```

Generation never reads labels. Post-hoc scoring uses the exact completed input/method matrix, includes errors/abstentions, and rejects missing cells. With default labels it requires the full frozen question/document contents, not just IDs. Custom inputs use `generate --input questions.json` and `score --run-dir RUN --labels labels.json --output NEW_DIR`; see the root README for schemas.

## A different checkpoint

Copy `configs/custom.example.json` to a location outside this directory. Set exact `served_model`, `revision`, `backend`, `context_tokens`, `thinking=false`, `tokenizer` and `tokenizer_revision`. A native profile needs `llamacpp://` plus its exact embedded tokenizer/GGUF identity. Example after editing the placeholders:

```sh
python run.py generate --model custom --model-config ../my-model.json --method plain --dataset RGB --limit 1 --base-url http://127.0.0.1:9000/v1 --tokenizer-dir /path/to/my-tokenizer --max-calls 10 --wall-seconds 600 --output ../my-model-one --dry-run
```

Remove `--dry-run` to execute only after preflight issues are resolved. Native profiles omit `--tokenizer-dir`. An arbitrary chat-only API cannot replace the native tokenizer/schema/logprob contracts. The CLI checks advertised aliases; operators must independently verify loaded checkpoint bytes and runtime compatibility.
