# All model and method commands

These 187 commands cover every 11 registered model profiles × 17 selectable methods (13 main, two controls, two additional routes). Run from `conflict_aware_RAG/final_xiaoyi_implementation`. Each command selects all 1,100 frozen inputs. Every output directory must be new. Replace local paths and example endpoint ports with your actual snapshots and already running compatible service; the service must advertise that profile's configured alias. Model weights, tokenizer/encoder acquisition, separate client dependencies and capability limits are described in [Run commands](Run_Commands.md).

These are offline-validated command templates, not evidence of live inference for all combinations. Add `--dry-run` to inspect any command without network/model calls or writes. For a one-question smoke test change `--limit 1100` to `--limit 1` and use a different output directory. The finite 200,000-request / 604,800-second allowance avoids the 1,000-request default cap for multi-stage full-input runs; it is not a completion-time promise. Plain itself needs at most 1,100 logical requests. The main13 command is `--method all`; routes and controls require explicit selection.

## m12

Backend `llamacpp`, advertised alias `local-m12`.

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

## p14

Backend `llamacpp`, advertised alias `local-p14`.

```sh
python run.py generate --model p14 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-plain-full1100
python run.py generate --model p14 --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-madam-full1100
python run.py generate --model p14 --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-reflection-full1100
python run.py generate --model p14 --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-astute-full1100
python run.py generate --model p14 --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../p14-faithful-full1100
python run.py generate --model p14 --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-robust-full1100
python run.py generate --model p14 --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../p14-trust-full1100
python run.py generate --model p14 --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../p14-truthful-full1100
python run.py generate --model p14 --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-cards-full1100
python run.py generate --model p14 --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-memory_cards-full1100
python run.py generate --model p14 --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-scope_review-full1100
python run.py generate --model p14 --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-memory_guard-full1100
python run.py generate --model p14 --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../p14-cardinality_select-full1100
python run.py generate --model p14 --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../p14-review_control-full1100
python run.py generate --model p14 --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../p14-cardinality_review_control-full1100
python run.py generate --model p14 --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../p14-quote_route-full1100
python run.py generate --model p14 --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../p14-complete_routes-full1100
```

## g12

Backend `llamacpp`, advertised alias `local-g12`.

```sh
python run.py generate --model g12 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-plain-full1100
python run.py generate --model g12 --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-madam-full1100
python run.py generate --model g12 --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-reflection-full1100
python run.py generate --model g12 --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-astute-full1100
python run.py generate --model g12 --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../g12-faithful-full1100
python run.py generate --model g12 --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-robust-full1100
python run.py generate --model g12 --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../g12-trust-full1100
python run.py generate --model g12 --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../g12-truthful-full1100
python run.py generate --model g12 --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-cards-full1100
python run.py generate --model g12 --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-memory_cards-full1100
python run.py generate --model g12 --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-scope_review-full1100
python run.py generate --model g12 --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-memory_guard-full1100
python run.py generate --model g12 --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../g12-cardinality_select-full1100
python run.py generate --model g12 --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../g12-review_control-full1100
python run.py generate --model g12 --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../g12-cardinality_review_control-full1100
python run.py generate --model g12 --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../g12-quote_route-full1100
python run.py generate --model g12 --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../g12-complete_routes-full1100
```

## l8

Backend `llamacpp`, advertised alias `local-l8`.

```sh
python run.py generate --model l8 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-plain-full1100
python run.py generate --model l8 --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-madam-full1100
python run.py generate --model l8 --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-reflection-full1100
python run.py generate --model l8 --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-astute-full1100
python run.py generate --model l8 --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../l8-faithful-full1100
python run.py generate --model l8 --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-robust-full1100
python run.py generate --model l8 --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../l8-trust-full1100
python run.py generate --model l8 --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../l8-truthful-full1100
python run.py generate --model l8 --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-cards-full1100
python run.py generate --model l8 --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-memory_cards-full1100
python run.py generate --model l8 --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-scope_review-full1100
python run.py generate --model l8 --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-memory_guard-full1100
python run.py generate --model l8 --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../l8-cardinality_select-full1100
python run.py generate --model l8 --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../l8-review_control-full1100
python run.py generate --model l8 --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../l8-cardinality_review_control-full1100
python run.py generate --model l8 --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../l8-quote_route-full1100
python run.py generate --model l8 --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../l8-complete_routes-full1100
```

## d8

Backend `llamacpp`, advertised alias `local-deepseek-llama-8b`.

```sh
python run.py generate --model d8 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-plain-full1100
python run.py generate --model d8 --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-madam-full1100
python run.py generate --model d8 --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-reflection-full1100
python run.py generate --model d8 --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-astute-full1100
python run.py generate --model d8 --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../d8-faithful-full1100
python run.py generate --model d8 --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-robust-full1100
python run.py generate --model d8 --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../d8-trust-full1100
python run.py generate --model d8 --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../d8-truthful-full1100
python run.py generate --model d8 --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-cards-full1100
python run.py generate --model d8 --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-memory_cards-full1100
python run.py generate --model d8 --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-scope_review-full1100
python run.py generate --model d8 --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-memory_guard-full1100
python run.py generate --model d8 --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../d8-cardinality_select-full1100
python run.py generate --model d8 --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --max-calls 200000 --wall-seconds 604800 --output ../d8-review_control-full1100
python run.py generate --model d8 --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../d8-cardinality_review_control-full1100
python run.py generate --model d8 --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../d8-quote_route-full1100
python run.py generate --model d8 --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8738/v1 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../d8-complete_routes-full1100
```

## qwen3_32b

Backend `vllm`, advertised alias `qwen3_32b`.

```sh
python run.py generate --model qwen3_32b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-plain-full1100
python run.py generate --model qwen3_32b --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-madam-full1100
python run.py generate --model qwen3_32b --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-reflection-full1100
python run.py generate --model qwen3_32b --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-astute-full1100
python run.py generate --model qwen3_32b --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-faithful-full1100
python run.py generate --model qwen3_32b --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-robust-full1100
python run.py generate --model qwen3_32b --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-trust-full1100
python run.py generate --model qwen3_32b --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-truthful-full1100
python run.py generate --model qwen3_32b --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-cards-full1100
python run.py generate --model qwen3_32b --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-memory_cards-full1100
python run.py generate --model qwen3_32b --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-scope_review-full1100
python run.py generate --model qwen3_32b --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-memory_guard-full1100
python run.py generate --model qwen3_32b --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-cardinality_select-full1100
python run.py generate --model qwen3_32b --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-review_control-full1100
python run.py generate --model qwen3_32b --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-cardinality_review_control-full1100
python run.py generate --model qwen3_32b --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-quote_route-full1100
python run.py generate --model qwen3_32b --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen3_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen3_32b-complete_routes-full1100
```

## qwen35_35b

Backend `vllm`, advertised alias `qwen35_35b`.

```sh
python run.py generate --model qwen35_35b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-plain-full1100
python run.py generate --model qwen35_35b --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-madam-full1100
python run.py generate --model qwen35_35b --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-reflection-full1100
python run.py generate --model qwen35_35b --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-astute-full1100
python run.py generate --model qwen35_35b --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-faithful-full1100
python run.py generate --model qwen35_35b --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-robust-full1100
python run.py generate --model qwen35_35b --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-trust-full1100
python run.py generate --model qwen35_35b --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-truthful-full1100
python run.py generate --model qwen35_35b --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-cards-full1100
python run.py generate --model qwen35_35b --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-memory_cards-full1100
python run.py generate --model qwen35_35b --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-scope_review-full1100
python run.py generate --model qwen35_35b --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-memory_guard-full1100
python run.py generate --model qwen35_35b --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-cardinality_select-full1100
python run.py generate --model qwen35_35b --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-review_control-full1100
python run.py generate --model qwen35_35b --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-cardinality_review_control-full1100
python run.py generate --model qwen35_35b --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-quote_route-full1100
python run.py generate --model qwen35_35b --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen35_35b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen35_35b-complete_routes-full1100
```

## exaone_8b

Backend `vllm`, advertised alias `exaone_8b`.

```sh
python run.py generate --model exaone_8b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-plain-full1100
python run.py generate --model exaone_8b --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-madam-full1100
python run.py generate --model exaone_8b --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-reflection-full1100
python run.py generate --model exaone_8b --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-astute-full1100
python run.py generate --model exaone_8b --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-faithful-full1100
python run.py generate --model exaone_8b --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-robust-full1100
python run.py generate --model exaone_8b --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-trust-full1100
python run.py generate --model exaone_8b --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-truthful-full1100
python run.py generate --model exaone_8b --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-cards-full1100
python run.py generate --model exaone_8b --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-memory_cards-full1100
python run.py generate --model exaone_8b --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-scope_review-full1100
python run.py generate --model exaone_8b --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-memory_guard-full1100
python run.py generate --model exaone_8b --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-cardinality_select-full1100
python run.py generate --model exaone_8b --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-review_control-full1100
python run.py generate --model exaone_8b --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-cardinality_review_control-full1100
python run.py generate --model exaone_8b --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-quote_route-full1100
python run.py generate --model exaone_8b --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_8b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_8b-complete_routes-full1100
```

## exaone_32b

Backend `vllm`, advertised alias `exaone_32b`.

```sh
python run.py generate --model exaone_32b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-plain-full1100
python run.py generate --model exaone_32b --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-madam-full1100
python run.py generate --model exaone_32b --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-reflection-full1100
python run.py generate --model exaone_32b --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-astute-full1100
python run.py generate --model exaone_32b --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-faithful-full1100
python run.py generate --model exaone_32b --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-robust-full1100
python run.py generate --model exaone_32b --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-trust-full1100
python run.py generate --model exaone_32b --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-truthful-full1100
python run.py generate --model exaone_32b --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-cards-full1100
python run.py generate --model exaone_32b --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-memory_cards-full1100
python run.py generate --model exaone_32b --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-scope_review-full1100
python run.py generate --model exaone_32b --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-memory_guard-full1100
python run.py generate --model exaone_32b --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-cardinality_select-full1100
python run.py generate --model exaone_32b --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-review_control-full1100
python run.py generate --model exaone_32b --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-cardinality_review_control-full1100
python run.py generate --model exaone_32b --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-quote_route-full1100
python run.py generate --model exaone_32b --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/exaone_32b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../exaone_32b-complete_routes-full1100
```

## qwen25_7b

Backend `vllm`, advertised alias `qwen25_7b`.

```sh
python run.py generate --model qwen25_7b --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-plain-full1100
python run.py generate --model qwen25_7b --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-madam-full1100
python run.py generate --model qwen25_7b --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-reflection-full1100
python run.py generate --model qwen25_7b --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-astute-full1100
python run.py generate --model qwen25_7b --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-faithful-full1100
python run.py generate --model qwen25_7b --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-robust-full1100
python run.py generate --model qwen25_7b --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-trust-full1100
python run.py generate --model qwen25_7b --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-truthful-full1100
python run.py generate --model qwen25_7b --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-cards-full1100
python run.py generate --model qwen25_7b --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-memory_cards-full1100
python run.py generate --model qwen25_7b --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-scope_review-full1100
python run.py generate --model qwen25_7b --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-memory_guard-full1100
python run.py generate --model qwen25_7b --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-cardinality_select-full1100
python run.py generate --model qwen25_7b --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-review_control-full1100
python run.py generate --model qwen25_7b --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-cardinality_review_control-full1100
python run.py generate --model qwen25_7b --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-quote_route-full1100
python run.py generate --model qwen25_7b --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_7b --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_7b-complete_routes-full1100
```

## qwen25_32b_bf16

Backend `vllm`, advertised alias `qwen25_32b_bf16`.

```sh
python run.py generate --model qwen25_32b_bf16 --method plain --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-plain-full1100
python run.py generate --model qwen25_32b_bf16 --method madam --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-madam-full1100
python run.py generate --model qwen25_32b_bf16 --method reflection --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-reflection-full1100
python run.py generate --model qwen25_32b_bf16 --method astute --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-astute-full1100
python run.py generate --model qwen25_32b_bf16 --method faithful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-faithful-full1100
python run.py generate --model qwen25_32b_bf16 --method robust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-robust-full1100
python run.py generate --model qwen25_32b_bf16 --method trust --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-trust-full1100
python run.py generate --model qwen25_32b_bf16 --method truthful --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --logprobs --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-truthful-full1100
python run.py generate --model qwen25_32b_bf16 --method cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-cards-full1100
python run.py generate --model qwen25_32b_bf16 --method memory_cards --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-memory_cards-full1100
python run.py generate --model qwen25_32b_bf16 --method scope_review --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-scope_review-full1100
python run.py generate --model qwen25_32b_bf16 --method memory_guard --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-memory_guard-full1100
python run.py generate --model qwen25_32b_bf16 --method cardinality_select --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-cardinality_select-full1100
python run.py generate --model qwen25_32b_bf16 --method review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-review_control-full1100
python run.py generate --model qwen25_32b_bf16 --method cardinality_review_control --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-cardinality_review_control-full1100
python run.py generate --model qwen25_32b_bf16 --method quote_route --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-quote_route-full1100
python run.py generate --model qwen25_32b_bf16 --method complete_routes --dataset all --limit 1100 --base-url http://127.0.0.1:8721/v1 --tokenizer-dir /path/to/tokenizers/qwen25_32b_bf16 --encoder-dir /path/to/encoders --max-calls 200000 --wall-seconds 604800 --output ../qwen25_32b_bf16-complete_routes-full1100
```

