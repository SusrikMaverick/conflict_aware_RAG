# Capabilities and validation boundaries

| Mode | Supported selection | Requirements | Validation |
|---|---|---|---|
| List/help/verify | All 11 registered models, 13 main methods, two controls | Python standard library | CPU |
| Cached demo | Qwen3.5-35B, QuoteRoute/CompleteRoutes/Memory anchor; dataset/case display filter | Python standard library | Exact 180 ordered records, 60 questions, three fallbacks |
| Saved scoring | NeMo/Phi main 13 plus two explicit controls | Python standard library, included separate labels | Main 78 rows and matched 24 rows, all metrics |
| Generated-run scoring | Completed run's own model/method/ID manifest | Separate benchmark or explicit custom labels | Fixture posthoc scoring and incomplete-matrix rejection |
| Fresh Plain/MADAM/reflection/ASTUTE/Cards/Memory/Scope/Guard | Registered model or explicit custom identity | jsonschema; vLLM local tokenizer or native embedded tokenizer | Canonical workflows and nonempty protocol fixtures; no real GPU run |
| Fresh Faithful/Trust/Robust | Same above | Additional documented CPU NLP packages/assets/encoders; Faithful and Robust also need `python3 scripts/fetch_third_party.py` (repository root) | Existing algorithm source preserved; encoder boundary stubbed in new integration tests |
| Fresh Cardinality and expanded control | Same above, same-model Faithful parents | Faithful encoder dependencies and the fetched FaithfulRAG files | All frozen Phi candidate bindings and saved selector outcomes matched |
| Fresh Truthful | Native or vLLM returning OpenAI-shaped top_logprobs | Truthful dependencies, pinned local encoder, --logprobs | Transport probability shape + dispatch boundary; graph/entropy internals not newly certified |

No arbitrary chat-only backend, implicit downloads, model-server management, cache import/resume, fresh route graph generation or trained-checkpoint substitution is provided. Missing packages/resources cause an explicit preflight error. Request/schema failures are retained, never silently replaced with Plain or another method.

The source policies retain full original documents. Quotes prove source occurrence, not truth. Memory/agreement remain fallible; methods were developed on observed data. Listed-Wrong covers supplied wrong labels, not all factual errors. Lower wrong acceptance may accompany more abstention or lower recall. Controls and models are not pooled as equal-budget experiments.

Empty pools: Scope's original payload returns None, so its runner makes no model call and selects from an empty audit. The generic scope review similarly uses an empty selection. The accepted Phi Cardinality binding returns equal zero-request abstention for candidate/control, with uncertain mode for the candidate. The new binder retains those decisions and marks structural emptiness explicitly. Main nonempty Cardinality logic is unchanged. Scope/Cardinality stage token-limit failures remain failures; valid capped outputs in parent baseline workflows retain their original parsing rules.

Second-audit safeguards bind default benchmark evaluation to full frozen question/document content, require labels for every completed input before filtering, reserve dataset name All for the aggregate, and reject undocumented document fields. Static tokenizer/encoder checks support fast, vocabulary and SentencePiece tokenizers plus sharded encoder indexes. These are file-completeness checks, not loading or authentication of weights. Native template, tokenize and completion requests consistently use LOCAL_QA_API_KEY bearer authentication when supplied.

## Additional routes

`generate --method quote_route,complete_routes` regenerates same-model Plain, Faithful, Cards and Memory Cards, then runs the exact extracted graph definitions and frozen selectors. Their Faithful parent needs the fetched FaithfulRAG files. Routes stay outside `--method all` (the main 13). Post-hoc scoring accepts completed route runs. Tests matched 1,089 candidate/projection inputs and 1,026 saved graph prompt/schema/cap requests, reproduced 120 historical route selector records, and exercised a nonempty graph fixture with no network. This is CPU/source/contract evidence, not live model certification.
