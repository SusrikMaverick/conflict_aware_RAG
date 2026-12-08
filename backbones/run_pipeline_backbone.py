"""Run Rick's Evidence-Map pipeline on a new backbone, comparable to Xiaoyi's baselines.

serve  start one vLLM server on the backbone's host and GPUs with its pinned launch
stop   stop that server (its own process group, nothing else)
run    --smoke, --smoke --replay, --repeat-check, then the full run and --replay
score  score the full records with the scorer behind the 75-row table

README.md has the exact commands and what each output file is.
"""

import argparse
import collections
import csv
import fcntl
import hashlib
import http.client
import importlib.util
import json
import math
import os
import pwd
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent


def setting(name):
    """The path an environment variable names; None when it is unset or empty."""
    value = os.environ.get(name)
    return Path(value) if value else None


# The team repo clone, whose pinned code is checked and loaded on import: nothing here
# runs without it.
REPO = setting("CONFLICT_AWARE_RAG")
if REPO is None:
    sys.exit(
        "set CONFLICT_AWARE_RAG to a clone of"
        " github.com/SusrikMaverick/conflict_aware_RAG (README.md, Settings)"
    )
SUPPLEMENT = REPO / "xiaoyi_2026-11-22_supplementary_code"
SOURCE = SUPPLEMENT / "source"
CORE = SOURCE / "deliverables/Conflict_QA_Submission_v7/code"
PIPELINE = REPO / "src/pipeline.py"
TEAMMATE_RUN = SOURCE / "work/teammate_run.py"
INPUTS = SOURCE / "planning/teammate_20261115/inputs.json"
BASELINE_PROMPT = (
    SOURCE / "materials/teammate_20261115/upstream/src/benchmark_ramdocs_baseline.py"
)
# The folder of the baseline runs (BASELINE_TREE, Xiaoyi He's course folder): on wolf,
# the vLLM 0.17.1 runtime and the EXAONE checkpoints; for reports/pair_baselines.py,
# the baseline records.
XIAOYI = setting("BASELINE_TREE")
# Where a backbone is served: its vLLM (None until `setting` names it) and that vLLM's
# version, the GPUs this runner may use there, the free memory a launch must leave on
# each of them, and the server environment it needs beyond ours.
RUNTIMES = {
    # The vLLM in the baseline tree, run read-only, with the server env of that tree's
    # work/queue_external_matrix.py; filled in below from BASELINE_TREE.
    "wolf": dict(
        setting="BASELINE_TREE",
        vllm=None,
        vllm_version="0.17.1",
        gpus=(1,),
        headroom_mib=4096,  # for the neighbours on GPU 1
        env={},
    ),
    # Our vLLM 0.32 (uv Python, which has its own headers). GPU 2 is not ours. A GPU
    # may be shared with another user's job if 16 GiB stay free for it. FlashInfer's
    # sampler is off: it compiles kernels at warmup, which needs nvcc and ninja, and
    # vLLM's PyTorch sampler needs neither. TensorRT-LLM's kernel JIT runs bare
    # `nvcc`, which beast's PATH lacks: CUDA's own comes first.
    "beast": dict(
        setting="BEAST_VLLM",
        vllm=setting("BEAST_VLLM"),
        vllm_version="0.32.0",
        gpus=(0, 1, 3),
        headroom_mib=16 * 1024,
        path_first="/usr/local/cuda/bin",
        env=dict(VLLM_USE_FLASHINFER_SAMPLER="0"),
    ),
}
if XIAOYI:
    RUNTIMES["wolf"].update(
        vllm=XIAOYI / ".backbone-venv/bin/vllm",
        env=dict(
            PYTHONPATH=str(XIAOYI / ".runtime/external-matrix-deps"),
            CPATH=":".join(
                str(XIAOYI / ".runtime/headers/usr/include" / sub)
                for sub in ("python3.12", "x86_64-linux-gnu/python3.12", "")
            ),
        ),
    )

RUN_PINS = {
    PIPELINE: "68ece570939e1c6fc5651c875da9c06c4abf6eb7dd9f9c844ef438be5e4acf85",
    TEAMMATE_RUN: "6625e6be1c7aff418ad84c2d35591d53ebbc505622b203cd5dda3f9894de5a5c",
    INPUTS: "7401ac20cca9546cbdd6d515c5b612850ac2c8c902707b52dff8623b03a23a29",
    BASELINE_PROMPT: "caf3ffdcfca1b7b17974d352413436872632ff8870b95b50b7bc1d490ecdf2ac",
}
EVALUATION, LABELS = CORE / "evaluation.py", CORE / "data/evaluation.json"
METRICS, LEGACY = CORE / "src/metrics.py", CORE / "src/legacy_evaluation.py"
TABLE = SUPPLEMENT / "run.py"  # the script that rebuilds the 75-row table
SCORE_PINS = {
    EVALUATION: "78269824e81c210b38726db8e00ca73ca168646bcd6177acf0d9cc847006ed3a",
    METRICS: "60cea1cfd4879269a0f10c6392c5d8af0ac89539664d3c80afb1aeb069ee66e6",
    LEGACY: "a2498ad6c1f36063d6689e8b045e854557f017ff1e20475864d15f483eec7ce7",
    LABELS: "27d37dd33dac71cbf00c024755fbd9c6c1c14cbb3eafeb9814b3ab4169ca0edf",
    TABLE: "e9342c66df3d7acee471ad3bda00024f3281ffe808cd1db610503928162f12f2",
}
# The checkpoint files the protocol digest hashes for EXAONE and the Qwen2.5-7B rows;
# later backbones add the template and generation files they ship (digest_files).
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "config.json")
# What a scored row must say about how its backbone was run (score --limitation).
LIMITATION = (
    "Pipeline rerun under this backbone's baseline serving flags (max-num-seqs 4); "
    "the Qwen2.5-7B pipeline rows were served one request at a time; "
    "batched replies depend on batch composition, so these records reproduce "
    "from the request cache, not by re-querying"
)
QWEN_CALIBRATION = (
    "Calibration rerun of the Qwen2.5-7B pipeline rows with their launch (bf16, one "
    "request at a time) on vLLM 0.32 with transformers 5.19 on one H200; the rows "
    "themselves ran on vLLM 0.17.1 with transformers 4.57.6 on L40S"
)
BEAST_LIMITATION = (
    "Pipeline only, with no external baselines on this backbone; vLLM 0.32 with "
    "transformers 5.19 on H200, where the 75-row table's rows ran on vLLM 0.17.1 on "
    "L40S; served up to 4 requests at a time (the Qwen2.5-7B pipeline rows: one at a "
    "time), so replies depend on batch composition and these records reproduce from "
    "the request cache, not by re-querying"
)
# Backbones with Xiaoyi's external baselines (her analysis/external_matrix_20261124/
# Model_Method_Matrix.csv), whose pipeline rows are paired with those. Each entry adds
# its kernels; score adds how many requests the full run sent at a time, beside her
# client's (the entry's baseline_workers).
PAIRED_LIMITATION = (
    "Pipeline on vLLM 0.32 (V2 model runner) on one H200, with torch 2.13.0+cu130, "
    "Triton 3.7.1 and transformers 5.19 per "
    "docs/2026-11-29/cse576-results/beast-env-versions.txt (read after the run, on "
    "2026-11-30, dist-info dated 2026-11-20); these rows are paired with her "
    "external_matrix_20261124 baselines on this backbone, served by vLLM 0.17.1 (V1 "
    "model runner, torch 2.10.0+cu128, Triton 3.6.0, transformers 4.57.6) on one L40S "
    "from the same checkpoint revision with the same launch flags (max-num-seqs 8) "
    "apart from name, port, memory share and kernel-selection flags; every kernel thus "
    "ran as a different build on a different GPU, even within a shared kernel family, "
    "and the V2 model runner applied the repetition penalty and greedy argmax in "
    "Triton kernels, where hers used 0.17.1's penalty op and torch argmax (the same "
    "penalty rule in different code); this table's other rows with this label come "
    "from an earlier run of hers (backbones_20261113: max-num-seqs 16, with async "
    "scheduling on and prefix caching on for Qwen3-32B and off for Qwen3.5, both at "
    "vLLM's defaults); batched replies depend on batch composition (the Qwen2.5-7B "
    "pipeline rows: one request at a time), so these records reproduce from the "
    "request cache, not by re-querying"
)
# From Xiaoyi's course tree: planning/external_matrix_20261124/protocol.json (name,
# revision, dtype) and work/queue_external_matrix.py (EXAONE: max-num-seqs 4, 8192
# batched tokens, no async scheduling, remote code).
BACKBONES = {
    "exaone_8b": dict(
        name="EXAONE-3.5-7.8B-Instruct-AWQ",
        revision="f2699f35d5b4ba511ab93826c22bd07370296b5c",
        runtime="wolf",
        dtype="half",
        max_num_seqs=4,
        trust_remote_code=True,
        batched_tokens=8192,
        flags=["--no-async-scheduling"],
        tp=(1,),
        digest_files=TOKENIZER_FILES,
        limitation=LIMITATION,
    ),
    "exaone_32b": dict(
        name="EXAONE-3.5-32B-Instruct-AWQ",
        revision="2d17ab13e643762a9ae755d03eae84759e32777d",
        runtime="wolf",
        dtype="half",
        max_num_seqs=4,
        trust_remote_code=True,
        batched_tokens=8192,
        flags=["--no-async-scheduling"],
        tp=(1,),
        digest_files=TOKENIZER_FILES,
        limitation=LIMITATION,
    ),
    # The checkpoint behind the Qwen2.5-7B pipeline rows (revision and file hashes in
    # their protocol.json), served as those rows were (work/teammate_queue.py in
    # Xiaoyi's course tree): bf16, one request at a time, 4096 batched tokens, and
    # async scheduling left at vLLM's default, which is on in 0.17.1 and in 0.32.
    "qwen25_7b": dict(
        name="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=1,
        trust_remote_code=False,
        batched_tokens=4096,
        flags=[],
        tp=(1,),
        digest_files=TOKENIZER_FILES,
        limitation=QWEN_CALIBRATION,
    ),
    # Later backbones on beast: EXAONE's batched launch in bf16 with the server's
    # tokenizer mode stated, on one GPU or with tensor parallelism on two where the
    # weights need it.
    "llama33_70b_fp8": dict(
        name="RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
        revision="f50dbad2c84590ca17dc51e207c34321b65ff14b",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=4,
        trust_remote_code=False,
        batched_tokens=8192,
        flags=["--no-async-scheduling"],
        tp=(1, 2),
        tokenizer_mode="hf",
        digest_files=TOKENIZER_FILES
        + ("generation_config.json", "special_tokens_map.json"),
        limitation=BEAST_LIMITATION,
    ),
    "gemma4_31b": dict(
        name="google/gemma-4-31B-it",
        revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=4,
        trust_remote_code=False,
        batched_tokens=8192,
        flags=["--no-async-scheduling", "--language-model-only"],
        tp=(1, 2),
        tokenizer_mode="hf",
        digest_files=TOKENIZER_FILES
        + ("generation_config.json", "chat_template.jinja"),
        limitation=BEAST_LIMITATION,
    ),
    # Mistral format: the HF config names an architecture vLLM 0.32 lacks, and the HF
    # template adds a 525-token Le Chat system prompt that mistral mode leaves out.
    "mistral_small4_119b": dict(
        name="mistralai/Mistral-Small-4-119B-2603",
        revision="a11f36bebf709121056b1dbcc943d1c6afbe494d",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=4,
        trust_remote_code=False,
        batched_tokens=8192,
        flags=[
            "--no-async-scheduling",
            "--config-format",
            "mistral",
            "--load-format",
            "mistral",
        ],
        tp=(2,),
        tokenizer_mode="mistral",
        digest_files=TOKENIZER_FILES
        + (
            "generation_config.json",
            "chat_template.jinja",
            "tekken.json",
            "params.json",
        ),
        limitation=BEAST_LIMITATION,
    ),
    # No chat template: vLLM's own encoder renders the prompt (thinking off). Its first
    # launch may compile kernels for 10-20 min, hence the longer wait.
    "deepseek_v4_flash": dict(
        name="deepseek-ai/DeepSeek-V4-Flash-0731",
        revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=4,
        trust_remote_code=False,
        batched_tokens=8192,
        flags=["--no-async-scheduling"],
        tp=(2,),
        tokenizer_mode="deepseek_v4",
        digest_files=TOKENIZER_FILES + ("generation_config.json",),
        limitation=BEAST_LIMITATION,
        ready_seconds=3600,
    ),
    # Xiaoyi's two external-matrix Qwen backbones (her keys), from the hub snapshots of
    # her revisions, with her launches (planning/external_matrix_20261124/
    # qwen3_32b_engine_launch.json and qwen35_35b_engine_launch.json in her course
    # tree): bf16, max-num-seqs 8, 8192 batched tokens, no async scheduling, no
    # remote code, vLLM's default tokenizer mode, one GPU. Deviations: the beast
    # runtime (vLLM 0.32 on H200, its server env) where hers was vLLM 0.17.1 on L40S;
    # our name, port and memory share; and kernel-selection flags (approved before the
    # runs) where a flag brings back a kernel family hers used that vLLM 0.32 on sm90
    # would not pick.
    # Each limitation names the kernels that still differ. A flag could also pin
    # attention, and by choice does not: FlashAttention 2 in both her server logs
    # (logs/external_matrix_server_qwen3_32b_engine.log and
    # logs/external_matrix_server_qwen35_35b_engine.log in her course tree), 3 in
    # 0.32 on sm90 (vllm/v1/attention/backends/fa_utils.py:99-101) unless
    # --attention-config sets flash_attn_version (vllm/config/attention.py:57).
    # Here AWQ ran on Marlin in hers (her Qwen3-32B server log); 0.32 would take
    # Machete (vllm/model_executor/kernels/linear/__init__.py:523-532).
    "qwen3_32b": dict(
        name="Qwen/Qwen3-32B-AWQ",
        revision="0499c3ac83fdef8810b907a23894ba91e95eddd8",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=8,
        trust_remote_code=False,
        batched_tokens=8192,
        flags=["--no-async-scheduling", "--linear-backend", "marlin"],
        tp=(1,),
        digest_files=TOKENIZER_FILES + ("generation_config.json",),
        limitation=PAIRED_LIMITATION
        + (
            "; on this server 7 of 76 identical requests got a different reply when "
            "sent one at a time than when sent up to 8 at a time, and 1 of 18 smoke "
            "records rerun in the full run got a different final answer, with answer "
            "match unchanged; kernels: AWQ linear layers on Marlin, the family hers "
            "used (--linear-backend marlin, where vLLM 0.32 would take Machete), but in "
            "vLLM 0.32's version of it: a GEMM op without 0.17.1's g_idx, perm and "
            "is_k_full arguments, a lock workspace sized for 4 blocks per SM where "
            "0.17.1's was sized for 1, and a different repack (AWQ to a GPTQ-like "
            "layout, then gptq_marlin_repack, where hers ran awq_marlin_repack); "
            "attention on FlashAttention 3, hers on FlashAttention 2"
        ),
        # Her client's requests at a time (planning/external_matrix_20261124/
        # protocol.json and work/external_matrix.py in her course tree).
        baseline_workers=8,
    ),
    # Hers adds --quantization moe_wna16 --language-model-only (text only). Kernels,
    # with 0.17.1's paths under her .backbone-venv:
    # - Int4 routed experts: hers called fused_experts (0.17.1 layers/quantization/
    #   moe_wna16.py:365-390), which runs CUDA moe_wna16_gemm while tokens x top-k 8 /
    #   256 experts <= 6, so in every step of at most 192 tokens (each decode-only
    #   step), and Triton above (layers/fused_moe/fused_moe.py:866-897, 1215-1223).
    #   The MoE line of her server log, in her course tree
    #   (logs/external_matrix_server_qwen35_35b_engine.log), is the config lookup
    #   both paths run. No 0.32 backend has that split: --moe-backend triton runs
    #   Triton in every step (layers/fused_moe/experts/triton_moe.py:755-805); the
    #   default, Humming (layers/fused_moe/oracle/int_wna16.py:126-143), matches
    #   neither.
    # - GDN prefill: FLA Triton in hers (0.17.1 takes FlashInfer only on sm90:
    #   models/qwen3_next.py:156-162); 0.32 on sm90 would take FlashInfer (layers/
    #   mamba/gdn/qwen_gdn_linear_attn.py:171-189), hence --gdn-prefill-backend triton.
    # - GDN decode: in decode-only steps hers ran fused_gdn_gating, then
    #   fused_recurrent_gated_delta_rule (0.17.1 models/qwen3_next.py:734, 795-811);
    #   in steps with any prefill its decode tokens went through the chunk kernel
    #   (:774-790). 0.32 runs its fused recurrent kernels for decode tokens in every
    #   step (qwen_gdn_linear_attn.py:1368-1380, 1566-1590, 1766-1777), and no
    #   setting brings hers back.
    "qwen35_35b": dict(
        name="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
        revision="3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b",
        runtime="beast",
        dtype="bfloat16",
        max_num_seqs=8,
        trust_remote_code=False,
        batched_tokens=8192,
        flags=[
            "--no-async-scheduling",
            "--quantization",
            "moe_wna16",
            "--language-model-only",
            "--moe-backend",
            "triton",
            "--gdn-prefill-backend",
            "triton",
        ],
        tp=(1,),
        digest_files=TOKENIZER_FILES
        + ("generation_config.json", "chat_template.jinja"),
        limitation=PAIRED_LIMITATION
        + (
            "; on this server 15 of 81 identical requests got a different reply when "
            "sent one at a time than when sent up to 8 at a time, and 0 of 18 smoke "
            "records rerun in the full run got a different final answer; kernels: int4 "
            "experts on Triton in every step (--moe-backend triton, where vLLM 0.32 "
            "would take Humming), where hers ran CUDA moe_wna16_gemm in steps of at "
            "most 192 tokens (every decode-only step) and Triton above, a split no vLLM "
            "0.32 MoE backend offers; GDN prefill on the FLA Triton chunk kernel, the "
            "family hers used (--gdn-prefill-backend triton, where vLLM 0.32 would take "
            "FlashInfer), but from vLLM 0.32's revised FLA code, which normalizes q and "
            "k in a fused prep kernel (with the conv split and gating) rather than "
            "inside the chunk step; GDN decode tokens on vLLM 0.32's fused recurrent "
            "kernels in every step, where hers ran 0.17.1's gating and recurrent pair "
            "only in decode-only steps and sent decode tokens that shared a step with a "
            "prefill through the chunk kernel, with no setting to bring hers back; "
            "attention (10 of 40 layers) on FlashAttention 3, hers on FlashAttention 2"
        ),
        baseline_workers=8,
    ),
}
PREFIX = "pipeline-"  # no served name in Xiaoyi's work/*.py or *.sh starts with it
# Every port in Xiaoyi's work/*.py and work/*.sh: 8576-8725 and a few beyond.
XIAOYI_PORTS = set(range(8576, 8726)) | {8776, 8800, 8876, 8976, 8978}
CONTEXT = 32768
SEED = 576
TOP_P = 1.0
ENABLE_THINKING = False
READY_SECONDS = 1200
DATASETS = {"ramdocs": "ramdocs-", "rgb": "rgb-", "cb": "cb-"}
# Smoke readiness problems a full run may go ahead with, by a decision recorded in its
# receipts (model behaviour, not wiring). runtime_errors,
# replies_not_all_fresh_from_this_server and repeat_changed can never be accepted.
ACCEPTABLE = (
    "over_3pct_calls_capped",
    "over_3pct_replies_unreadable",
    "over_15pct_cards_dropped",
    "over_10pct_text_grouping_fallback",
)


class Refuse(Exception):
    """A guard failed before any work started."""


class Abort(Exception):
    """The whole run stops: wrong server or tokenizer, no server, or a broken cache."""


class RequestFailed(RuntimeError):
    """The server answered with an HTTP error. Its receipt is kept; never retried."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_pins(pins):
    changed = [str(path) for path, sha in pins.items() if sha256(path) != sha]
    if changed:
        raise Refuse(f"pinned files changed: {changed}")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Imported unchanged: the 7B run's glue and gates, and Rick's pipeline (both pinned).
# No bytecode is written beside teammate sources, here or when score imports CORE.
sys.dont_write_bytecode = True
check_pins({PIPELINE: RUN_PINS[PIPELINE], TEAMMATE_RUN: RUN_PINS[TEAMMATE_RUN]})
TEAMMATE = load_module("teammate_run", TEAMMATE_RUN)
RICK = load_module("rick_pipeline", PIPELINE)
digest, save, METHODS = TEAMMATE.digest, TEAMMATE.save, TEAMMATE.METHODS


def load_inputs():
    return json.loads(INPUTS.read_text())


def select_rows(rows, datasets, limit):
    """Rows of the named datasets in input order; with a limit, the first of each."""
    taken, picked = collections.Counter(), []
    for row in rows:
        name = next(n for n, p in DATASETS.items() if row["question_id"].startswith(p))
        if name in datasets and (limit is None or taken[name] < limit):
            taken[name] += 1
            picked.append(row)
    return picked


# ---- Identity: names, ports, revisions, launch flags ----


def check_name_and_port(served, port):
    if not re.fullmatch(rf"{PREFIX}[A-Za-z0-9_.-]+", served):
        raise Refuse(f"served name {served!r} must start with {PREFIX!r}")
    if port in XIAOYI_PORTS:
        raise Refuse(f"port {port} is one of Xiaoyi's; use 8732 or 8733")


def hub_repo(model_path):
    """The repo id of a hub-cache snapshot dir (models--org--name/snapshots/<commit>);
    None for any other dir."""
    path = Path(model_path)
    cache = path.parent.parent.name
    if path.parent.name == "snapshots" and cache.startswith("models--"):
        return cache[len("models--") :].replace("--", "/")
    return None


def hf_revision(model_path):
    """The commit the checkpoint was downloaded at: a hub-cache snapshot's dir name,
    else line 1 of the HF metadata that `hf download --local-dir` writes."""
    if hub_repo(model_path):
        return Path(model_path).name
    metadata = Path(model_path) / ".cache/huggingface/download/config.json.metadata"
    return metadata.read_text().splitlines()[0]


def backbone_key(model_path):
    """A hub-cache snapshot is pinned by its repo id, a local-dir copy by its dir
    name."""
    name = hub_repo(model_path) or Path(model_path).name
    for key, backbone in BACKBONES.items():
        if backbone["name"] == name:
            return key
    raise Refuse(f"{model_path} is not a pinned backbone")


def runtime(model_path):
    return RUNTIMES[BACKBONES[backbone_key(model_path)]["runtime"]]


def configured(place):
    """The runtime of host `place`, refused unless its setting has named its vLLM."""
    found = RUNTIMES[place]
    if found["vllm"] is None:
        raise Refuse(
            f"set {found['setting']}: no vLLM on {place} (README.md, Settings)"
        )
    return found


def client_mode(model_path):
    """The client tokenizer's mode: the server's, or hf where vLLM picks the mode."""
    return BACKBONES[backbone_key(model_path)].get("tokenizer_mode") or "hf"


def sends_template_kwargs(model_path):
    """vLLM 0.32 answers 400 to chat_template_kwargs for a Mistral tokenizer
    (vllm/tokenizers/mistral.py:146); there thinking stays off through
    mistral_common's default reasoning_effort "none"."""
    return client_mode(model_path) != "mistral"


def check_revision(model_path, revision):
    pinned = BACKBONES[backbone_key(model_path)]["revision"]
    found = hf_revision(model_path)
    if not revision == found == pinned:
        raise Refuse(
            f"revision {revision}: checkpoint has {found}, the entry pins {pinned}"
        )


def server_argv(
    served, model_path, port, util, dtype, max_num_seqs, trust_remote_code, tp=1
):
    """The backbone's pinned launch (EXAONE: Xiaoyi's, from her course tree's
    work/queue_external_matrix.py) on `tp` GPUs; ours in name, port, memory share."""
    backbone = BACKBONES[backbone_key(model_path)]
    vllm = RUNTIMES[backbone["runtime"]]["vllm"]
    argv = [str(vllm), "serve", str(model_path), "--served-model-name", served]
    argv += ["--host", "127.0.0.1", "--port", str(port), "--dtype", dtype]
    argv += ["--max-model-len", str(CONTEXT), "--gpu-memory-utilization", str(util)]
    argv += ["--max-num-seqs", str(max_num_seqs)]
    argv += ["--max-num-batched-tokens", str(backbone["batched_tokens"])]
    argv += ["--enforce-eager", "--generation-config", "vllm", "--seed", str(SEED)]
    argv += ["--no-enable-prefix-caching", *backbone["flags"]]
    if backbone.get("tokenizer_mode"):
        argv += ["--tokenizer-mode", backbone["tokenizer_mode"]]
    if tp > 1:
        argv += ["--tensor-parallel-size", str(tp)]
    return argv + ["--trust-remote-code"] * trust_remote_code


def flag(argv, name):
    return argv[argv.index(name) + 1]


def tensor_parallel(argv):
    if "--tensor-parallel-size" not in argv:
        return 1
    return int(flag(argv, "--tensor-parallel-size"))


def shebang(path):
    """The interpreter the kernel puts before a script's argv in /proc/<pid>/cmdline."""
    with open(path, "rb") as f:
        first = f.readline()
    return first[2:].decode().split() if first.startswith(b"#!") else []


def server_record(pid, argv, gpus):
    """What server.json holds: the process to recognise and the launch to rebuild."""
    return dict(
        pid=pid,
        argv=argv,
        cmdline=shebang(argv[0]) + argv,
        gpus=list(gpus),
        served_name=flag(argv, "--served-model-name"),
        model_path=argv[2],
        port=int(flag(argv, "--port")),
        gpu_memory_utilization=float(flag(argv, "--gpu-memory-utilization")),
    )


def check_flags(argv):
    """The launch equals the backbone's pinned one except name, port, memory share,
    on one of its pinned tensor-parallel sizes."""
    key = backbone_key(argv[2])
    pinned = BACKBONES[key]
    try:
        free = [flag(argv, n) for n in ("--served-model-name", "--port")]
        util = float(flag(argv, "--gpu-memory-utilization"))
        tp = tensor_parallel(argv)
    except (ValueError, IndexError) as exc:
        raise Refuse(f"unreadable server flags: {exc}")
    if tp not in pinned["tp"]:
        raise Refuse(f"server flags differ from the {key} launch: tensor parallel {tp}")
    want = server_argv(
        free[0],
        argv[2],
        free[1],
        util,
        pinned["dtype"],
        pinned["max_num_seqs"],
        pinned["trust_remote_code"],
        tp,
    )
    if argv != want:
        differ = sorted(set(argv) ^ set(want))
        raise Refuse(f"server flags differ from the pinned {key} launch: {differ}")


def masked(argv):
    """argv with the resource-only values (port, memory share) blanked."""
    argv = list(argv)
    for name in ("--port", "--gpu-memory-utilization"):
        argv[argv.index(name) + 1] = "<resource>"
    return argv


def installed_vllm_version(vllm):
    found = sorted(vllm.parents[1].glob("lib/python*/site-packages/vllm-*.dist-info"))
    if len(found) != 1:
        raise Refuse(f"cannot tell which vLLM is installed beside {vllm}")
    return found[0].name[len("vllm-") : -len(".dist-info")]


def build_protocol(server, tokenizer, revision):
    """Everything that can change a reply or a decision; resource settings left out."""
    files = BACKBONES[backbone_key(tokenizer)]["digest_files"]
    hashes = {name: sha256(Path(tokenizer) / name) for name in files}
    vllm = runtime(server["model_path"])["vllm"]
    return dict(
        pipeline_sha256=sha256(PIPELINE),
        teammate_run_sha256=sha256(TEAMMATE_RUN),
        inputs_sha256=sha256(INPUTS),
        backbone=dict(
            served_name=server["served_name"],
            model_path=str(Path(server["model_path"]).resolve()),
            revision=revision,
            tokenizer_sha256=hashes,
        ),
        runtime=dict(vllm_binary=str(vllm), vllm_version=installed_vllm_version(vllm)),
        server_argv_masked=masked(server["argv"]),
        decoding=dict(top_p=TOP_P, seed=SEED, enable_thinking=ENABLE_THINKING),
        mode="forced",
        context_limit=CONTEXT,
    )


# ---- Tokenizer and transport ----


class VllmTokenizer:
    """vLLM's own tokenizer for a server in mistral or deepseek_v4 tokenizer mode,
    called as that server's renderer calls it (vllm/renderers/mistral.py:76 and
    deepseek_v4.py:55 at 0.32.0), with the chat endpoint's template kwargs (vllm/
    entrypoints/openai/chat_completion/protocol.py:621, unset ones dropped)."""

    def __init__(self, path, mode):
        from vllm.tokenizers import get_tokenizer

        self.mode, self.tokenizer = mode, get_tokenizer(str(path), tokenizer_mode=mode)

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, return_dict, enable_thinking
    ):
        if not tokenize:
            raise ValueError("the server renders token ids, never text")
        kwargs = dict(add_generation_prompt=add_generation_prompt)
        kwargs.update(continue_final_message=False, return_dict=return_dict)
        if self.mode != "mistral":  # a mistral request carries no template kwargs
            kwargs.update(enable_thinking=enable_thinking)
        if self.mode == "deepseek_v4":
            kwargs.update(conversation=messages, messages=messages)
            return self.tokenizer.apply_chat_template(**kwargs)
        return self.tokenizer.apply_chat_template(messages, **kwargs)


def load_tokenizer(path, mode="hf"):
    """The client tokenizer for a server in tokenizer mode `mode`."""
    if mode != "hf":
        return VllmTokenizer(path, mode)
    from transformers import PreTrainedTokenizerFast

    # The checkpoint's own tokenizer.json, as the server (transformers 4.57.6) reads it.
    # transformers 5.5's GPT2Tokenizer rebuilds EXAONE's without its NFKC normalizer.
    return PreTrainedTokenizerFast.from_pretrained(str(path), local_files_only=True)


def chat_ids(tokenizer, messages):
    """The prompt's token ids; return_dict=False keeps them flat under transformers 5."""
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=ENABLE_THINKING,
    )
    ids = list(ids)
    if not all(type(i) is int for i in ids):
        raise Abort("the tokenizer did not return a flat list of token ids")
    return ids


def reply(response):
    """What Rick's pipeline reads (pipeline.py:348-360), as teammate_run.py:81-83."""
    choice, usage = response["choices"][0], response["usage"]
    return dict(
        text=choice["message"]["content"] or "",
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        finish_reason=choice["finish_reason"],
    )


def failure(receipt):
    """One message for a fresh failure and for its kept receipt, so replays match."""
    return (
        f"request failed, never retried (receipt {receipt['key']}): {receipt['error']}"
    )


class Transport:
    """A run's link to the server, shared by all questions: tokenizer, request cache
    (requests/<key>.json) and failure receipts (request_failures/<key>.json)."""

    def __init__(
        self, *, served, port, tokenizer, revision, protocol, directory, replay=False
    ):
        self.served, self.port, self.tokenizer = served, port, tokenizer
        self.revision, self.protocol, self.replay = revision, protocol, replay
        self.requests = Path(directory) / "requests"
        self.failures = Path(directory) / "request_failures"
        self.lock, self.token_lock = threading.Lock(), threading.Lock()
        self.key_locks, self.fresh, self.models = {}, [], set()
        self.template_kwargs = True  # see sends_template_kwargs

    def request(self, payload):
        """(key, result) for one payload, from the cache or else from the server."""
        with self.token_lock:
            ids = chat_ids(self.tokenizer, payload["messages"])
        if len(ids) + payload["max_tokens"] > CONTEXT:
            raise ValueError("context_overflow: no input truncation permitted")
        key = digest(
            {"revision": self.revision, "protocol": self.protocol, "payload": payload}
        )
        with self.lock:
            key_lock = self.key_locks.setdefault(key, threading.Lock())
        with key_lock:
            path = self.requests / f"{key}.json"
            if path.exists():
                record = json.loads(path.read_text())
                return key, self.verified(record, key, payload, ids)
            receipt = self.failures / f"{key}.json"
            if receipt.exists():
                raise RequestFailed(failure(json.loads(receipt.read_text())))
            if self.replay:
                raise Abort(f"replay request absent: {key}")
            record = self.fetch(key, payload, ids)
            save(path, record)
            with self.lock:
                self.fresh.append(key)
                self.models.add(record["response"]["model"])
            return key, record["result"]

    def fetch(self, key, payload, ids):
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        start = time.monotonic()
        try:
            data = json.dumps(payload).encode()
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=1800) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            receipt = dict(
                key=key,
                request=payload,
                prompt_token_ids=ids,
                model_revision=self.revision,
                protocol=self.protocol,
                error=repr(exc),
                body=exc.read().decode(errors="replace"),
            )
            save(self.failures / f"{key}.json", receipt)
            raise RequestFailed(failure(receipt)) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise Abort(f"server unreachable on port {self.port}: {exc!r}") from exc
        try:
            response = json.loads(body)
            result = reply(response)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise Abort(f"unreadable server reply: {exc!r}") from exc
        if response.get("model") != self.served:
            model = response.get("model")
            raise Abort(f"the server answered as model {model!r}, not {self.served!r}")
        if result["prompt_tokens"] != len(ids):
            raise Abort(
                f"the server counted {result['prompt_tokens']} prompt tokens,"
                f" the local tokenizer {len(ids)}"
            )
        return dict(
            key=key,
            request=payload,
            response=response,
            prompt_token_ids=ids,
            model_revision=self.revision,
            protocol=self.protocol,
            result=result,
            seconds=time.monotonic() - start,
        )

    def verified(self, record, key, payload, ids):
        """A cached record checked field by field; any difference stops the run."""
        response = record.get("response") or {}
        checks = dict(
            key=record.get("key") == key,
            request=record.get("request") == payload,
            prompt_token_ids=record.get("prompt_token_ids") == ids,
            model_revision=record.get("model_revision") == self.revision,
            protocol=record.get("protocol") == self.protocol,
            model=response.get("model") == self.served,
        )
        try:
            checks["result"] = reply(response) == record.get("result")
        except (KeyError, IndexError, TypeError):
            checks["result"] = False
        wrong = [name for name, ok in checks.items() if not ok]
        if wrong:
            raise Abort(f"cache record {key} does not match on {wrong}")
        return record["result"]


class QuestionClient:
    """The `llm` Rick's pipeline calls for one question: call(messages, **decoding)."""

    def __init__(self, transport):
        self.transport, self.keys = transport, []

    def call(self, messages, **kwargs):
        extra = kwargs.pop("extra_body", {})
        payload = dict(
            model=self.transport.served,
            messages=messages,
            top_p=TOP_P,
            seed=SEED,
            **kwargs,
            **extra,
        )
        if self.transport.template_kwargs:
            payload["chat_template_kwargs"] = {"enable_thinking": ENABLE_THINKING}
        key, result = self.transport.request(payload)
        self.keys.append(key)
        return result


# ---- Questions ----


def answer(row, method, transport):
    """One question's record: the 7B fields (teammate_run.py:173-178) plus who
    answered it."""
    client = QuestionClient(transport)
    record = dict(
        question_id=row["question_id"], method=method, input_sha256=digest(row)
    )
    try:
        record.update(TEAMMATE.compute(RICK, client, row, method))
    except Abort:
        raise
    except Exception as exc:  # the question fails, the run goes on (as the 7B run)
        record.update(status="error", accepted_answers=[], error=repr(exc))
    record.update(
        request_count=len(client.keys),
        backbone=transport.served,
        model_revision=transport.revision,
        protocol=transport.protocol,
        request_keys=client.keys,
    )
    return record


def run_questions(rows, method, transport, directory, workers, replay=False):
    """Answer `rows` on `workers` threads. A saved record is reused only if it is
    this run's; in replay every record must come out identical."""
    directory = Path(directory)
    mine = (transport.served, transport.revision, transport.protocol)

    def one(row):
        dest = directory / "questions" / f"{row['question_id']}.json"
        if dest.exists() and not replay:
            old = json.loads(dest.read_text())
            found = (
                old.get("backbone"),
                old.get("model_revision"),
                old.get("protocol"),
            )
            if old.get("input_sha256") != digest(row) or found != mine:
                raise Abort(f"{dest} is not this run's record; not reusing it")
            return old
        record = answer(row, method, transport)
        if replay:
            if not dest.exists() or json.loads(dest.read_text()) != record:
                raise Abort(f"replay mismatch: {row['question_id']}")
        else:
            save(dest, record)
        return record

    pool = ThreadPoolExecutor(workers)
    try:
        futures = [pool.submit(one, row) for row in rows]
        records = []
        for i, future in enumerate(futures, 1):
            records.append(future.result())
            status = records[-1]["status"]
            print(f"{directory.parent.name} {method}: {i}/{len(rows)} | {status}")
        return records
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


# ---- Server process ----


def proc_info(pid):
    """(argv, environment, owner uid) of a live process, read from /proc."""
    base = Path(f"/proc/{pid}")
    try:
        argv = base.joinpath("cmdline").read_bytes().split(b"\0")[:-1]
        environ = base.joinpath("environ").read_bytes().split(b"\0")
        uid = base.stat().st_uid
    except OSError as exc:
        raise Refuse(f"server process {pid} cannot be read: {exc}")
    env = dict(
        item.decode(errors="replace").split("=", 1) for item in environ if b"=" in item
    )
    return [a.decode(errors="replace") for a in argv], env, uid


def group_members(pgid):
    """(pid, uid) of every live process in process group `pgid`; zombies left out."""
    members = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text, uid = stat.read_text(), stat.parent.stat().st_uid
        except OSError:
            continue
        fields = text[text.rindex(")") + 2 :].split()
        if fields[0] != "Z" and int(fields[2]) == pgid:
            members.append((int(stat.parent.name), uid))
    return members


def check_server(server, served, tokenizer, port, read_proc=proc_info):
    """Before any chat call: the recorded process is ours, sees exactly its recorded
    GPUs (allowed ones, as many as its tensor-parallel size), runs the pinned flags,
    and serves this model."""
    argv, env, uid = read_proc(server["pid"])
    if argv != server["cmdline"] or argv[-len(server["argv"]) :] != server["argv"]:
        raise Refuse(f"process {server['pid']} does not run the server.json command")
    if uid != os.getuid():
        raise Refuse(f"process {server['pid']} belongs to uid {uid}")
    devices, gpus = env.get("CUDA_VISIBLE_DEVICES"), server["gpus"]
    allowed = runtime(server["model_path"])["gpus"]
    recorded, tp = ",".join(map(str, gpus)), tensor_parallel(server["argv"])
    if not set(gpus) <= set(allowed) or devices != recorded or len(gpus) != tp:
        raise Refuse(
            f"the server sees GPU {devices!r}; recorded {recorded!r} for tensor"
            f" parallel {tp}, allowed GPU {', '.join(map(str, allowed))}"
        )
    check_flags(server["argv"])
    try:
        url = f"http://127.0.0.1:{port}/v1/models"
        with urllib.request.urlopen(url, timeout=10) as f:
            cards = json.load(f)["data"]
    except (OSError, ValueError, KeyError) as exc:
        raise Refuse(f"no model list on port {port}: {exc!r}")
    found = [
        (c.get("id"), Path(str(c.get("root"))).resolve(), c.get("max_model_len"))
        for c in cards
    ]
    if found != [(served, Path(tokenizer).resolve(), CONTEXT)]:
        raise Refuse(f"/v1/models lists {cards}; expected one {served} card")


def server_env(served, gpus, runtime):
    """The server environment of Xiaoyi's queue (work/queue_external_matrix.py in her
    course tree) with our GPUs and cache dirs, plus what the runtime needs (on wolf,
    her headers and deps); --trust-remote-code writes under HF_HOME. The caller's
    PYTHONPATH and CPATH never reach the server."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CPATH")}
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)),
        OMP_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONHASHSEED=str(SEED),
        HF_HOME=str(BASE / ".cache/hf"),
        TRITON_CACHE_DIR=str(BASE / f".cache/triton-{served}"),
        VLLM_CACHE_ROOT=str(BASE / f".cache/vllm-{served}"),
        PYTHONDONTWRITEBYTECODE="1",
        VLLM_NO_USAGE_STATS="1",
        **runtime["env"],
    )
    if "path_first" in runtime:
        env["PATH"] = f"{runtime['path_first']}:{env.get('PATH', '')}"
    return env


def gpu_memory(gpus):
    """{GPU: (free MiB, total MiB)} of the given GPUs."""
    query = ["nvidia-smi", f"--id={','.join(map(str, gpus))}"]
    query += ["--query-gpu=index,memory.free,memory.total"]
    query.append("--format=csv,noheader,nounits")
    out = subprocess.run(query, capture_output=True, text=True, check=True, timeout=60)
    found = {}
    for line in out.stdout.strip().splitlines():
        index, free, total = (int(x) for x in line.split(","))
        found[index] = (free, total)
    if set(found) != set(gpus):
        raise Refuse(f"nvidia-smi answered for GPUs {sorted(found)}, not {gpus}")
    return found


def process_user(pid):
    """The name of the user who owns a live process; None once it has exited."""
    try:
        uid = Path(f"/proc/{pid}").stat().st_uid
    except OSError:
        return None
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def gpu_users(gpus):
    """{GPU: the other users with a process on it}, as nvidia-smi lists them now."""
    me, found = pwd.getpwuid(os.getuid()).pw_name, {}
    for gpu in gpus:
        query = ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid"]
        query.append("--format=csv,noheader")
        out = subprocess.run(
            query, capture_output=True, text=True, check=True, timeout=60
        )
        users = {process_user(pid) for pid in out.stdout.split() if pid.isdigit()}
        found[str(gpu)] = sorted(users - {None, me})
    return found


def port_free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def launch(argv, env, log):
    return subprocess.Popen(
        argv,
        cwd=BASE,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def wait_ready(process, port, served, seconds):
    deadline = time.monotonic() + seconds
    while process.poll() is None:
        try:
            url = f"http://127.0.0.1:{port}/v1/models"
            with urllib.request.urlopen(url, timeout=3) as f:
                if any(card.get("id") == served for card in json.load(f)["data"]):
                    return
        except (OSError, ValueError, KeyError):
            pass
        if time.monotonic() > deadline:
            raise Abort(f"the server was not ready after {seconds} s; see server.log")
        time.sleep(1)
    raise Abort(f"the server exited at startup ({process.returncode}); see server.log")


def serve(args):
    out, model = Path(args.out), Path(args.model_path)
    check_name_and_port(args.served_name, args.port)
    key = backbone_key(model)
    place, host = BACKBONES[key]["runtime"], socket.gethostname()
    if host != place:
        raise Refuse(f"{key} is served only on {place}; this host is {host}")
    found, gpus = configured(place), args.gpus
    for gpu in gpus:
        if gpu not in found["gpus"]:
            allowed = ", ".join(map(str, found["gpus"]))
            raise Refuse(f"GPU {gpu} is not allowed; on {place} only GPU {allowed}")
    if len(set(gpus)) != len(gpus):
        raise Refuse(f"GPUs {gpus}: name each GPU once")
    sizes = BACKBONES[key]["tp"]
    if len(gpus) not in sizes:
        raise Refuse(
            f"{key} runs on {' or '.join(map(str, sizes))} GPU(s), not {len(gpus)}"
        )
    argv = server_argv(
        args.served_name,
        model,
        args.port,
        args.gpu_memory_utilization,
        args.dtype,
        args.max_num_seqs,
        args.trust_remote_code,
        len(gpus),
    )
    check_flags(argv)
    check_revision(model, BACKBONES[backbone_key(model)]["revision"])
    if installed_vllm_version(found["vllm"]) != found["vllm_version"]:
        raise Refuse(
            f"{found['vllm']} is not vLLM {found['vllm_version']}, this backbone's"
            " pinned runtime"
        )
    servers = out.parent.glob("*/server.json")
    live = [str(p) for p in servers if group_members(json.loads(p.read_text())["pid"])]
    if live:
        raise Refuse(f"a server is already running ({live}); one server at a time")
    if not port_free(args.port):
        raise Refuse(f"port {args.port} is in use")
    memory, headroom = gpu_memory(gpus), found["headroom_mib"]
    for gpu in gpus:
        free, total = memory[gpu]
        need = math.ceil(total * args.gpu_memory_utilization) + headroom
        if free < need:
            raise Refuse(
                f"GPU {gpu} has {free} MiB free; {need} MiB needed"
                f" ({args.gpu_memory_utilization} of {total} MiB + {headroom}"
                " headroom)"
            )
    shared = gpu_users(gpus)
    env = server_env(args.served_name, gpus, found)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "server.log").open("a") as log:
        process = launch(argv, env, log)
    record = server_record(process.pid, argv, gpus)
    mine = ("CUDA_VISIBLE_DEVICES", "HF_HOME", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT")
    free, total = ([memory[gpu][i] for gpu in gpus] for i in (0, 1))
    record.update(started_at=time.time(), free_mib=free, total_mib=total)
    record.update(shared_with=shared, env={k: env[k] for k in mine})
    save(out / "server.json", record)
    devices = env["CUDA_VISIBLE_DEVICES"]
    print(f"server pid {process.pid} (its own process group), GPU {devices}")
    for gpu, users in shared.items():
        if users:
            print(f"GPU {gpu} shared with {', '.join(users)}")
    try:
        seconds = BACKBONES[key].get("ready_seconds", READY_SECONDS)
        wait_ready(process, args.port, args.served_name, seconds)
        # vLLM can use more than its share (all-reduce workspaces and other non-torch
        # memory), so the headroom is checked again with the server up.
        ready = gpu_memory(gpus)
        for gpu in gpus:
            if ready[gpu][0] < headroom:
                raise Abort(
                    f"the server leaves {ready[gpu][0]} MiB free on GPU {gpu}, under"
                    f" the {headroom} MiB headroom; stopped it: lower the memory share"
                )
    except Abort:
        stop(out)
        raise
    record.update(free_mib_ready=[ready[gpu][0] for gpu in gpus])
    save(out / "server.json", record)
    print(f"ready: {args.served_name} on port {args.port}")
    return 0


def stop(out):
    """Stop the recorded server, its own process group only: SIGTERM, then SIGKILL
    after 30 s. Writes server_release.json; calling it again changes nothing."""
    out = Path(out)
    if not (out / "server.json").exists():
        raise Refuse(f"no {out / 'server.json'}: nothing recorded to stop")
    server = json.loads((out / "server.json").read_text())
    pgid, path = server["pid"], out / "server_release.json"
    members = group_members(pgid)
    if not members:
        if path.exists() and json.loads(path.read_text()).get("pid") == pgid:
            return json.loads(path.read_text())
        release = dict(pid=pgid, signals=[], remaining=[], released_at=time.time())
        save(path, release)
        return release
    if any(uid != os.getuid() for _, uid in members):
        raise Refuse(f"process group {pgid} holds another user's processes")
    if pgid in [pid for pid, _ in members] and proc_info(pgid)[0] != server["cmdline"]:
        raise Refuse(f"process {pgid} runs another command line than server.json")
    signals = []
    for sig, seconds in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        signals.append(sig.name)
        deadline = time.monotonic() + seconds
        while group_members(pgid) and time.monotonic() < deadline:
            time.sleep(0.5)
        if not group_members(pgid):
            break
    remaining = [pid for pid, _ in group_members(pgid)]
    release = dict(
        pid=pgid, signals=signals, remaining=remaining, released_at=time.time()
    )
    save(path, release)
    return release


# ---- Run ----


def preemptions(port):
    """vLLM's preemption counter; 0 means the smaller memory share never requeued."""
    try:
        url = f"http://127.0.0.1:{port}/metrics"
        with urllib.request.urlopen(url, timeout=10) as f:
            text = f.read().decode()
    except OSError:
        return None
    name = "vllm:num_preemptions_total"
    values = [
        float(line.split()[-1]) for line in text.splitlines() if line.startswith(name)
    ]
    return sum(values) if values else None


def check_gates(out, methods, protocol, accepted=()):
    """A full run starts only after a smoke, its exact replay and an identical repeat,
    for every method, under this protocol. A receipt that is not ready passes only if
    --accept-readiness lists every problem it names. Returns each method's accepted
    problems."""
    gates = dict(
        smoke=("smoke", "finished.json"),
        smoke_replay=("smoke", "replay.json"),
        repeat_check=("repeat", "finished.json"),
    )
    waived = {}
    for method in methods:
        waived[method] = set()
        for gate, (stage, name) in gates.items():
            path = out / stage / method / name
            receipt = json.loads(path.read_text()) if path.exists() else {}
            problems = set(receipt.get("problems") or ["missing"])
            passed = receipt.get("ready") or problems <= set(accepted)
            same = gate != "repeat_check" or receipt.get("identical_repeat") is True
            if not (passed and same and receipt.get("protocol") == protocol):
                raise Refuse(f"{method}: {gate} has not passed ({path})")
            if not receipt.get("ready"):
                waived[method] |= problems
    return {method: sorted(found) for method, found in waived.items()}


def run(args, tokenizer=None, read_proc=proc_info):
    out = Path(args.out)
    stage = "repeat" if args.repeat_check else "smoke" if args.smoke else "full"
    stage_dir = out / stage
    datasets = args.datasets.split(",")
    if set(datasets) - set(DATASETS) or (args.repeat_check and args.replay):
        raise Refuse(f"unknown datasets {datasets}, or --repeat-check with --replay")
    if args.accept_readiness and (stage != "full" or args.replay):
        raise Refuse("--accept-readiness is only for a full run")
    if set(args.accept_readiness) - set(ACCEPTABLE):
        raise Refuse(f"--accept-readiness takes only: {', '.join(ACCEPTABLE)}")
    check_name_and_port(args.served_name, args.port)
    check_pins(RUN_PINS)
    if not (out / "server.json").exists():
        raise Refuse(f"no {out / 'server.json'}; start the server with serve first")
    # Two runs on one out dir can fetch one key twice and race on save()'s fixed .tmp.
    lock = (out / "run.lock").open("w")  # held until run() returns
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise Refuse(f"another run is using {out}; one run per out dir")
    server = json.loads((out / "server.json").read_text())
    recorded = (
        server["served_name"],
        Path(server["model_path"]).resolve(),
        server["port"],
    )
    if recorded != (args.served_name, Path(args.tokenizer).resolve(), args.port):
        raise Refuse("--served-name, --tokenizer and --port must equal server.json")
    check_revision(args.tokenizer, args.revision)
    configured(BACKBONES[backbone_key(args.tokenizer)]["runtime"])
    protocol = build_protocol(server, args.tokenizer, args.revision)
    protocol_digest = digest(protocol)
    manifest = out / "run_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["protocol_digest"] != protocol_digest:
            raise Refuse(f"{manifest} records another protocol; use a new out dir")
    if stage != "full" and not args.replay:
        if stage_dir.exists() and any(p.is_file() for p in stage_dir.rglob("*")):
            raise Refuse(
                f"{stage_dir} is not empty, and a {stage} starts from an empty cache:"
                f" run all methods in one invocation, or remove {stage_dir} to redo it"
            )
    waived = {}
    if stage == "full" and not args.replay:
        waived = check_gates(out, args.method, protocol_digest, args.accept_readiness)
    if stage == "full":
        rows = select_rows(load_inputs(), datasets, args.limit)
    else:  # the 7B pilot's 12 rows; the repeat check redoes the first (Avatar)
        rows = TEAMMATE.smoke_rows(RICK)[: 1 if stage == "repeat" else None]
    if stage == "repeat":
        for method in args.method:
            first = (
                out / "smoke" / method / "questions" / f"{rows[0]['question_id']}.json"
            )
            if not first.exists():
                raise Refuse(f"{method}: no smoke record to repeat")
    if not args.replay:
        check_server(server, args.served_name, args.tokenizer, args.port, read_proc)
    if not manifest.exists():
        save(
            manifest,
            dict(
                protocol_digest=protocol_digest,
                protocol=protocol,
                runner_sha256=sha256(__file__),
                python=sys.version,
                created_at=time.time(),
            ),
        )
    # The server's GPUs, memory share and who shared those GPUs at launch: timings are
    # comparable only between runs served alike.
    keys = ("gpus", "gpu_memory_utilization", "shared_with")
    how_served = {k: server.get(k) for k in keys}
    # Smoke and repeat run one request at a time, so the repeat compares like with like.
    workers = args.workers if stage == "full" else 1
    if tokenizer is None:
        tokenizer = load_tokenizer(args.tokenizer, client_mode(args.tokenizer))
    transport = Transport(
        served=args.served_name,
        port=args.port,
        tokenizer=tokenizer,
        revision=args.revision,
        protocol=protocol_digest,
        directory=stage_dir,
        replay=args.replay,
    )
    transport.template_kwargs = sends_template_kwargs(args.tokenizer)
    records = {
        method: run_questions(
            rows, method, transport, stage_dir / method, workers, args.replay
        )
        for method in args.method
    }
    every = [r for found in records.values() for r in found]
    invocation = dict(
        fresh_calls=len(transport.fresh),
        distinct_keys_used=len({k for r in every for k in r["request_keys"]}),
        calls=sum(r["request_count"] for r in every),
        models_seen=sorted(transport.models),
        preemptions_total=None if args.replay else preemptions(args.port),
    )
    # Every reply of a smoke or repeat came from this server, in this invocation.
    calls = invocation["fresh_calls"]
    fresh = calls >= 1 and invocation["distinct_keys_used"] == calls
    fresh = fresh and invocation["models_seen"] == [args.served_name]
    ready = True
    for method, found in records.items():
        receipt = TEAMMATE.readiness(found)
        receipt.update(predictions=len(found), complete=True, replay=args.replay)
        receipt.update(stage=stage, method=method, workers=workers)
        receipt.update(protocol=protocol_digest, invocation=invocation)
        receipt.update(runner_sha256=sha256(__file__), server=how_served)
        if method in waived:
            receipt.update(accepted_readiness=waived[method])
        if stage != "full" and not args.replay and not fresh:
            receipt["ready"] = False
            receipt["problems"].append("replies_not_all_fresh_from_this_server")
        if stage == "repeat":
            path = (
                out / "smoke" / method / "questions" / f"{rows[0]['question_id']}.json"
            )
            receipt["identical_repeat"] = json.loads(path.read_text()) == found[0]
            if not receipt["identical_repeat"]:
                receipt["ready"] = False
                receipt["problems"].append("repeat_changed")
        save(
            stage_dir / method / ("replay.json" if args.replay else "finished.json"),
            receipt,
        )
        print(f"{stage} {method}: ready={receipt['ready']} {receipt['problems']}")
        ready = ready and receipt["ready"]
    return 2 if stage != "full" and not ready else 0


# ---- Score ----


def scored_records(directory, method, labels, partial):
    """A method's full records: named by question, finished, replayed, complete."""
    paths = sorted((directory / "questions").glob("*.json"))
    records = [json.loads(p.read_text()) for p in paths]
    wrong = [
        p.name
        for p, r in zip(paths, records)
        if r["question_id"] != p.stem or r["method"] != method
    ]
    if wrong:
        raise Refuse(f"{directory}: file name or method does not match: {wrong[:5]}")
    for name, key in (("finished.json", "complete"), ("replay.json", "replay")):
        path = directory / name
        receipt = json.loads(path.read_text()) if path.exists() else {}
        if not receipt.get(key) or receipt.get("predictions") != len(records):
            raise Refuse(
                f"{path} is missing or does not cover all {len(records)} records"
            )
    if {r["question_id"] for r in records} - set(labels):
        raise Refuse(f"{directory}: records for unknown questions")
    if not partial and len(records) != len(labels):
        raise Refuse(
            f"{directory}: {len(records)} of {len(labels)} questions; --partial?"
        )
    return records


def score(args):
    check_pins(SCORE_PINS)
    out = Path(args.out)
    analysis = Path(args.analysis) if args.analysis else BASE / "analysis" / out.name
    # run.py puts CORE first on sys.path and imports its evaluation (run.py:13-17).
    table = load_module("supplement_run", TABLE)
    import evaluation
    import src.metrics

    files = dict(evaluation_file=evaluation.__file__, metrics_file=src.metrics.__file__)
    if not all(
        Path(f).resolve().is_relative_to(CORE.resolve()) for f in files.values()
    ):
        raise Refuse(f"the scorer must come from {CORE}: {files}")
    labels = json.loads(LABELS.read_text())
    records = {
        m: scored_records(out / "full" / m, m, labels, args.partial)
        for m in args.method
    }
    every = [r for found in records.values() for r in found]
    identities = {
        (r.get("backbone"), r.get("model_revision"), r.get("protocol")) for r in every
    }
    if len(identities) != 1:
        raise Refuse(f"records from more than one backbone or protocol: {identities}")
    [identity] = identities
    manifest, base, entry = out / "run_manifest.json", args.limitation, {}
    if manifest.exists():
        recorded = json.loads(manifest.read_text())
        backbone = recorded["protocol"]["backbone"]
        if identity != (
            backbone["served_name"],
            backbone["revision"],
            recorded["protocol_digest"],
        ):
            raise Refuse("the records do not match run_manifest.json")
        entry = BACKBONES[backbone_key(backbone["model_path"])]
        if base is None:
            base = entry["limitation"]
    model = args.model_key or (identity[0] or "").removeprefix(PREFIX)
    if not model:
        raise Refuse("the records name no backbone; pass --model-key")
    finished = {
        m: json.loads((out / "full" / m / "finished.json").read_text())
        for m in args.method
    }
    accepted = {m: r.get("accepted_readiness", []) for m, r in finished.items()}
    servers = {m: r.get("server") for m, r in finished.items()}
    workers = {m: r.get("workers") for m, r in finished.items()}
    missed = {m: r.get("problems", []) for m, r in finished.items()}
    totals, per_question = collections.defaultdict(collections.Counter), []
    for method, found in records.items():
        for r in found:
            label = labels[r["question_id"]]
            values = table.score(
                r["accepted_answers"],
                r["status"],
                label["groups"],
                label["wrong_groups"],
            )
            totals[label["dataset"], method].update(n=1, **values)
            per_question.append(
                dict(
                    model=model,
                    question_id=r["question_id"],
                    dataset=label["dataset"],
                    method=method,
                    **values,
                )
            )
    shares = ("answer_match", "strict_set", "labeled_wrong")
    summary, rows75 = [], []
    for (dataset, method), counts in sorted(totals.items()):
        pct = {f"{k}_pct": 100 * counts[k] / counts["n"] for k in shares}
        summary.append(
            dict(model=model, dataset=dataset, method=method, **counts, **pct)
        )
        limitation = LIMITATION if base is None else base
        if "baseline_workers" in entry:  # rows paired with Xiaoyi's baselines
            limitation += (
                f"; the full run sent up to {workers[method]} requests at a time,"
                f" the baselines' client up to {entry['baseline_workers']}"
            )
        if missed[method]:
            limitation += "; the full run missed these 7B readiness gates: "
            limitation += ", ".join(missed[method])
        if accepted[method]:
            limitation += "; ran despite these smoke readiness problems (accepted): "
            limitation += ", ".join(accepted[method])
        rows75.append(
            dict(
                model=args.label,
                precision=args.precision,
                metric=table.METRIC_VERSION,
                dataset={"ConflictBank": "ConflictBank-500"}.get(dataset, dataset),
                method=table.NAMES[method],
                **{k: counts[k] for k in table.COUNTS},
                **pct,
                source=str(analysis / "summary.csv"),
                limitation=limitation,
            )
        )
    analysis.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("summary.csv", summary),
        ("per_question.csv", per_question),
        ("table75_rows.csv", rows75),
    ):
        with (analysis / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    receipt = dict(
        metric_version=table.METRIC_VERSION,
        **files,
        out=str(out),
        model_key=model,
        records={m: len(found) for m, found in records.items()},
        partial=args.partial,
        accepted_readiness=accepted,
        full_run_readiness=missed,
        servers=servers,
        workers=workers,
    )
    save(analysis / "score_receipt.json", receipt)
    print(f"scored {len(every)} records into {analysis}")
    return 0


def parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="start the backbone's vLLM server")
    s.add_argument("--served-name", required=True)
    s.add_argument("--model-path", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--gpu-memory-utilization", type=float, required=True)
    s.add_argument("--dtype", required=True)
    s.add_argument("--max-num-seqs", type=int, required=True)
    s.add_argument("--trust-remote-code", action="store_true")
    s.add_argument(
        "--gpus",
        type=lambda s: tuple(int(g) for g in s.split(",")),
        required=True,
        help="comma separated; two or more run tensor parallel",
    )
    s.add_argument("--out", required=True)
    t = sub.add_parser("stop", help="stop the server recorded in <out>/server.json")
    t.add_argument("--out", required=True)
    r = sub.add_parser("run", help="smoke, replay, repeat check, full run")
    r.add_argument("--served-name", required=True)
    r.add_argument("--tokenizer", required=True, help="the checkpoint dir")
    r.add_argument("--revision", required=True)
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--method", nargs="+", choices=METHODS, required=True)
    r.add_argument("--datasets", default="ramdocs,rgb,cb", help="full runs only")
    r.add_argument("--limit", type=int, help="full runs only: first N of each dataset")
    r.add_argument("--workers", type=int, default=4, help="full runs only")
    r.add_argument(
        "--accept-readiness",
        type=lambda s: tuple(p for p in s.split(",") if p),
        default=(),
        help="full runs only: the smoke readiness problems accepted, comma separated",
    )
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--repeat-check", action="store_true")
    r.add_argument("--replay", action="store_true")
    c = sub.add_parser("score", help="score full records with the 75-row scorer")
    c.add_argument("--out", required=True)
    c.add_argument("--method", nargs="+", choices=METHODS, required=True)
    c.add_argument("--label", required=True, help="model name for table75_rows.csv")
    c.add_argument("--precision", required=True)
    c.add_argument("--model-key", help="default: the served name without pipeline-")
    c.add_argument("--partial", action="store_true")
    c.add_argument("--analysis", help="default: analysis/<out dir name>")
    c.add_argument(
        "--limitation", help="default: the run's backbone's (its run_manifest.json)"
    )
    return p


def main(argv=None, tokenizer=None, read_proc=proc_info):
    defaults = dict(HF_HOME=str(BASE / ".cache/hf"), TOKENIZERS_PARALLELISM="false")
    defaults.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name, value in defaults.items():
        os.environ.setdefault(name, value)
    args = parser().parse_args(argv)
    try:
        if args.command == "serve":
            return serve(args)
        if args.command == "stop":
            print(json.dumps(stop(args.out)))
            return 0
        if args.command == "run":
            return run(args, tokenizer, read_proc)
        return score(args)
    except Refuse as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    except Abort as exc:
        print(f"aborted: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
