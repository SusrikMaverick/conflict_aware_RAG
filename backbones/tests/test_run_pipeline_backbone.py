"""Tests for run_pipeline_backbone.py. No GPU; HTTP only to fakes on 127.0.0.1.

Tests marked core must pass before the first GPU launch. Tests that point a run or a
launch at a real checkpoint use the pinned one this host holds: Xiaoyi's EXAONE-7.8B
on wolf (in BASELINE_TREE), the Qwen2.5-7B hub snapshot on beast (in HUB_CACHES). Tests
of EXAONE itself skip without her tree; tests of beast's own checkpoints and vLLM skip
elsewhere, and on beast without HUB_CACHES and BEAST_VLLM.
"""

import builtins
import csv
import fcntl
import functools
import hashlib
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import run_pipeline_backbone as rpb  # noqa: E402

REPO, SUPPLEMENT, SOURCE, CORE = rpb.REPO, rpb.SUPPLEMENT, rpb.SOURCE, rpb.CORE
RUNS_7B = SOURCE / "runs/teammate_20261115/full"
QWEN_7B = SOURCE / "models/Qwen2.5-7B-Instruct"
# The baseline tree (BASELINE_TREE); unset, its paths lead nowhere and its tests skip.
XIAOYI = rpb.XIAOYI or Path("/BASELINE_TREE-unset")
EXAONE_8B = XIAOYI / "models/EXAONE-3.5-7.8B-Instruct-AWQ"
EXAONE_32B = XIAOYI / "models/EXAONE-3.5-32B-Instruct-AWQ"
REV_8B = "f2699f35d5b4ba511ab93826c22bd07370296b5c"
REV_32B = "2d17ab13e643762a9ae755d03eae84759e32777d"
REV_QWEN = "a09a35458c702b33eeacc393d103063234e8bc28"


def hub_snapshot(repo, revision):
    """A pinned snapshot (models--org--name/snapshots/<revision>) in the first hub
    cache of HUB_CACHES (colon separated) that holds it; else a path that leads
    nowhere."""
    name = Path(f"models--{repo.replace('/', '--')}/snapshots/{revision}")
    for hub in os.environ.get("HUB_CACHES", "").split(":"):
        if hub and (Path(hub) / name).is_dir():
            return Path(hub) / name
    return Path("/HUB_CACHES-unset") / name


QWEN_HUB = hub_snapshot("Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
# Xiaoyi's external-matrix Qwen3 backbones: her key, the hub repo and the revision she
# served (planning/external_matrix_20261124/protocol.json in her course tree).
QWEN3 = dict(
    qwen3_32b=("Qwen/Qwen3-32B-AWQ", "0499c3ac83fdef8810b907a23894ba91e95eddd8"),
    qwen35_35b=(
        "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
        "3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b",
    ),
)
# This host's pinned checkpoint (see the docstring), its revision, served name and
# pinned launch.
MODEL, REVISION = (EXAONE_8B, REV_8B) if EXAONE_8B.is_dir() else (QWEN_HUB, REV_QWEN)
SERVED = rpb.PREFIX + rpb.backbone_key(MODEL)
PINNED = rpb.BACKBONES[rpb.backbone_key(MODEL)]
DECODING = dict(max_tokens=60, temperature=0, extra_body={"repetition_penalty": 1.05})
MESSAGES = [{"role": "user", "content": "When was Avatar released?"}]
# A tokenizer probe's message: the INTAKE prompt cut after its form.
PROBE = (
    "Read this question. Do not answer it.\n\nQuestion: When was Avatar released?"
    '\n\nReply with JSON only, in this form:\n{"time": null, "changes_over_time": false}'
)
# What vLLM 0.17.1's /tokenize returned for the EXTRACT call the first EXAONE smoke
# aborted on (the server counted 624 prompt tokens, the local tokenizer 626).
SERVER_IDS = BASE / "tests/data/exaone_server_ids_rgb0000_extract_doc1.json"
# Characters NFKC rewrites, the most frequent in the 1,100 inputs (190 rows hold some).
NFKC_TEXT = "Area\xa012 km², 6″ tall… Acme™ ½ ＋ 1º"
GOLDEN = [
    "ramdocs-0000-f979b3a90bff",
    "ramdocs-0001-92cc902b6a98",
    "rgb-0000",
    "rgb-0001",
    "cb-0000",
    "cb-0001",
]

core = pytest.mark.core
needs_her_checkpoints = pytest.mark.skipif(
    not EXAONE_8B.is_dir(),
    reason="the EXAONE checkpoints are unreadable (BASELINE_TREE)",
)
needs_checkpoint = pytest.mark.skipif(
    not MODEL.is_dir(), reason="no pinned checkpoint on this host"
)
needs_beast = pytest.mark.skipif(
    socket.gethostname() != "beast"
    or not os.environ.get("HUB_CACHES")
    or rpb.RUNTIMES["beast"]["vllm"] is None,
    reason="beast's checkpoints (HUB_CACHES) and vLLM (BEAST_VLLM) only",
)


def needs_records(*paths):
    """Skip unless every path exists: the run records under runs/ are downloaded from
    the Hugging Face dataset, not kept in git. Put it next to the test, so its reason
    is the one shown when other skips also apply."""
    return pytest.mark.skipif(
        not all(p.exists() for p in paths),
        reason="run records not downloaded: see backbones/README.md",
    )


# ---- Fakes and helpers ----


def fake_count(messages):
    return len(" ".join(m["content"] for m in messages).split()) + 3


class FakeTokenizer:
    """Counts words; the fake server reports the same count."""

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, return_dict, enable_thinking
    ):
        flags = (tokenize, add_generation_prompt, return_dict, enable_thinking)
        assert flags == (True, True, False, False)
        return list(range(fake_count(messages)))


def handler_for(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                card = dict(
                    id=fake.served,
                    object="model",
                    root=fake.root,
                    max_model_len=fake.max_model_len,
                )
                cards = [card] if fake.cards is None else fake.cards
                self.send(200, dict(object="list", data=cards))
            elif self.path == "/metrics":
                line = 'vllm:num_preemptions_total{engine="0",model_name="%s"} 0.0\n'
                self.send(200, line % fake.served)
            else:
                self.send(404, {})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.payloads.append(payload)
            time.sleep(fake.delay)
            if fake.drop:  # the server dies: the connection closes without a reply
                self.close_connection = True
                return
            if fake.status != 200:
                self.send(fake.status, {"error": "scripted failure"})
                return
            self.send(200, fake.body(payload))

    return Handler


class FakeServer:
    """An OpenAI-style server with scripted replies. It records every chat payload."""

    def __init__(self):
        self.served, self.root, self.max_model_len = SERVED, str(MODEL), 32768
        self.cards = None  # replaces the /v1/models card list when set
        self.model = SERVED  # the model id in chat replies
        self.reply = lambda payload: "{}"
        self.finish_reason = "stop"
        self.token_delta = 0
        self.status = 200
        self.drop = False
        self.delay = 0.0
        self.respond = None  # payload -> whole reply body, replacing the above
        self.payloads = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def body(self, payload):
        if self.respond:
            return self.respond(payload)
        message = dict(role="assistant", content=self.reply(payload))
        choice = dict(index=0, message=message, finish_reason=self.finish_reason)
        tokens = fake_count(payload["messages"]) + self.token_delta
        usage = dict(prompt_tokens=tokens, completion_tokens=1)
        return dict(
            object="chat.completion", model=self.model, choices=[choice], usage=usage
        )

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake():
    server = FakeServer()
    yield server
    server.close()


@pytest.fixture(autouse=True, scope="session")
def hf_home(tmp_path_factory):
    # trust_remote_code writes $HF_HOME/modules: keep it out of every real cache.
    os.environ["HF_HOME"] = str(tmp_path_factory.mktemp("hf"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


@pytest.fixture(autouse=True)
def launch_only_fakes(monkeypatch, tmp_path):
    real = rpb.launch

    def launch(argv, env, log):
        if not Path(argv[0]).is_relative_to(tmp_path):
            raise AssertionError(f"{argv[0]} is outside the test's tmp dir")
        return real(argv, env, log)

    monkeypatch.setattr(rpb, "launch", launch)


def test_tests_launch_only_their_own_fakes(tmp_path):
    # A real vLLM on a real GPU must never start from a test; a binary outside the
    # test's tmp dir is refused before it runs.
    with pytest.raises(AssertionError, match="outside the test's tmp dir"):
        rpb.launch(["/bin/true"], dict(os.environ), subprocess.DEVNULL)


@functools.cache
def real_tokenizer(path):
    return rpb.load_tokenizer(path)


def transport(
    directory, fake, served=SERVED, revision=REV_8B, replay=False, protocol="p" * 64
):
    return rpb.Transport(
        served=served,
        port=fake.port,
        tokenizer=FakeTokenizer(),
        revision=revision,
        protocol=protocol,
        directory=directory,
        replay=replay,
    )


def ask(t, messages=MESSAGES):
    client = rpb.QuestionClient(t)
    return client, client.call(messages, **DECODING)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def load(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def header(path):
    with open(path, newline="") as f:
        return next(csv.reader(f))


def snapshot(root, repo, revision, source=QWEN_7B):
    """A hub-cache snapshot (models--org--name/snapshots/<revision>) whose files link
    to blobs, as `hf download` lays it out, holding `source`'s tokenizer files."""
    cache = root / "hub" / ("models--" + repo.replace("/", "--"))
    path = cache / "snapshots" / revision
    path.mkdir(parents=True)
    (cache / "blobs").mkdir(exist_ok=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        blob = cache / "blobs" / rpb.sha256(source / name)
        shutil.copy(source / name, blob)
        (path / name).symlink_to(os.path.relpath(blob, path))
    return path


def options(flags):
    """A launch's flags as {flag: value}, True for a flag that takes no value."""
    found, i = {}, 0
    while i < len(flags):
        takes = i + 1 < len(flags) and not flags[i + 1].startswith("--")
        found[flags[i]] = flags[i + 1] if takes else True
        i += 2 if takes else 1
    return found


def pinned_argv(port, util=0.45, served=SERVED, model=MODEL):
    """The pinned launch of `model`'s backbone."""
    pinned = rpb.BACKBONES[rpb.backbone_key(model)]
    flags = (pinned["dtype"], pinned["max_num_seqs"], pinned["trust_remote_code"])
    return rpb.server_argv(served, model, port, util, *flags)


def write_server(out, port, argv=None):
    argv = argv or pinned_argv(port)
    record = rpb.server_record(os.getpid(), argv, [1])
    rpb.save(out / "server.json", record)
    return record


def proc_reader(record, cmdline=None, env=None, uid=None):
    def read(pid):
        assert pid == record["pid"]
        return (
            record["cmdline"] if cmdline is None else cmdline,
            {"CUDA_VISIBLE_DEVICES": "1"} if env is None else env,
            os.getuid() if uid is None else uid,
        )

    return read


def cli(tmp_path, fake, argv=None):
    """An out dir with a server.json for the fake server, and a `run` caller."""
    out = tmp_path / "runs" / SERVED
    record = write_server(out, fake.port, argv)

    def run(*args, read_proc=None):
        command = ["run", "--served-name", SERVED, "--tokenizer", str(MODEL)]
        command += ["--revision", REVISION, "--port", str(fake.port), "--out", str(out)]
        reader = read_proc or proc_reader(record)
        return rpb.main(
            command + list(args), tokenizer=FakeTokenizer(), read_proc=reader
        )

    return out, run, record


def pass_gates(run, *methods):
    methods = methods or ("evidence_map",)
    assert run("--method", *methods, "--smoke") == 0
    assert run("--method", *methods, "--smoke", "--replay") == 0
    assert run("--method", *methods, "--repeat-check") == 0


def boom(*args, **kwargs):
    raise AssertionError("urlopen was called")


# The EXAONE-7.8B run in runs/ names the tree whose vLLM served it
# (<tree>/.backbone-venv/bin/vllm); its records match this runner's launch and
# protocol only when BASELINE_TREE is that tree. Without the records, needs_records
# skips first.
EXAONE_RUN = BASE / "runs/pipeline-exaone_8b"
EXAONE_SERVER = EXAONE_RUN / "server.json"
needs_the_exaone_runs_tree = pytest.mark.skipif(
    EXAONE_SERVER.exists()
    and Path(load(EXAONE_SERVER)["argv"][0]).parents[2] != rpb.XIAOYI,
    reason="BASELINE_TREE is not the tree the EXAONE-7.8B run in runs/ names",
)


def score_cli(out, analysis, *args):
    command = [sys.executable, str(BASE / "run_pipeline_backbone.py"), "score"]
    command += ["--out", str(out), "--analysis", str(analysis), *args]
    return subprocess.run(command, capture_output=True, text=True, timeout=600)


def proc_cmdline(pid):
    return [
        a.decode() for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]
    ]


def sleeper():
    code = "import time; time.sleep(120)"
    return subprocess.Popen([sys.executable, "-c", code], start_new_session=True)


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# The settings that locate the team repo, the baseline tree and beast's vLLM.
SETTINGS = ("CONFLICT_AWARE_RAG", "BASELINE_TREE", "BEAST_VLLM")
# What a fresh import derives from the settings, printed as JSON (null: not set).
PATHS_PROBE = """
import json
import run_pipeline_backbone as r
wolf, beast = r.RUNTIMES["wolf"], r.RUNTIMES["beast"]
env = wolf["env"]
print(json.dumps(dict(
    repo=str(r.REPO),
    pins=[str(p) for p in [*r.RUN_PINS, *r.SCORE_PINS]],
    loaded=[r.RICK.__file__, r.TEAMMATE.__file__],
    xiaoyi=r.XIAOYI and str(r.XIAOYI),
    vllm=wolf["vllm"] and str(wolf["vllm"]),
    server_paths=[env["PYTHONPATH"], *env["CPATH"].split(":")] if env else [],
    beast_vllm=beast["vllm"] and str(beast["vllm"]),
)))
"""


def fresh_import(**settings):
    """A new interpreter imports the runner with the caller's path settings removed
    and `settings` set, and prints what it derived (PATHS_PROBE)."""
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    env.update(settings)
    command = [sys.executable, "-c", PATHS_PROBE]
    return subprocess.run(
        command, cwd=BASE, env=env, capture_output=True, text=True, timeout=120
    )


# ---- A. Pins and identity ----


@core
def test_pins():
    expected = {
        REPO
        / "src/pipeline.py": "68ece570939e1c6fc5651c875da9c06c4abf6eb7dd9f9c844ef438be5e4acf85",
        SOURCE
        / "work/teammate_run.py": "6625e6be1c7aff418ad84c2d35591d53ebbc505622b203cd5dda3f9894de5a5c",
        SOURCE
        / "planning/teammate_20261115/inputs.json": "7401ac20cca9546cbdd6d515c5b612850ac2c8c902707b52dff8623b03a23a29",
        CORE
        / "evaluation.py": "78269824e81c210b38726db8e00ca73ca168646bcd6177acf0d9cc847006ed3a",
        CORE
        / "data/evaluation.json": "27d37dd33dac71cbf00c024755fbd9c6c1c14cbb3eafeb9814b3ab4169ca0edf",
        SUPPLEMENT
        / "run.py": "e9342c66df3d7acee471ad3bda00024f3281ffe808cd1db610503928162f12f2",
    }
    pins = {**rpb.RUN_PINS, **rpb.SCORE_PINS}
    for path, sha in expected.items():
        assert pins[path] == sha, path
    rpb.check_pins(rpb.RUN_PINS)
    rpb.check_pins(rpb.SCORE_PINS)


@core
def test_check_pins_refuses_a_changed_file(tmp_path):
    changed = tmp_path / "pipeline.py"
    changed.write_text("changed")
    with pytest.raises(rpb.Refuse, match="pipeline.py"):
        rpb.check_pins({changed: "0" * 64})


@core
def test_loading_writes_no_bytecode(tmp_path):
    # Teammate sources are loaded by path; nothing may be written beside them.
    source = tmp_path / "teammate.py"
    source.write_text("VALUE = 1\n")
    assert rpb.load_module("teammate_probe", source).VALUE == 1
    assert not (tmp_path / "__pycache__").exists()


@core
def test_the_team_repo_setting_is_required():
    # Unset or empty, CONFLICT_AWARE_RAG stops the import with a message that names
    # it: the runner has no default path to fall back to.
    for settings in ({}, dict(CONFLICT_AWARE_RAG="")):
        found = fresh_import(**settings)
        assert found.returncode == 1 and found.stdout == ""
        assert "set CONFLICT_AWARE_RAG" in found.stderr
        assert "Traceback" not in found.stderr


@core
def test_the_tests_stop_without_the_team_repo_setting():
    # The test modules import the runner, so unset or empty, CONFLICT_AWARE_RAG stops
    # pytest before it collects anything, with the runner's message and no internal
    # error.
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]
    for settings in ({}, dict(CONFLICT_AWARE_RAG="")):
        env = {k: v for k, v in os.environ.items() if k not in SETTINGS}
        env.update(settings)
        found = subprocess.run(
            command, cwd=BASE, env=env, capture_output=True, text=True, timeout=120
        )
        output = found.stdout + found.stderr
        assert found.returncode == 1, output
        assert "set CONFLICT_AWARE_RAG" in output
        assert "INTERNALERROR" not in output and "Traceback" not in output


@core
def test_unset_host_settings_leave_their_runtimes_unset():
    # With only the team repo set, neither host's vLLM, nor Xiaoyi's tree, is assumed.
    found = fresh_import(CONFLICT_AWARE_RAG=str(REPO))
    assert found.returncode == 0, found.stderr
    paths = json.loads(found.stdout)
    assert paths["repo"] == str(REPO)
    assert (paths["xiaoyi"], paths["vllm"], paths["beast_vllm"]) == (None, None, None)
    assert paths["server_paths"] == []


@core
def test_paths_follow_the_settings(tmp_path):
    # Another clone of the team repo (here a link to this host's), another place for
    # Xiaoyi's tree and for beast's vLLM: the pins are checked and the pinned code
    # loaded from the clone, the wolf runtime (its vLLM, and its server's PYTHONPATH
    # and CPATH entries, in order) is looked up in the tree, and beast runs the vLLM
    # named.
    clone, tree = tmp_path / "conflict_aware_RAG", tmp_path / "nlp576"
    vllm = tmp_path / "vllm-0.32/bin/vllm"
    clone.symlink_to(REPO, target_is_directory=True)
    found = fresh_import(
        CONFLICT_AWARE_RAG=str(clone), BASELINE_TREE=str(tree), BEAST_VLLM=str(vllm)
    )
    assert found.returncode == 0, found.stderr
    paths = json.loads(found.stdout)
    assert paths["repo"] == str(clone)
    assert len(paths["pins"]) == len(rpb.RUN_PINS) + len(rpb.SCORE_PINS)
    for path in paths["pins"] + paths["loaded"]:
        assert path.startswith(f"{clone}/"), path
    assert paths["xiaoyi"] == str(tree)
    assert paths["vllm"] == f"{tree}/.backbone-venv/bin/vllm"
    headers = f"{tree}/.runtime/headers/usr/include"
    assert paths["server_paths"] == [
        f"{tree}/.runtime/external-matrix-deps",
        f"{headers}/python3.12",
        f"{headers}/x86_64-linux-gnu/python3.12",
        headers,
    ]
    assert paths["beast_vllm"] == str(vllm)


@core
def test_a_wrong_repo_setting_never_falls_back(tmp_path):
    # A clone without the pinned files, or at a commit where they changed, stops the
    # import with the configured path; it never quietly uses the default repo.
    empty, moved = tmp_path / "empty", tmp_path / "moved"
    empty.mkdir()
    for path in (rpb.PIPELINE, rpb.TEAMMATE_RUN):
        copy = moved / path.relative_to(REPO)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text("changed")
    for clone, message in ((empty, "No such file"), (moved, "pinned files changed")):
        found = fresh_import(CONFLICT_AWARE_RAG=str(clone))
        assert found.returncode != 0
        assert message in found.stderr and f"{clone}/src/pipeline.py" in found.stderr


@needs_her_checkpoints
def test_same_questions_as_xiaoyi_matrix():
    ours = rpb.load_inputs()
    theirs = load(XIAOYI / "planning/external_matrix_20261124/inputs.json")
    assert len(ours) == len(theirs) == 1100
    assert [rpb.digest(r) for r in ours] == [rpb.digest(r) for r in theirs]


@core
@needs_her_checkpoints
def test_revision_from_hf_metadata():
    assert rpb.hf_revision(EXAONE_8B) == REV_8B
    assert rpb.hf_revision(EXAONE_32B) == REV_32B
    rpb.check_revision(EXAONE_8B, REV_8B)
    rpb.check_revision(EXAONE_32B, REV_32B)
    with pytest.raises(rpb.Refuse, match="revision"):
        rpb.check_revision(EXAONE_8B, REV_32B)
    with pytest.raises(rpb.Refuse, match="pinned backbone"):
        rpb.check_revision(QWEN_7B, REV_8B)


@core
def test_revision_from_hub_snapshot(tmp_path):
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    assert rpb.backbone_key(qwen) == "qwen25_7b"
    assert rpb.hf_revision(qwen) == REV_QWEN
    rpb.check_revision(qwen, REV_QWEN)
    with pytest.raises(rpb.Refuse, match="revision"):
        rpb.check_revision(qwen, REV_8B)  # not the commit the snapshot holds
    moved = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", "0" * 40)
    with pytest.raises(rpb.Refuse, match="revision"):
        rpb.check_revision(moved, "0" * 40)  # a snapshot of another commit
    other = snapshot(tmp_path, "Qwen/Qwen2.5-72B-Instruct", REV_QWEN)
    with pytest.raises(rpb.Refuse, match="pinned backbone"):
        rpb.backbone_key(other)
    # The same files outside a hub cache are not the pinned snapshot.
    with pytest.raises(rpb.Refuse, match="pinned backbone"):
        rpb.backbone_key(QWEN_7B)


@core
def test_qwen25_7b_launch_is_the_7b_rows_launch(tmp_path):
    # The server behind the Qwen2.5-7B pipeline rows: work/teammate_queue.py in
    # Xiaoyi's course tree (sha256 5a7232e1... in their protocol.json). Its vLLM
    # 0.17.1 left async scheduling at the default, which was on (her server log,
    # logs/teammate_gpu2.log); vLLM 0.32 also turns it on when the flag is absent.
    original = ["--served-model-name", "teammate-qwen25-7b", "--host", "127.0.0.1"]
    original += ["--port", "8622", "--dtype", "bfloat16", "--max-model-len", "32768"]
    original += ["--gpu-memory-utilization", "0.48", "--max-num-seqs", "1"]
    original += ["--max-num-batched-tokens", "4096", "--no-enable-prefix-caching"]
    original += ["--enforce-eager", "--generation-config", "vllm", "--seed", "576"]
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    served = "pipeline-qwen25_7b"
    argv = rpb.server_argv(served, qwen, 8732, 0.25, "bfloat16", 1, False)
    assert argv[:3] == [str(rpb.RUNTIMES["beast"]["vllm"]), "serve", str(qwen)]
    ours = {"--served-model-name": served, "--port": "8732"}
    ours["--gpu-memory-utilization"] = "0.25"
    assert options(argv[3:]) == {**options(original), **ours}
    rpb.check_flags(argv)
    for wrong in (["--no-async-scheduling"], ["--trust-remote-code"]):
        with pytest.raises(rpb.Refuse, match="flags"):
            rpb.check_flags(argv + wrong)
    with pytest.raises(rpb.Refuse, match="flags"):
        rpb.check_flags(rpb.server_argv(served, qwen, 8732, 0.25, "bfloat16", 4, False))


@core
def test_refuses_xiaoyi_names_and_ports():
    for name in ["exaone_8b", "exaone_32b", "teammate-qwen25-7b", "nlp576-qwen7b", "x"]:
        with pytest.raises(rpb.Refuse, match="served name"):
            rpb.check_name_and_port(name, 8732)
    for name in QWEN3:  # her served names for the Qwen3 pair
        with pytest.raises(rpb.Refuse, match="served name"):
            rpb.check_name_and_port(name, 8732)
    for port in [8722, 8723, 8576, 8705, 8725]:
        with pytest.raises(rpb.Refuse, match="port"):
            rpb.check_name_and_port(SERVED, port)
    rpb.check_name_and_port(SERVED, 8732)
    rpb.check_name_and_port("pipeline-exaone_32b", 8733)


# ---- B. Protocol digest and cache key ----


@core
@needs_checkpoint
def test_protocol_digest_fields(monkeypatch, tmp_path):
    def server(**changes):
        args = dict(
            served=SERVED,
            model_path=MODEL,
            port=8732,
            util=0.45,
            dtype=PINNED["dtype"],
            max_num_seqs=PINNED["max_num_seqs"],
            trust_remote_code=PINNED["trust_remote_code"],
        )
        args.update(changes)
        return rpb.server_record(1, rpb.server_argv(**args), [1])

    def digest(record=None, revision=REVISION):
        return rpb.digest(rpb.build_protocol(record or server(), MODEL, revision))

    base = digest()
    assert digest(server(served="pipeline-other")) != base
    assert digest(revision="0" * 40) != base
    other_dtype = "bfloat16" if PINNED["dtype"] == "half" else "half"
    assert digest(server(dtype=other_dtype)) != base
    assert digest(server(max_num_seqs=PINNED["max_num_seqs"] + 1)) != base
    with monkeypatch.context() as m:
        m.setattr(rpb, "ENABLE_THINKING", True)
        assert digest() != base
    changed = tmp_path / "pipeline.py"
    changed.write_bytes(rpb.PIPELINE.read_bytes() + b"\n")
    with monkeypatch.context() as m:
        m.setattr(rpb, "PIPELINE", changed)
        assert digest() != base
    # Resource-only flags do not change the protocol.
    assert digest(server(port=8733)) == base
    assert digest(server(util=0.62)) == base


@core
@needs_her_checkpoints
@needs_the_exaone_runs_tree
@needs_records(EXAONE_SERVER, EXAONE_RUN / "run_manifest.json")
def test_committed_exaone_run_keeps_its_launch_and_protocol():
    # The 7.8B run in runs/ must stay this runner's EXAONE launch and protocol, or
    # its records could no longer be resumed, replayed or compared.
    out = BASE / "runs/pipeline-exaone_8b"
    server, manifest = load(out / "server.json"), load(out / "run_manifest.json")
    rpb.check_flags(server["argv"])
    protocol = rpb.build_protocol(server, EXAONE_8B, REV_8B)
    assert protocol == manifest["protocol"]
    assert rpb.digest(protocol) == manifest["protocol_digest"]


@core
def test_digest_hashes_each_backbones_own_files(tmp_path, monkeypatch):
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", fake_venv(tmp_path, "0.32.0"))
    extra = ("generation_config.json", "chat_template.jinja")
    entry = dict(rpb.BACKBONES["qwen25_7b"], name="org/template-model")
    entry["digest_files"] = rpb.TOKENIZER_FILES + extra
    monkeypatch.setitem(rpb.BACKBONES, "template_model", entry)
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    model = snapshot(tmp_path, "org/template-model", REV_QWEN)
    for path in (qwen, model):
        (path / "generation_config.json").write_text('{"eos_token_id": 1}')
        (path / "chat_template.jinja").write_text("{{ messages }}")

    def protocol(path):
        argv = rpb.server_argv("pipeline-t", path, 8732, 0.25, "bfloat16", 1, False)
        server = rpb.server_record(1, argv, [0])
        return rpb.build_protocol(server, path, REV_QWEN)

    assert set(protocol(model)["backbone"]["tokenizer_sha256"]) == set(
        entry["digest_files"]
    )
    # The 7B rows' protocol hashed three files; the calibration keeps that definition.
    assert tuple(protocol(qwen)["backbone"]["tokenizer_sha256"]) == rpb.TOKENIZER_FILES
    before = {path: rpb.digest(protocol(path)) for path in (qwen, model)}
    for path in (qwen, model):
        (path / "chat_template.jinja").write_text("{{ messages }}!")
    assert rpb.digest(protocol(model)) != before[model]
    assert rpb.digest(protocol(qwen)) == before[qwen]


@core
def test_key_isolated_per_backbone(tmp_path, fake):
    client_8b, _ = ask(transport(tmp_path, fake))
    fake.model = "pipeline-exaone_32b"
    t32 = transport(tmp_path, fake, served="pipeline-exaone_32b", revision=REV_32B)
    client_32b, _ = ask(t32)
    assert client_8b.keys != client_32b.keys
    assert len(fake.payloads) == 2  # the 32B call was not served from the 8B cache
    # The name alone does not separate caches: revision and protocol are in the key.
    fake.model = SERVED
    ask(transport(tmp_path, fake, revision="0" * 40))
    assert len(fake.payloads) == 3
    ask(transport(tmp_path, fake, protocol="q" * 64))
    assert len(fake.payloads) == 4
    assert len(list((tmp_path / "requests").glob("*.json"))) == 4


@core
@pytest.mark.parametrize(
    "field",
    [
        "request",
        "prompt_token_ids",
        "model_revision",
        "protocol",
        "response.model",
        "result",
    ],
)
def test_cache_hit_verified(tmp_path, fake, field):
    ask(transport(tmp_path, fake))
    [path] = (tmp_path / "requests").glob("*.json")
    record = load(path)
    if field == "request":
        record["request"]["max_tokens"] = 61
    elif field == "prompt_token_ids":
        record["prompt_token_ids"].append(0)
    elif field == "response.model":
        record["response"]["model"] = "exaone_8b"
    elif field == "result":
        record["result"]["text"] = "tampered"
    else:
        record[field] = "tampered"
    path.write_text(json.dumps(record))
    client = rpb.QuestionClient(transport(tmp_path, fake))
    with pytest.raises(rpb.Abort, match="cache record"):
        client.call(MESSAGES, **DECODING)
    assert client.keys == [] and len(fake.payloads) == 1


# ---- C. Transport (fake server) ----


@core
def test_payload_shape(tmp_path, fake):
    ask(transport(tmp_path, fake))
    assert fake.payloads == [
        dict(
            model=SERVED,
            messages=MESSAGES,
            temperature=0,
            top_p=1.0,
            seed=576,
            max_tokens=60,
            repetition_penalty=1.05,
            chat_template_kwargs={"enable_thinking": False},
        )
    ]


@core
def test_no_template_kwargs_for_a_mistral_mode_server(tmp_path, fake, monkeypatch):
    # vLLM 0.32 answers 400 to any chat request with chat_template_kwargs when the
    # server uses a Mistral tokenizer (vllm/tokenizers/mistral.py:146). Thinking
    # stays off there through mistral_common's default reasoning_effort "none".
    t = transport(tmp_path, fake)
    t.template_kwargs = False
    ask(t)
    assert "chat_template_kwargs" not in fake.payloads[0]
    assert {k: v for k, v in fake.payloads[0].items() if k != "messages"} == dict(
        model=SERVED, top_p=1.0, seed=576, max_tokens=60, temperature=0
    ) | {"repetition_penalty": 1.05}
    entry = rpb.BACKBONES["mistral_small4_119b"]
    mistral = snapshot(tmp_path, entry["name"], entry["revision"])
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    assert rpb.sends_template_kwargs(mistral) is False
    assert rpb.sends_template_kwargs(qwen) is True
    # Qwen3 and Qwen3.5 turn thinking off only through these kwargs, as Xiaoyi's
    # client did (work/external_matrix.py in her course tree).
    for repo, revision in QWEN3.values():
        assert rpb.sends_template_kwargs(snapshot(tmp_path, repo, revision)) is True


@core
def test_reply_shape(tmp_path, fake):
    fake.reply = lambda payload: None
    fake.finish_reason = "length"
    _, result = ask(transport(tmp_path, fake))
    expected = dict(
        text="",
        prompt_tokens=fake_count(MESSAGES),
        completion_tokens=1,
        finish_reason="length",
    )
    assert result == expected


@core
def test_model_id_mismatch_aborts(tmp_path, fake):
    fake.model = "exaone_8b"
    with pytest.raises(rpb.Abort, match="model"):
        ask(transport(tmp_path, fake))
    assert not list(tmp_path.rglob("*.json"))


@core
def test_token_parity_mismatch_aborts(tmp_path, fake):
    fake.token_delta = 1
    with pytest.raises(rpb.Abort, match="token"):
        ask(transport(tmp_path, fake))
    assert not list(tmp_path.rglob("*.json"))


@core
def test_context_overflow_before_request(tmp_path, fake):
    t = transport(tmp_path, fake)
    limit = [{"role": "user", "content": "w " * (32768 - 60 - 3)}]
    over = [{"role": "user", "content": "w " * (32768 - 60 - 3 + 1)}]
    with pytest.raises(ValueError, match="context_overflow"):
        ask(t, over)
    assert fake.payloads == []
    ask(t, limit)  # exactly at the limit is allowed
    assert len(fake.payloads) == 1
    row = dict(
        question_id="synthetic-long",
        question="What is it?",
        documents=[dict(text="w " * 33000)],
    )
    record = rpb.answer(row, "evidence_map", t)
    assert record["status"] == "error" and record["accepted_answers"] == []
    assert "context_overflow" in record["error"]


def test_concurrent_dedupe(tmp_path, fake):
    fake.delay = 0.3
    t = transport(tmp_path, fake)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: ask(t)[1], range(4)))
    assert len(fake.payloads) == 1 and len(t.fresh) == 1
    assert all(r == results[0] for r in results)


@core
def test_http_error_receipt_no_retry(tmp_path, fake):
    fake.status = 400
    with pytest.raises(rpb.RequestFailed) as first:
        ask(transport(tmp_path, fake))
    [receipt] = (tmp_path / "request_failures").glob("*.json")
    assert "scripted failure" in load(receipt)["body"]
    assert len(fake.payloads) == 1
    fake.status = 200
    with pytest.raises(rpb.RequestFailed) as second:
        ask(transport(tmp_path, fake))
    assert len(fake.payloads) == 1  # never retried
    assert str(second.value) == str(first.value)  # a replayed failure stays identical
    assert not list((tmp_path / "requests").glob("*.json"))


@core
def test_connection_refused_aborts(tmp_path):
    t = rpb.Transport(
        served=SERVED,
        port=free_port(),
        tokenizer=FakeTokenizer(),
        revision=REV_8B,
        protocol="p" * 64,
        directory=tmp_path,
    )
    with pytest.raises(rpb.Abort, match="unreachable"):
        ask(t)
    assert not list(tmp_path.rglob("*.json"))


@core
@needs_checkpoint
def test_dead_server_aborts_run(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    fake.drop = True
    assert run("--method", "evidence_map", "--smoke") == 3
    assert fake.payloads  # it got past the identity check and tried
    assert not list(out.rglob("questions/*.json"))
    assert not list(out.rglob("request_failures/*.json"))
    assert not list(out.rglob("finished.json"))


@core
@needs_checkpoint
def test_no_server_refuses_run(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    fake.close()
    assert run("--method", "evidence_map", "--smoke") == 1
    assert not (out / "smoke").exists()


@core
def test_replay_offline(tmp_path, fake, monkeypatch):
    ask(transport(tmp_path, fake))
    monkeypatch.setattr(rpb.urllib.request, "urlopen", boom)
    t = transport(tmp_path, fake, replay=True)
    assert ask(t)[1]["text"] == "{}"
    with pytest.raises(rpb.Abort, match="replay"):
        ask(t, [{"role": "user", "content": "never asked"}])


# ---- D. Tokenizer ----


@core
@needs_her_checkpoints
@pytest.mark.parametrize("model", [EXAONE_8B, EXAONE_32B])
def test_exaone_preflight_tcr(model):
    ids = rpb.chat_ids(real_tokenizer(model), [{"role": "user", "content": PROBE}])
    assert type(ids) is list and all(type(i) is int for i in ids)
    assert len(ids) == 63
    assert (
        hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] == "e8880fee711f54ac"
    )


@core
@needs_her_checkpoints
def test_enable_thinking_noop_exaone():
    tokenizer = real_tokenizer(EXAONE_8B)
    messages = [{"role": "user", "content": PROBE}]
    without = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    assert list(without) == rpb.chat_ids(tokenizer, messages)


@core
@needs_her_checkpoints
def test_exaone_ids_match_vllm_server():
    golden = load(SERVER_IDS)
    row = next(
        r for r in rpb.load_inputs() if r["question_id"] == golden["question_id"]
    )
    content = rpb.RICK.EXTRACT.format(
        question=row["question"], document=row["documents"][0]["text"]
    )
    assert hashlib.sha256(content.encode()).hexdigest() == golden["content_sha256"]
    messages = [{"role": "user", "content": content}]
    assert rpb.chat_ids(real_tokenizer(EXAONE_8B), messages) == golden["server_ids"]


@core
@needs_her_checkpoints
@pytest.mark.parametrize("model", [EXAONE_8B, EXAONE_32B])
def test_exaone_tokenizer_follows_tokenizer_json(model):
    from tokenizers import Tokenizer

    tokenizer = real_tokenizer(model)
    messages = [{"role": "user", "content": NFKC_TEXT}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    raw = Tokenizer.from_file(str(model / "tokenizer.json"))
    expected = raw.encode(text, add_special_tokens=False).ids
    assert rpb.chat_ids(tokenizer, messages) == expected


@core
@needs_beast
def test_beast_qwen_snapshot_is_the_7b_rows_checkpoint():
    assert rpb.backbone_key(QWEN_HUB) == "qwen25_7b"
    rpb.check_revision(QWEN_HUB, REV_QWEN)
    pinned = load(SOURCE / "planning/teammate_20261115/protocol.json")["code_hashes"]
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        assert rpb.sha256(QWEN_HUB / name) == pinned[f"models/{QWEN_7B.name}/{name}"]
    beast = rpb.RUNTIMES["beast"]
    assert rpb.installed_vllm_version(beast["vllm"]) == beast["vllm_version"]


BEAST_SNAPSHOTS = dict(
    qwen25_7b=QWEN_HUB,
    llama33_70b_fp8=hub_snapshot(
        "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
        "f50dbad2c84590ca17dc51e207c34321b65ff14b",
    ),
    gemma4_31b=hub_snapshot(
        "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"
    ),
    mistral_small4_119b=hub_snapshot(
        "mistralai/Mistral-Small-4-119B-2603",
        "a11f36bebf709121056b1dbcc943d1c6afbe494d",
    ),
    deepseek_v4_flash=hub_snapshot(
        "deepseek-ai/DeepSeek-V4-Flash-0731", "7872f01b1d1fe23eabc4c98b48bffcef5a386062"
    ),
    qwen3_32b=hub_snapshot(*QWEN3["qwen3_32b"]),
    qwen35_35b=hub_snapshot(*QWEN3["qwen35_35b"]),
)


@core
@needs_beast
@pytest.mark.parametrize("key", sorted(BEAST_SNAPSHOTS))
def test_beast_snapshots_are_the_pinned_ones(key):
    path = BEAST_SNAPSHOTS[key]
    assert rpb.backbone_key(path) == key
    rpb.check_revision(path, rpb.BACKBONES[key]["revision"])
    for name in rpb.BACKBONES[key]["digest_files"]:
        assert (path / name).is_file(), name


# The readiness probe's four prompts, and the ids vLLM 0.32's own tokenizer gave for
# them on beast (2026-11-25; the Qwen3 pair 2026-11-29, in vLLM's default mode, which
# resolves to hf for them), in each server's tokenizer mode: (count, sha256 of the
# JSON id list, first 12 hex).
PROBE_MESSAGES = load(BASE / "tests/data/tokprobe_messages.json")
VLLM_032_IDS = dict(
    qwen25_7b=[(66, "17f0eba66131"), (51, "7fd0996eb863")]
    + [(606, "e2e576f35ed0"), (2120, "e504555016a9")],
    llama33_70b_fp8=[(72, "d2098747dd3a"), (56, "bfb010619e2d")]
    + [(605, "e47f7bbe8e80"), (1928, "1f98dfd0445b")],
    gemma4_31b=[(55, "180f3c216c8a"), (33, "f39169a24fe2")]
    + [(607, "150623b7bdc2"), (2067, "552eadd6cce1")],
    mistral_small4_119b=[(52, "ba000e106cd1"), (37, "a5f854c43a69")]
    + [(601, "262a1dd4c712"), (2094, "bcc0f53a8bef")],
    deepseek_v4_flash=[(41, "2f8c3621a4e3"), (24, "1973bf775b30")]
    + [(575, "516b90e35428"), (1887, "43966eb84c65")],
    qwen3_32b=[(49, "b055e935410c"), (34, "b8abcfd41d20")]
    + [(589, "29a0692521b5"), (2103, "d66f9d8debc6")],
    qwen35_35b=[(52, "ba404842880a"), (34, "91e5bfc359ac")]
    + [(604, "1bbc581ea69c"), (2093, "0e623199ade5")],
)


@core
@needs_beast
@pytest.mark.parametrize("key", sorted(VLLM_032_IDS))
def test_ids_match_vllm_032(key):
    path = BEAST_SNAPSHOTS[key]
    tokenizer = rpb.load_tokenizer(path, rpb.client_mode(path))
    for (case, messages), want in zip(PROBE_MESSAGES.items(), VLLM_032_IDS[key]):
        ids = rpb.chat_ids(tokenizer, messages)
        found = (len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12])
        assert found == want, case
    if key == "mistral_small4_119b":  # mistral mode leaves out the Le Chat prompt
        text = tokenizer.tokenizer.decode(ids)
        assert "[INST]" in text and "[SYSTEM_PROMPT]" not in text


@core
@pytest.mark.parametrize(
    "key, sizes, specific",
    [
        ("llama33_70b_fp8", (1, 2), ["--tokenizer-mode", "hf"]),
        ("gemma4_31b", (1, 2), ["--language-model-only", "--tokenizer-mode", "hf"]),
        (
            "mistral_small4_119b",
            (2,),
            ["--config-format", "mistral", "--load-format", "mistral"]
            + ["--tokenizer-mode", "mistral"],
        ),
        ("deepseek_v4_flash", (2,), ["--tokenizer-mode", "deepseek_v4"]),
    ],
)
def test_beast_batched_launches(tmp_path, key, sizes, specific):
    # The launch of every later beast run: EXAONE's batched flags (max-num-seqs 4,
    # 8192 batched tokens, no async scheduling) in bf16, eager, no prefix caching,
    # generation config vllm, seed 576, no remote code.
    entry = rpb.BACKBONES[key]
    path = snapshot(tmp_path, entry["name"], entry["revision"])
    assert entry["tp"] == sizes and entry["limitation"] == rpb.BEAST_LIMITATION
    for tp in sizes:
        argv = rpb.server_argv(
            f"pipeline-{key}", path, 8732, 0.9, "bfloat16", 4, False, tp
        )
        rpb.check_flags(argv)
        exaone = rpb.server_argv("pipeline-e", EXAONE_8B, 8732, 0.9, "half", 4, True)
        common = options(exaone[3:])
        want = {k: v for k, v in common.items() if k != "--trust-remote-code"}
        want.update({"--served-model-name": f"pipeline-{key}", "--dtype": "bfloat16"})
        want.update(options(specific))
        if tp > 1:
            want["--tensor-parallel-size"] = str(tp)
        assert options(argv[3:]) == want


def xiaoyi_launch(key, port, *extra):
    """Xiaoyi's external-matrix launch of `key` (planning/external_matrix_20261124/
    <key>_engine_launch.json, .args[3:])."""
    args = ["--served-model-name", key, "--host", "127.0.0.1", "--port", port]
    args += ["--dtype", "bfloat16", "--max-model-len", "32768"]
    args += ["--gpu-memory-utilization", "0.72", "--max-num-seqs", "8"]
    args += ["--max-num-batched-tokens", "8192", "--enforce-eager"]
    args += ["--generation-config", "vllm", "--seed", "576"]
    return args + ["--no-enable-prefix-caching", "--no-async-scheduling", *extra]


QWEN3_LAUNCH = dict(
    qwen3_32b=xiaoyi_launch("qwen3_32b", "8720"),
    qwen35_35b=xiaoyi_launch(
        "qwen35_35b", "8721", "--quantization", "moe_wna16", "--language-model-only"
    ),
)
# The flags our entries add to hers. On vLLM 0.32 on H200 each selects a kernel
# family her vLLM 0.17.1 used on L40S where 0.32 would pick another: Marlin for AWQ
# (0.32: Machete), FLA Triton for GDN prefill (FlashInfer), Triton for the int4
# experts (Humming). Hers ran those experts on Triton only in steps of over 192
# tokens and on CUDA moe_wna16_gemm in the rest (every decode-only step), a split no
# 0.32 backend has; the entry's limitation says so.
KERNEL_PINS = dict(
    qwen3_32b=["--linear-backend", "marlin"],
    qwen35_35b=["--moe-backend", "triton", "--gdn-prefill-backend", "triton"],
)


@core
def test_qwen3_snapshots_key_to_their_entries(tmp_path):
    for key, (repo, revision) in QWEN3.items():
        path = snapshot(tmp_path, repo, revision)
        assert rpb.backbone_key(path) == key
        rpb.check_revision(path, revision)
        with pytest.raises(rpb.Refuse, match="revision"):
            rpb.check_revision(path, "0" * 40)
        assert rpb.runtime(path) is rpb.RUNTIMES["beast"]
        assert rpb.client_mode(path) == "hf"  # tokenizer.json; vLLM's auto mode is hf
        # Her flat copy keys by its bare dir name and stays refused: our runs serve
        # the hub snapshot of the same revision.
        with pytest.raises(rpb.Refuse, match="pinned backbone"):
            rpb.backbone_key(XIAOYI / "models" / repo.split("/")[1])
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    assert rpb.backbone_key(qwen) == "qwen25_7b"


@core
@pytest.mark.parametrize("key", sorted(QWEN3))
def test_qwen3_launches_are_xiaoyis_plus_kernel_pins(tmp_path, key):
    # Her launch in her order, ours in name, port and memory share, then the kernel
    # pins; one GPU, no remote code, no tokenizer mode (vLLM's default, as in hers).
    entry, path = rpb.BACKBONES[key], snapshot(tmp_path, *QWEN3[key])
    assert entry["runtime"] == "beast" and entry["tp"] == (1,)
    assert "tokenizer_mode" not in entry
    # The default wait (READY_SECONDS) covers a first launch that compiles its
    # Triton MoE and FLA kernels into new per-name caches.
    assert "ready_seconds" not in entry
    served = f"pipeline-{key}"
    flags = (entry["dtype"], entry["max_num_seqs"], entry["trust_remote_code"])
    argv = rpb.server_argv(served, path, 8732, 0.5, *flags)
    want = list(QWEN3_LAUNCH[key])
    for name, value in [
        ("--served-model-name", served),
        ("--port", "8732"),
        ("--gpu-memory-utilization", "0.5"),
    ]:
        want[want.index(name) + 1] = value
    vllm = str(rpb.RUNTIMES["beast"]["vllm"])
    assert argv == [vllm, "serve", str(path), *want, *KERNEL_PINS[key]]
    rpb.check_flags(argv)
    # Any other launch is refused before a chat call: without the pins, without one
    # of her switches (Qwen3.5: --language-model-only), max-num-seqs 4, two GPUs, or
    # remote code.
    wrong = [argv[: -len(KERNEL_PINS[key])], argv + ["--trust-remote-code"]]
    switches = [name for name, value in options(want).items() if value is True]
    wrong += [[a for a in argv if a != name] for name in switches]
    wrong.append(rpb.server_argv(served, path, 8732, 0.5, "bfloat16", 4, False))
    wrong.append(rpb.server_argv(served, path, 8732, 0.5, "bfloat16", 8, False, 2))
    for launch in wrong:
        with pytest.raises(rpb.Refuse, match="flags"):
            rpb.check_flags(launch)


@core
@needs_her_checkpoints
@pytest.mark.parametrize("key", sorted(QWEN3))
def test_qwen3_entries_follow_xiaoyis_files(key):
    # Her protocol names the repo, revision and dtype; her launch file is the literal.
    plan = XIAOYI / "planning/external_matrix_20261124"
    protocol = load(plan / "protocol.json")
    spec = protocol["models"][key]
    entry = rpb.BACKBONES[key]
    assert (spec["repository"], spec["revision"]) == QWEN3[key]
    assert (entry["name"], entry["revision"]) == QWEN3[key]
    assert spec["compute_dtype"] == entry["dtype"]
    # Her client's requests at a time per method (work/external_matrix.py in her
    # course tree), which score sets beside the full run's own in each scored row.
    assert entry["baseline_workers"] == protocol["workers"] == 8
    launch = load(plan / f"{key}_engine_launch.json")
    assert launch["args"][2] == str(XIAOYI / "models" / spec["name"])
    assert launch["args"][3:] == QWEN3_LAUNCH[key]


@core
def test_qwen3_digests_hash_their_template_files(tmp_path, monkeypatch):
    # Qwen3's chat template is inside tokenizer_config.json; Qwen3.5 also ships it as
    # chat_template.jinja. Both hash generation_config.json, whose eos ids vLLM 0.32
    # still adds as stop ids under --generation-config vllm.
    vllm = fake_venv(tmp_path / "venv", "0.32.0")
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    generation, template = ("generation_config.json",), ("chat_template.jinja",)
    files = rpb.TOKENIZER_FILES + generation
    assert rpb.BACKBONES["qwen3_32b"]["digest_files"] == files
    assert rpb.BACKBONES["qwen35_35b"]["digest_files"] == files + template
    paths = {key: snapshot(tmp_path, *QWEN3[key]) for key in QWEN3}
    for path in paths.values():
        (path / "generation_config.json").write_text('{"eos_token_id": [1, 2]}')
        (path / "chat_template.jinja").write_text("{{ messages }}")

    def protocol(key):
        entry = rpb.BACKBONES[key]
        flags = (entry["dtype"], entry["max_num_seqs"], False)
        argv = rpb.server_argv(f"pipeline-{key}", paths[key], 8732, 0.5, *flags)
        server = rpb.server_record(1, argv, [0])
        return rpb.build_protocol(server, paths[key], QWEN3[key][1])

    def digests():
        return {key: rpb.digest(protocol(key)) for key in QWEN3}

    for key in QWEN3:
        hashed = protocol(key)["backbone"]["tokenizer_sha256"]
        assert tuple(hashed) == rpb.BACKBONES[key]["digest_files"]
    before = digests()
    for path in paths.values():
        (path / "chat_template.jinja").write_text("{{ messages }}!")
    edited = digests()
    assert edited["qwen35_35b"] != before["qwen35_35b"]
    assert edited["qwen3_32b"] == before["qwen3_32b"]
    for path in paths.values():
        (path / "generation_config.json").write_text('{"eos_token_id": [1]}')
    assert all(digests()[key] != edited[key] for key in QWEN3)


@core
def test_qwen3_entries_take_the_paired_limitation():
    # Both have Xiaoyi's external baselines (7 of 8 complete each in her analysis/
    # external_matrix_20261124/Model_Method_Matrix.csv), so BEAST_LIMITATION ("no
    # external baselines") would be false in their scored rows. Each entry adds its
    # kernels: what its pins keep of hers, and what differs with or without a flag.
    # A first version of this text overstated sameness ("as in hers") and left out
    # the model runners, the builds, the measured batch effect and her earlier
    # same-label rows.
    text = rpb.PAIRED_LIMITATION
    assert "no external baselines" not in text
    facts = [
        "vLLM 0.32 (V2 model runner) on one H200",
        # Beast's env was read after the runs; the text names that record.
        "torch 2.13.0+cu130, Triton 3.7.1 and transformers 5.19 per "
        "docs/2026-11-29/cse576-results/beast-env-versions.txt",
        "external_matrix_20261124 baselines",
        "vLLM 0.17.1 (V1 model runner, torch 2.10.0+cu128, Triton 3.6.0, "
        "transformers 4.57.6) on one L40S",
        "same checkpoint revision",
        "max-num-seqs 8",
        "different build on a different GPU",
        "the same penalty rule in different code",
        # Her 75-row table rows with these labels are from another run.
        "backbones_20261113",
        "prefix caching on for Qwen3-32B and off for Qwen3.5",
        "batch composition",
        "one request at a time",
        "request cache",
    ]
    if any(KERNEL_PINS.values()):
        facts.append("kernel-selection flags")
    for fact in facts:
        assert fact in text, fact
    kernels = dict(
        # Measured on each run: replies at one request at a time (smoke) against
        # up to 8 (full) for identical requests.
        qwen3_32b=[
            "7 of 76 identical requests",
            "1 of 18 smoke records",
            "answer match unchanged",
            "AWQ linear layers on Marlin, the family hers used",
            "gptq_marlin_repack, where hers ran awq_marlin_repack",
            "FlashAttention 3, hers on FlashAttention 2",
        ],
        # Hers ran CUDA moe_wna16_gemm where tokens x 8 (top-k) / 256 experts <= 6.
        qwen35_35b=[
            "15 of 81 identical requests",
            "0 of 18 smoke records",
            "int4 experts on Triton in every step",
            "CUDA moe_wna16_gemm in steps of at most 192 tokens",
            "GDN prefill on the FLA Triton chunk kernel, the family hers used",
            "vLLM 0.32's revised FLA code",
            "only in decode-only steps",
            "through the chunk kernel",
            "FlashAttention 3, hers on FlashAttention 2",
        ],
    )
    for key, found in kernels.items():
        # score sets the full run's requests at a time beside her client's 8.
        assert rpb.BACKBONES[key]["baseline_workers"] == 8, key
        limitation = rpb.BACKBONES[key]["limitation"]
        assert limitation.startswith(text + "; on this server "), key
        assert "; kernels: " in limitation, key
        pins = KERNEL_PINS[key]
        named = [" ".join(pins[i : i + 2]) for i in range(0, len(pins), 2)]
        for fact in found + named:
            assert fact in limitation, (key, fact)
        assert "keep kernel families" not in limitation, key
        assert "as in hers" not in limitation, key
        # Readers split the column on "; ": none may sit inside parentheses.
        depth = 0
        for i, ch in enumerate(limitation):
            depth += {"(": 1, ")": -1}.get(ch, 0)
            assert not (depth and limitation.startswith("; ", i)), (key, i)
        assert depth == 0, key


@core
@needs_her_checkpoints
@pytest.mark.parametrize("key", sorted(QWEN3))
def test_qwen3_client_turns_thinking_off(tmp_path, key):
    # Her flat copies hold the same tokenizer, template and generation files as the
    # beast snapshots (sha256). With enable_thinking false both templates close an
    # empty think block; without it Qwen3.5's opens one, so it would think.
    repo, revision = QWEN3[key]
    flat = XIAOYI / "models" / repo.split("/")[1]
    path = snapshot(tmp_path, repo, revision, source=flat)
    for name in rpb.BACKBONES[key]["digest_files"]:
        if not (path / name).exists():
            shutil.copy(flat / name, path / name)
    tokenizer = rpb.load_tokenizer(path, rpb.client_mode(path))
    render = functools.partial(
        tokenizer.apply_chat_template,
        MESSAGES,
        tokenize=False,
        add_generation_prompt=True,
    )
    off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert render(enable_thinking=rpb.ENABLE_THINKING).endswith(off)
    default = dict(qwen3_32b="assistant\n", qwen35_35b="assistant\n<think>\n")
    assert render().endswith("<|im_start|>" + default[key])
    # The client's ids on the readiness probe equal vLLM 0.32's own on beast.
    for (case, messages), want in zip(PROBE_MESSAGES.items(), VLLM_032_IDS[key]):
        ids = rpb.chat_ids(tokenizer, messages)
        found = (len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12])
        assert found == want, case


@core
def test_chain_sends_workers_to_the_full_runs_only(tmp_path):
    # chain.sh's two full runs take WORKERS when it is set (Xiaoyi's client sent 8
    # requests at a time); unset, they keep run's default. The gates always send one
    # at a time and the replays read only the cache, so neither takes it.
    shutil.copy(BASE / "chain.sh", tmp_path / "chain.sh")
    calls, python = tmp_path / "calls.txt", tmp_path / "python"
    python.write_text(f'#!/bin/sh\necho "$*" >> {calls}\n')
    python.chmod(0o755)
    command = ["sh", str(tmp_path / "chain.sh"), "qwen3_32b", "/s", "r", "8732"]
    for workers in (None, "8"):
        calls.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if k != "WORKERS"}
        env.update(P=str(python), **({"WORKERS": workers} if workers else {}))
        subprocess.run(command, env=env, check=True, capture_output=True, timeout=60)
        steps = calls.read_text().splitlines()
        # smoke, its replay, the repeat check, 2 full runs, their 2 replays, stop
        assert len(steps) == 8
        gates = {"--smoke", "--repeat-check", "--replay"}
        full = [s for s in steps if " run " in s and not gates & set(s.split())]
        assert [s.split("--method ")[1].split()[0] for s in full] == [
            "evidence_map",
            "evidence_map_memory",
        ]
        flagged = [s for s in steps if "--workers" in s.split()]
        if workers is None:
            assert flagged == []
        else:
            assert flagged == full
            assert all(s.endswith(f"--workers {workers}") for s in full)


@core
def test_chain_needs_the_python_setting(tmp_path):
    # chain.sh runs the runner with $P, the Python of the environment that has vLLM;
    # unset, it stops before its first step and names the setting.
    shutil.copy(BASE / "chain.sh", tmp_path / "chain.sh")
    env = {k: v for k, v in os.environ.items() if k not in ("P", "WORKERS")}
    command = ["sh", str(tmp_path / "chain.sh"), "qwen3_32b", "/s", "r", "8732"]
    found = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert found.returncode != 0
    assert "set P" in found.stderr
    assert "== " not in found.stdout


@core
def test_chain_needs_the_team_repo_setting(tmp_path):
    # Every step imports the runner, which stops without CONFLICT_AWARE_RAG; unset or
    # empty, chain.sh stops before its first step and names the setting, instead of
    # running every step, `stop` included, into that refusal and ending with exit 0.
    shutil.copy(BASE / "chain.sh", tmp_path / "chain.sh")
    calls, python = tmp_path / "calls.txt", tmp_path / "python"
    python.write_text(f'#!/bin/sh\necho "$*" >> {calls}\n')
    python.chmod(0o755)
    command = ["sh", str(tmp_path / "chain.sh"), "qwen3_32b", "/s", "r", "8732"]
    for settings in ({}, dict(CONFLICT_AWARE_RAG="")):
        env = {k: v for k, v in os.environ.items() if k not in SETTINGS + ("WORKERS",)}
        env.update(P=str(python), **settings)
        found = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=60
        )
        assert found.returncode != 0
        assert "set CONFLICT_AWARE_RAG" in found.stderr
        assert "== " not in found.stdout
        assert not calls.exists()


@core
def test_tokenizer_mode_sets_the_server_flag_and_the_client(monkeypatch, tmp_path):
    # Entries without a mode keep vLLM's default and the checkpoint's tokenizer.json.
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    argv = rpb.server_argv("pipeline-q", qwen, 8732, 0.25, "bfloat16", 1, False)
    assert "--tokenizer-mode" not in argv
    entry = dict(rpb.BACKBONES["qwen25_7b"], name="org/mode-model")
    model = snapshot(tmp_path, "org/mode-model", REV_QWEN)
    for mode in ("hf", "mistral", "deepseek_v4"):
        monkeypatch.setitem(
            rpb.BACKBONES, "mode_model", dict(entry, tokenizer_mode=mode)
        )
        argv = rpb.server_argv("pipeline-m", model, 8732, 0.25, "bfloat16", 1, False)
        assert options(argv[3:])["--tokenizer-mode"] == mode
        rpb.check_flags(argv)
    # mistral and deepseek_v4 use vLLM's own tokenizer, called as the server's renderer
    # calls it (vllm/renderers/mistral.py:76, deepseek_v4.py:55 at 0.32.0) with the
    # chat endpoint's kwargs (entrypoints/openai/chat_completion/protocol.py:621).
    calls = []

    class Recorder:
        def apply_chat_template(self, *args, **kwargs):
            calls.append((args, kwargs))
            return [7, 8, 9]

    def get_tokenizer(path, tokenizer_mode):
        calls.append((path, tokenizer_mode))
        return Recorder()

    vllm = types.ModuleType("vllm.tokenizers")
    vllm.get_tokenizer = get_tokenizer
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.tokenizers", vllm)
    server = dict(add_generation_prompt=True, continue_final_message=False)
    server.update(return_dict=False)
    # A mistral-mode request carries no chat_template_kwargs (vLLM 0.32 refuses them),
    # so the tokenizer gets no enable_thinking either.
    assert rpb.chat_ids(rpb.load_tokenizer(model, "mistral"), MESSAGES) == [7, 8, 9]
    assert calls == [(str(model), "mistral"), ((MESSAGES,), server)]
    calls.clear()
    assert rpb.chat_ids(rpb.load_tokenizer(model, "deepseek_v4"), MESSAGES) == [7, 8, 9]
    both = dict(conversation=MESSAGES, messages=MESSAGES, enable_thinking=False)
    assert calls == [(str(model), "deepseek_v4"), ((), {**both, **server})]


def test_qwen25_matches_7b_records():
    tokenizer = real_tokenizer(QWEN_7B)
    files = sorted((RUNS_7B / "evidence_map/requests").glob("*/*.json"))[::400][:20]
    assert len(files) == 20
    for path in files:
        record = load(path)
        ids = rpb.chat_ids(tokenizer, record["request"]["messages"])
        assert ids == record["prompt_token_ids"]
        assert len(ids) == record["result"]["prompt_tokens"]


# ---- E. Pipeline-wiring parity (golden test) ----


def golden_key(request):
    fields = (
        "messages",
        "max_tokens",
        "temperature",
        "repetition_penalty",
        "top_p",
        "seed",
    )
    return json.dumps({k: request[k] for k in fields}, sort_keys=True)


@core
def test_parity_with_7b_run(tmp_path, fake):
    table = {}
    for method in ("evidence_map", "evidence_map_memory"):
        for qid in GOLDEN:
            for path in (RUNS_7B / method / "requests" / qid).glob("*.json"):
                record = load(path)
                kept = table.setdefault(golden_key(record["request"]), record)
                assert kept["result"] == record["result"]
    misses = []

    def respond(payload):
        record = table.get(golden_key(payload))
        if record is None:
            misses.append(payload)
            return {}
        return dict(record["response"], model="pipeline-test")

    fake.respond = respond
    t = rpb.Transport(
        served="pipeline-test",
        port=fake.port,
        tokenizer=real_tokenizer(QWEN_7B),
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        protocol="p" * 64,
        directory=tmp_path / "full",
    )
    rows = [r for r in rpb.load_inputs() if r["question_id"] in GOLDEN]
    assert len(rows) == 6
    for method in ("evidence_map", "evidence_map_memory"):
        records = rpb.run_questions(rows, method, t, tmp_path / "full" / method, 4)
        for record in records:
            old = load(RUNS_7B / method / "questions" / f"{record['question_id']}.json")
            for field in ("accepted_answers", "status", "native", "request_count"):
                assert record[field] == old[field], (
                    method,
                    record["question_id"],
                    field,
                )
    assert misses == []
    # The shared cache sent every distinct recorded payload exactly once.
    assert len(fake.payloads) == len(table)


# ---- F. Runner behaviour ----


@core
@needs_checkpoint
def test_layout_and_fields(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    pass_gates(run)
    assert run("--method", "evidence_map", "--datasets", "rgb", "--limit", "2") == 0
    files = sorted((out / "full/evidence_map/questions").glob("*.json"))
    assert [f.stem for f in files] == ["rgb-0000", "rgb-0001"]
    record = load(files[0])
    seven_b = set(load(RUNS_7B / "evidence_map/questions/rgb-0000.json"))
    identity = {"backbone", "model_revision", "protocol", "request_keys"}
    assert set(record) == seven_b | identity
    assert record["backbone"] == SERVED and record["model_revision"] == REVISION
    assert record["protocol"] == load(out / "run_manifest.json")["protocol_digest"]
    assert len(record["request_keys"]) == record["request_count"] > 0
    for key in record["request_keys"]:
        assert (out / "full/requests" / f"{key}.json").is_file()
    receipt = load(out / "full/evidence_map/finished.json")
    assert receipt["predictions"] == 2 and receipt["complete"] is True


@core
@needs_checkpoint
def test_full_run_requires_gates(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    full = ("--method", "evidence_map", "--datasets", "rgb", "--limit", "1")
    assert run(*full) == 1  # no smoke yet
    assert fake.payloads == []
    assert run("--method", "evidence_map", "--smoke") == 0
    assert run(*full) == 1  # smoke replay and repeat check still missing
    assert run("--method", "evidence_map", "--smoke", "--replay") == 0
    assert run(*full) == 1  # repeat check still missing
    assert run("--method", "evidence_map", "--repeat-check") == 0
    assert run(*full) == 0


@core
@needs_checkpoint
def test_full_run_accepts_only_listed_readiness_problems(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    fake.finish_reason = "length"  # every call capped: over_3pct_calls_capped
    assert run("--method", "evidence_map", "--smoke") == 2
    assert run("--method", "evidence_map", "--smoke", "--replay") == 2
    assert run("--method", "evidence_map", "--repeat-check") == 2  # capped, identical
    full = ("--method", "evidence_map", "--datasets", "rgb", "--limit", "1")
    capped = ("--accept-readiness", "over_3pct_calls_capped")
    sent = len(fake.payloads)
    assert run(*full) == 1
    assert run(*full, "--accept-readiness", "runtime_errors") == 1  # never acceptable
    assert run(*full, "--accept-readiness", "over_15pct_cards_dropped") == 1  # not it
    assert run("--method", "evidence_map", "--smoke", "--replay", *capped) == 1
    smoke = out / "smoke/evidence_map/finished.json"
    kept = load(smoke)
    rpb.save(smoke, {**kept, "problems": kept["problems"] + ["runtime_errors"]})
    assert run(*full, "--accept-readiness", ",".join(rpb.ACCEPTABLE)) == 1
    assert run(*full, "--accept-readiness", f"{capped[1]},runtime_errors") == 1
    rpb.save(smoke, kept)
    assert len(fake.payloads) == sent and not (out / "full").exists()
    broad = ("--accept-readiness", f"{capped[1]},over_15pct_cards_dropped")
    assert run(*full, *broad) == 0
    receipt = load(out / "full/evidence_map/finished.json")
    assert receipt["accepted_readiness"] == ["over_3pct_calls_capped"]  # only its own
    repeat = out / "repeat/evidence_map/finished.json"
    rpb.save(repeat, {**load(repeat), "identical_repeat": False})
    assert run(*full, *capped) == 1  # a changed repeat is never accepted
    # The acceptance and the full run's own misses both reach the scored rows.
    assert run(*full, "--replay") == 0
    analysis = tmp_path / "analysis"
    args = ("--method", "evidence_map", "--label", "L", "--precision", "P")
    proc = score_cli(out, analysis, *args, "--partial")
    assert proc.returncode == 0, proc.stderr
    scored = load(analysis / "score_receipt.json")
    assert scored["accepted_readiness"] == {"evidence_map": ["over_3pct_calls_capped"]}
    assert scored.get("full_run_readiness") == {
        "evidence_map": ["over_3pct_calls_capped"]
    }
    [row] = read_csv(analysis / "table75_rows.csv")
    assert row["limitation"].count("over_3pct_calls_capped") == 2  # both disclosed


@core
@needs_checkpoint
def test_repeat_check_detects_a_changed_reply(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    assert run("--method", "evidence_map", "--smoke") == 0
    fake.reply = lambda payload: '{"time": "2009", "changes_over_time": false}'
    assert run("--method", "evidence_map", "--repeat-check") == 2
    receipt = load(out / "repeat/evidence_map/finished.json")
    assert (
        receipt["identical_repeat"] is False and "repeat_changed" in receipt["problems"]
    )


@core
@needs_checkpoint
def test_resume_refuses_foreign_record(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    pass_gates(run)
    dest = out / "full/evidence_map/questions/rgb-0000.json"
    dest.parent.mkdir(parents=True)
    shutil.copy(RUNS_7B / "evidence_map/questions/rgb-0000.json", dest)
    sent = len(fake.payloads)
    assert run("--method", "evidence_map", "--datasets", "rgb", "--limit", "1") == 3
    assert len(fake.payloads) == sent  # nothing was asked for it
    assert "backbone" not in load(dest)  # and the 7B record was left as it was


@core
@needs_checkpoint
def test_manifest_mismatch_refuses(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    rpb.save(out / "run_manifest.json", dict(protocol_digest="0" * 64, protocol={}))
    assert run("--method", "evidence_map", "--smoke") == 1
    assert fake.payloads == [] and not (out / "smoke").exists()


@core
@needs_checkpoint
def test_one_run_per_out_dir(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    with (out / "run.lock").open("w") as held:  # another run is using this out dir
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert run("--method", "evidence_map", "--smoke") == 1
    assert fake.payloads == [] and not (out / "smoke").exists()
    assert run("--method", "evidence_map", "--smoke") == 0
    assert run("--method", "evidence_map", "--smoke", "--replay") == 0  # released
    stray = tmp_path / "stray"  # a wrong --out is refused before anything is written
    stray.mkdir()
    command = ["run", "--served-name", SERVED, "--tokenizer", str(MODEL)]
    command += ["--revision", REVISION, "--port", str(fake.port), "--out", str(stray)]
    assert rpb.main(command + ["--method", "evidence_map", "--smoke"]) == 1
    assert list(stray.iterdir()) == []


@needs_checkpoint
def test_subset(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    pass_gates(run)
    assert run("--method", "evidence_map", "--datasets", "rgb", "--limit", "5") == 0
    stems = sorted(p.stem for p in (out / "full/evidence_map/questions").glob("*.json"))
    assert stems == [f"rgb-000{i}" for i in range(5)]
    # Datasets, limit, workers and the out dir stay out of the protocol digest.
    other, run_other, _ = cli(tmp_path / "other", fake)
    pass_gates(run_other)
    command = ("--datasets", "cb", "--limit", "1", "--workers", "2")
    assert run_other("--method", "evidence_map", *command) == 0
    digest = load(out / "run_manifest.json")["protocol_digest"]
    assert load(other / "run_manifest.json")["protocol_digest"] == digest
    # Selection keeps input order across datasets.
    picked = rpb.select_rows(rpb.load_inputs(), ["cb", "rgb"], 1)
    assert [r["question_id"] for r in picked] == ["rgb-0000", "cb-0000"]


def test_error_retained(tmp_path, fake):
    row = next(r for r in rpb.load_inputs() if r["question_id"] == "rgb-0000")
    record = rpb.answer(row, "teammate_plain", transport(tmp_path / "cache", fake))
    assert record["status"] == "error" and record["accepted_answers"] == []
    assert record["error"] == "ValueError('missing_answer_list_marker')"
    method_dir = tmp_path / "out/full/teammate_plain"
    rpb.save(method_dir / "questions/rgb-0000.json", record)
    rpb.save(
        method_dir / "finished.json", dict(predictions=1, complete=True, replay=False)
    )
    rpb.save(
        method_dir / "replay.json", dict(predictions=1, complete=True, replay=True)
    )
    analysis = tmp_path / "analysis"
    args = (
        "--method",
        "teammate_plain",
        "--label",
        "L",
        "--precision",
        "P",
        "--partial",
    )
    proc = score_cli(tmp_path / "out", analysis, *args)
    assert proc.returncode == 0, proc.stderr
    [row] = read_csv(analysis / "summary.csv")
    assert (row["model"], row["n"], row["failed"]) == (
        SERVED[len("pipeline-") :],
        "1",
        "1",
    )


# ---- G. Smoke ----


@core
@needs_checkpoint
def test_smoke_requires_empty_cache(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    rpb.save(out / "smoke/requests/stale.json", {})
    assert run("--method", "evidence_map", "--smoke") == 1
    assert fake.payloads == []


@core
@needs_checkpoint
def test_smoke_real_calls_and_model_id(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    assert run("--method", "evidence_map", "evidence_map_memory", "--smoke") == 0
    for method in ("evidence_map", "evidence_map_memory"):
        receipt = load(out / f"smoke/{method}/finished.json")
        assert receipt["ready"] is True and receipt["predictions"] == 12
        # The gate's denominator is this method's calls, not the invocation's.
        assert receipt["calls"] == sum(s["calls"] for s in receipt["steps"].values())
        invocation = receipt["invocation"]
        assert invocation["fresh_calls"] >= 1
        assert (
            invocation["distinct_keys_used"]
            == invocation["fresh_calls"]
            == len(fake.payloads)
        )
        assert invocation["models_seen"] == [SERVED]
        assert invocation["preemptions_total"] == 0
        assert receipt["workers"] == 1
        # The runner changes after a smoke; each receipt names the code that wrote it.
        runner = hashlib.sha256(Path(rpb.__file__).read_bytes()).hexdigest()
        assert receipt.get("runner_sha256") == runner
    other, run_other, _ = cli(tmp_path / "other", fake)
    fake.model = "exaone_8b"
    assert run_other("--method", "evidence_map", "--smoke") == 3
    assert not list(other.rglob("finished.json"))


@core
@needs_checkpoint
@pytest.mark.parametrize(
    "cards",
    [
        [],
        [
            dict(
                id=SERVED.removeprefix("pipeline-"),
                root=str(MODEL),
                max_model_len=32768,
            )
        ],
        [dict(id=SERVED, root=str(MODEL.parent), max_model_len=32768)],
        [dict(id=SERVED, root=str(MODEL), max_model_len=8192)],
        [dict(id=SERVED, root=str(MODEL), max_model_len=32768)] * 2,
    ],
)
def test_smoke_v1_models(tmp_path, fake, cards):
    out, run, _ = cli(tmp_path, fake)
    fake.cards = cards
    assert run("--method", "evidence_map", "--smoke") == 1
    assert fake.payloads == []


@core
@needs_checkpoint
def test_smoke_server_cmdline(tmp_path, fake):
    argv = pinned_argv(fake.port)
    without = [a for a in argv if a != "--no-enable-prefix-caching"]
    _, run, _ = cli(tmp_path / "a", fake, argv=without)
    assert (
        run("--method", "evidence_map", "--smoke") == 1
    )  # the pinned flags are not all there
    _, run, record = cli(tmp_path / "b", fake)
    for reader in [
        proc_reader(record, env={"CUDA_VISIBLE_DEVICES": "2"}),
        proc_reader(record, env={}),
        proc_reader(record, cmdline=record["cmdline"] + ["--extra"]),
        proc_reader(record, uid=os.getuid() + 1),
    ]:
        assert run("--method", "evidence_map", "--smoke", read_proc=reader) == 1
    assert fake.payloads == []
    assert run("--method", "evidence_map", "--smoke") == 0  # the true reading passes


@needs_checkpoint
def test_smoke_gate_exit_code(tmp_path, fake):
    out, run, _ = cli(tmp_path, fake)
    fake.finish_reason = "length"
    assert run("--method", "evidence_map", "--smoke") == 2
    receipt = load(out / "smoke/evidence_map/finished.json")
    assert receipt["ready"] is False and "over_3pct_calls_capped" in receipt["problems"]


@core
@needs_checkpoint
def test_smoke_replay_identical(tmp_path, fake, monkeypatch):
    out, run, _ = cli(tmp_path, fake)
    assert run("--method", "evidence_map", "--smoke") == 0
    questions = out / "smoke/evidence_map/questions"
    before = {p.name: p.read_text() for p in questions.glob("*.json")}
    monkeypatch.setattr(rpb.urllib.request, "urlopen", boom)
    assert run("--method", "evidence_map", "--smoke", "--replay") == 0
    assert {p.name: p.read_text() for p in questions.glob("*.json")} == before
    receipt = load(out / "smoke/evidence_map/replay.json")
    assert receipt["replay"] is True and receipt["ready"] is True
    tampered = questions / "synthetic-avatar.json"
    record = load(tampered)
    record["accepted_answers"] = ["tampered"]
    tampered.write_text(json.dumps(record))
    assert run("--method", "evidence_map", "--smoke", "--replay") == 3


# ---- H. Scorer ----


@pytest.fixture(scope="module")
def scored_7b(tmp_path_factory):
    analysis = tmp_path_factory.mktemp("scored_7b")
    args = (
        "--method",
        "evidence_map",
        "evidence_map_memory",
        "--model-key",
        "qwen25_7b",
    )
    args += ("--label", "Qwen2.5-7B-Instruct", "--precision", "BF16")
    proc = score_cli(RUNS_7B.parent, analysis, *args)
    assert proc.returncode == 0, proc.stderr
    return analysis


@core
def test_score_reproduces_75row_rows(scored_7b):
    ours = {
        (r["dataset"], r["method"]): r for r in read_csv(scored_7b / "table75_rows.csv")
    }
    reference = {
        (r["dataset"], r["method"]): r
        for r in read_csv(SUPPLEMENT / "results/All_Full_Benchmark_Results.csv")
        if r["model"] == "Qwen2.5-7B-Instruct"
        and r["method"].startswith("Teammate Evidence Map")
    }
    assert len(reference) == 6 and set(ours) == set(reference)
    for key, ref in reference.items():
        for column in [
            "model",
            "precision",
            "metric",
            "dataset",
            "method",
            *rpb_counts(),
        ]:
            assert ours[key][column] == ref[column], (key, column)
        for column in ["answer_match_pct", "strict_set_pct", "labeled_wrong_pct"]:
            assert math.isclose(
                float(ours[key][column]), float(ref[column]), abs_tol=1e-10
            )
    expected = {
        ("ConflictBank-500", "Teammate Evidence Map"): "500 112 45 355 0 0",
        ("RAMDocs", "Teammate Evidence Map"): "500 141 82 191 0 6",
        ("RGB", "Teammate Evidence Map"): "100 41 26 31 0 8",
        ("ConflictBank-500", "Teammate Evidence Map + Memory"): "500 112 45 355 0 0",
        ("RAMDocs", "Teammate Evidence Map + Memory"): "500 141 82 189 0 6",
        ("RGB", "Teammate Evidence Map + Memory"): "100 41 26 31 0 8",
    }
    for key, counts in expected.items():
        assert " ".join(ours[key][c] for c in rpb_counts()) == counts


def rpb_counts():
    return ["n", "answer_match", "strict_set", "labeled_wrong", "failed", "abstained"]


def test_score_columns(scored_7b):
    assert header(scored_7b / "summary.csv") == [
        "model",
        "dataset",
        "method",
        *rpb_counts(),
        "answer_match_pct",
        "strict_set_pct",
        "labeled_wrong_pct",
    ]
    assert header(scored_7b / "per_question.csv") == [
        "model",
        "question_id",
        "dataset",
        "method",
        *rpb_counts()[1:],
    ]
    reference = SUPPLEMENT / "results/All_Full_Benchmark_Results.csv"
    assert header(scored_7b / "table75_rows.csv") == header(reference)
    assert {r["metric"] for r in read_csv(scored_7b / "table75_rows.csv")} == {
        "answer_boundary_v2"
    }
    assert {r["model"] for r in read_csv(scored_7b / "summary.csv")} == {"qwen25_7b"}
    assert len(read_csv(scored_7b / "per_question.csv")) == 2200


@core
def test_score_refuses_incomplete_or_duplicate(tmp_path):
    files = sorted((RUNS_7B / "evidence_map/questions").glob("*.json"))

    def make(name, drop=0, extra=False, finished=True, replay=True):
        method_dir = tmp_path / name / "full/evidence_map"
        (method_dir / "questions").mkdir(parents=True)
        for path in files[drop:]:
            (method_dir / "questions" / path.name).symlink_to(path)
        if extra:
            shutil.copy(files[-1], method_dir / "questions/zz-copy.json")
        n = len(files) - drop + extra
        if finished:
            rpb.save(method_dir / "finished.json", dict(predictions=n, complete=True))
        if replay:
            rpb.save(method_dir / "replay.json", dict(predictions=n, replay=True))
        return tmp_path / name

    args = (
        "--method",
        "evidence_map",
        "--model-key",
        "k",
        "--label",
        "L",
        "--precision",
        "P",
    )
    cases = {
        "incomplete": make("a", drop=1),
        "duplicate": make("b", extra=True),
        "no_finished": make("c", finished=False),
        "no_replay": make("d", replay=False),
    }
    for name, out in cases.items():
        analysis = tmp_path / f"analysis-{name}"
        proc = score_cli(out, analysis, *args)
        assert proc.returncode != 0, name
        assert not (analysis / "summary.csv").exists(), name
    analysis = tmp_path / "analysis-partial"
    assert score_cli(cases["incomplete"], analysis, *args, "--partial").returncode == 0


@core
@needs_records(
    *(
        EXAONE_RUN / "full" / m / "questions"
        for m in ("evidence_map", "evidence_map_memory")
    ),
    EXAONE_RUN / "run_manifest.json",
)
def test_score_reproduces_the_committed_exaone_rows(tmp_path):
    committed = read_csv(BASE / "analysis/pipeline-exaone_8b/table75_rows.csv")
    args = ("--method", "evidence_map", "evidence_map_memory")
    args += ("--label", committed[0]["model"], "--precision", committed[0]["precision"])
    proc = score_cli(BASE / "runs/pipeline-exaone_8b", tmp_path, *args)
    assert proc.returncode == 0, proc.stderr
    ours = read_csv(tmp_path / "table75_rows.csv")
    assert [dict(r, source="") for r in ours] == [dict(r, source="") for r in committed]


@core
@pytest.mark.parametrize("key", ["qwen25_7b", "qwen3_32b"])
def test_score_takes_the_limitation_from_the_backbone(tmp_path, key):
    out, digest, served = tmp_path / "out", "d" * 64, f"pipeline-{key}"
    revision = rpb.BACKBONES[key]["revision"]
    backbone = dict(served_name=served, model_path=str(BEAST_SNAPSHOTS[key]))
    backbone["revision"] = revision
    rpb.save(
        out / "run_manifest.json",
        dict(protocol_digest=digest, protocol=dict(backbone=backbone)),
    )
    identity = dict(backbone=served, model_revision=revision)
    identity["protocol"] = digest
    method_dir = out / "full/evidence_map"
    files = sorted((RUNS_7B / "evidence_map/questions").glob("rgb-000*.json"))
    for path in files:
        rpb.save(method_dir / "questions" / path.name, {**load(path), **identity})
    # 6 workers: neither run's default (4) nor her client's (8), so a count in the
    # scored rows can only have come from the full run's receipt.
    receipt = dict(predictions=len(files), complete=True, problems=[], workers=6)
    rpb.save(method_dir / "finished.json", receipt)
    rpb.save(method_dir / "replay.json", dict(predictions=len(files), replay=True))
    args = ("--method", "evidence_map", "--label", "L", "--precision", "P", "--partial")
    assert score_cli(out, tmp_path / "a", *args).returncode == 0
    [row] = read_csv(tmp_path / "a/table75_rows.csv")
    assert load(tmp_path / "a/score_receipt.json")["workers"] == {"evidence_map": 6}
    # Paired with her baselines: the rows also say how many requests the full run
    # sent at a time against her client's 8, so a reader sees how each side batched.
    sent = ""
    if key != "qwen25_7b":
        sent = "; the full run sent up to 6 requests at a time, the baselines' client"
        sent += " up to 8"
    assert row["limitation"] == rpb.BACKBONES[key]["limitation"] + sent
    if key == "qwen25_7b":
        assert (
            "vLLM 0.32" in row["limitation"]
            and "one request at a time" in row["limitation"]
        )
    else:  # the rows carry her matrix key
        assert row["limitation"].startswith(rpb.PAIRED_LIMITATION)
        per_question = read_csv(tmp_path / "a/per_question.csv")
        assert {r["model"] for r in per_question} == {key}
    assert (
        score_cli(out, tmp_path / "b", *args, "--limitation", "given").returncode == 0
    )
    given = read_csv(tmp_path / "b/table75_rows.csv")[0]["limitation"]
    assert given == "given" + sent


def test_score_uses_core_not_rick_src(scored_7b):
    receipt = load(scored_7b / "score_receipt.json")
    assert Path(receipt["evaluation_file"]).resolve().is_relative_to(CORE.resolve())
    assert Path(receipt["metrics_file"]).resolve().is_relative_to(CORE.resolve())
    assert receipt["metric_version"] == "answer_boundary_v2"


@core
@needs_checkpoint
def test_no_labels_during_run(tmp_path, fake, monkeypatch):
    labels = (CORE / "data/evaluation.json").resolve()

    def guarded(original):
        def wrapper(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)) and Path(file).resolve() == labels:
                raise AssertionError("the labels were read during a run")
            return original(file, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(builtins, "open", guarded(builtins.open))
    monkeypatch.setattr(Path, "open", guarded(Path.open))
    out, run, _ = cli(tmp_path, fake)
    pass_gates(run)
    assert run("--method", "evidence_map", "--datasets", "rgb", "--limit", "2") == 0


# ---- I. Server helper ----


@core
def test_server_argv(monkeypatch):
    # Xiaoyi's exaone_8b launch (work/queue_external_matrix.py in her course tree)
    # with our name, port and memory share substituted, run by the wolf runtime's
    # vLLM (in her tree).
    vllm = Path("/her/tree/.backbone-venv/bin/vllm")
    monkeypatch.setitem(rpb.RUNTIMES["wolf"], "vllm", vllm)
    expected = [
        str(vllm),
        "serve",
        str(EXAONE_8B),
        "--served-model-name",
        "pipeline-exaone_8b",
        "--host",
        "127.0.0.1",
        "--port",
        "8732",
        "--dtype",
        "half",
        "--max-model-len",
        "32768",
        "--gpu-memory-utilization",
        "0.45",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "8192",
        "--enforce-eager",
        "--generation-config",
        "vllm",
        "--seed",
        "576",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--trust-remote-code",
    ]
    argv = rpb.server_argv(
        "pipeline-exaone_8b", EXAONE_8B, 8732, 0.45, "half", 4, trust_remote_code=True
    )
    assert argv == expected


@core
def test_beast_runtime(monkeypatch):
    beast = rpb.RUNTIMES["beast"]
    assert beast["vllm_version"] == "0.32.0"
    assert beast["gpus"] == (0, 1, 3)  # GPU 2 is not ours
    # Free memory a launch must leave on each GPU: 16 GiB for whoever shares it on
    # beast, 4 GiB for the neighbours on wolf's GPU 1.
    assert beast["headroom_mib"] == 16 * 1024
    assert rpb.RUNTIMES["wolf"]["headroom_mib"] == 4096
    # Nothing of Xiaoyi's, not even what the calling shell exports.
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    monkeypatch.setenv("CPATH", "/somewhere/else")
    env = rpb.server_env("pipeline-x", (0,), beast)
    assert "PYTHONPATH" not in env and "CPATH" not in env
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"  # no sampler kernels to compile
    # TensorRT-LLM's kernel JIT runs bare `nvcc` (DeepSeek's first launch failed with
    # "nvcc: not found"); the server finds CUDA's own first.
    assert env["PATH"] == f"/usr/local/cuda/bin:{os.environ['PATH']}"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["VLLM_CACHE_ROOT"] == str(rpb.BASE / ".cache/vllm-pipeline-x")
    # On wolf, her deps and headers (from her tree) reach her server.
    her_env = dict(PYTHONPATH="/her/tree/deps", CPATH="/her/tree/include")
    monkeypatch.setitem(rpb.RUNTIMES["wolf"], "env", her_env)
    wolf = rpb.server_env("pipeline-x", (1,), rpb.RUNTIMES["wolf"])
    assert (wolf["PYTHONPATH"], wolf["CPATH"]) == (
        "/her/tree/deps",
        "/her/tree/include",
    )
    assert "VLLM_USE_FLASHINFER_SAMPLER" not in wolf
    assert wolf["PATH"] == os.environ["PATH"]


FAKE_SMI = """
import json, sys
args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
state = json.loads(open(STATE).read())
for gpu in args["--id"].split(","):
    if "--query-compute-apps" in args:
        for pid in state["apps"].get(gpu, []):
            print(pid)
        continue
    free = state["free"].get(gpu, state["default"])
    values = {"index": gpu, "memory.free": free, "memory.total": state["total"]}
    print(", ".join(str(values[f]) for f in args["--query-gpu"].split(",")))
"""


@pytest.fixture
def fake_smi(tmp_path, monkeypatch):
    """A fake nvidia-smi first on PATH. It answers --query-gpu and
    --query-compute-apps for each --id GPU; set(free) sets every GPU's free MiB,
    set(free, per_gpu={0: 100}) some, and apps={0: [pid]} the processes on a GPU."""
    directory = tmp_path / "bin"
    directory.mkdir()
    state, smi = directory / "smi.json", directory / "nvidia-smi"
    smi.write_text(f"#!{sys.executable}\nSTATE = {str(state)!r}\n{FAKE_SMI}")
    smi.chmod(0o755)

    def set_free(free, total=46068, per_gpu=None, apps=None):
        per_gpu = {str(gpu): mib for gpu, mib in (per_gpu or {}).items()}
        apps = {str(gpu): pids for gpu, pids in (apps or {}).items()}
        state.write_text(
            json.dumps(dict(default=free, total=total, free=per_gpu, apps=apps))
        )

    set_free(40000)
    monkeypatch.setenv("PATH", f"{directory}:{os.environ['PATH']}")
    return set_free


def serve_args(
    out,
    port,
    *extra,
    util="0.45",
    dtype=PINNED["dtype"],
    seqs=str(PINNED["max_num_seqs"]),
    served=SERVED,
    gpus="1",
):
    """`serve` for this host's checkpoint, stating its pinned flags."""
    return [
        "serve",
        "--served-name",
        served,
        "--model-path",
        str(MODEL),
        "--port",
        str(port),
        "--gpu-memory-utilization",
        util,
        "--dtype",
        dtype,
        "--max-num-seqs",
        seqs,
        *["--trust-remote-code"] * PINNED["trust_remote_code"],
        "--gpus",
        gpus,
        "--out",
        str(out),
        *extra,
    ]


class Launched(Exception):
    pass


@core
@needs_checkpoint
def test_serve_refuses(tmp_path, fake_smi, monkeypatch, capsys):
    launches = []

    def launch(argv, env, log):
        launches.append((argv, env))
        raise Launched

    def refused(argv, reason):
        capsys.readouterr()
        assert rpb.main(argv) == 1, argv
        assert reason in capsys.readouterr().err, argv

    monkeypatch.setattr(rpb, "launch", launch)
    out = tmp_path / "runs" / SERVED
    port = free_port()
    # Free memory just below what the launch needs: its share plus the runtime's
    # headroom (wolf: ceil(46068 * 0.45) + 4096 = 24827 MiB).
    need = math.ceil(46068 * 0.45) + rpb.RUNTIMES[PINNED["runtime"]]["headroom_mib"]
    fake_smi(need - 1)
    refused(serve_args(out, port), "MiB free")
    fake_smi(40000)  # from here on, each refusal has only its own cause
    gpus = rpb.RUNTIMES[PINNED["runtime"]]["gpus"]  # wolf: 1; beast: 0 and 1
    other_dtype = "bfloat16" if PINNED["dtype"] == "half" else "half"
    for argv, reason in [
        *[
            (serve_args(out, port, gpus=str(gpu)), f"GPU {gpu}")
            for gpu in sorted({0, 1, 2, 3} - set(gpus))
        ],
        (serve_args(out, port, seqs=str(PINNED["max_num_seqs"] + 1)), "flags"),
        (serve_args(out, port, dtype=other_dtype), "flags"),
        (serve_args(out, 8722), "port 8722"),
        (serve_args(out, port, served=SERVED.removeprefix("pipeline-")), "served name"),
    ]:
        refused(argv, reason)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", port))
        busy.listen()
        refused(serve_args(out, port), "in use")
    holder = sleeper()
    try:
        argv = pinned_argv(8733, util=0.62, served="pipeline-other")
        record = rpb.server_record(holder.pid, argv, [1])
        rpb.save(tmp_path / "runs/pipeline-other/server.json", record)
        refused(serve_args(out, port), "already running")  # one server at a time
    finally:
        kill_group(holder.pid)
        holder.wait()
    assert launches == [] and not (out / "server.json").exists()
    fake_smi(need)  # exactly enough: it launches, on GPU 1 only
    with pytest.raises(Launched):
        rpb.main(serve_args(out, port))
    [(argv, env)] = launches
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["HF_HOME"] == str(rpb.BASE / ".cache/hf")
    assert env["VLLM_CACHE_ROOT"] == str(rpb.BASE / f".cache/vllm-{SERVED}")
    assert env["PYTHONHASHSEED"] == "576"


def fake_venv(root, version):
    """A venv whose bin/vllm is FAKE_VLLM and whose dist-info names `version`."""
    site = root / "lib/python3.12/site-packages"
    (site / f"vllm-{version}.dist-info").mkdir(parents=True)
    (root / "bin").mkdir()
    vllm = root / "bin/vllm"
    vllm.write_text(FAKE_VLLM.replace("PYTHON", sys.executable))
    vllm.chmod(0o755)
    return vllm


@core
def test_serve_only_on_the_backbones_host_and_gpus(
    tmp_path, fake, fake_smi, monkeypatch, capsys
):
    launches = []

    def launch(argv, env, log):
        launches.append((argv, env))
        raise Launched

    def refused(argv, reason):
        capsys.readouterr()
        assert rpb.main(argv) == 1, argv
        assert reason in capsys.readouterr().err, argv

    def on(host):
        monkeypatch.setattr(rpb.socket, "gethostname", lambda: host)

    monkeypatch.setattr(rpb, "launch", launch)
    vllm = fake_venv(tmp_path / "venv", "0.32.0")
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    served, out, port = "pipeline-qwen25_7b", tmp_path / "runs/qwen", free_port()
    args = ["serve", "--served-name", served, "--model-path", str(qwen)]
    args += ["--port", str(port), "--gpu-memory-utilization", "0.25"]
    args += ["--dtype", "bfloat16", "--max-num-seqs", "1", "--out", str(out)]
    on("beast")
    refused(args + ["--gpus", "2"], "GPU 2 is not allowed")  # not ours
    exaone = ["serve", "--served-name", "pipeline-exaone_8b", "--model-path"]
    exaone += [str(tmp_path / EXAONE_8B.name), "--port", str(port)]
    exaone += ["--gpu-memory-utilization", "0.45", "--dtype", "half"]
    exaone += ["--max-num-seqs", "4", "--trust-remote-code", "--gpus", "1"]
    refused(exaone + ["--out", str(tmp_path / "runs/exaone")], "served only on wolf")
    on("wolf")
    refused(args + ["--gpus", "0"], "served only on beast")
    assert launches == []
    on("beast")
    with pytest.raises(Launched):
        rpb.main(args + ["--gpus", "0"])
    [(argv, env)] = launches
    assert argv[0] == str(vllm) and env["CUDA_VISIBLE_DEVICES"] == "0"
    # Before a chat call, the server must see GPU 0 or 1 only.
    fake.served, fake.root = served, str(qwen)
    for gpu, allowed in ((0, True), (1, True), (2, False), (3, True)):
        server = rpb.server_record(os.getpid(), argv, [gpu])
        reader = proc_reader(server, env={"CUDA_VISIBLE_DEVICES": str(gpu)})
        if allowed:
            rpb.check_server(server, served, qwen, fake.port, reader)
        else:
            with pytest.raises(rpb.Refuse, match="GPU"):
                rpb.check_server(server, served, qwen, fake.port, reader)


def local_dir(root, name, revision):
    """A checkpoint as `hf download --local-dir` lays it out: its commit is line 1 of
    the HF metadata."""
    metadata = root / name / ".cache/huggingface/download/config.json.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(f"{revision}\n")
    return root / name


@core
def test_serve_and_run_need_the_hosts_vllm_setting(tmp_path, monkeypatch, capsys):
    # Without the setting that locates a host's vLLM (beast: BEAST_VLLM; wolf, inside
    # the baseline tree: BASELINE_TREE), serve and run refuse before any launch,
    # request or protocol, and name the setting.
    launches = []
    monkeypatch.setattr(rpb, "launch", lambda *args: launches.append(args))
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    exaone = local_dir(tmp_path, EXAONE_8B.name, REV_8B)
    beast = ["--dtype", "bfloat16", "--max-num-seqs", "1", "--gpus", "0"]
    wolf = ["--dtype", "half", "--max-num-seqs", "4", "--trust-remote-code"]
    cases = [
        ("beast", "qwen25_7b", qwen, beast, "BEAST_VLLM"),
        ("wolf", "exaone_8b", exaone, wolf + ["--gpus", "1"], "BASELINE_TREE"),
    ]
    for host, key, model, flags, setting in cases:
        monkeypatch.setitem(rpb.RUNTIMES[host], "vllm", None)
        monkeypatch.setattr(rpb.socket, "gethostname", lambda host=host: host)
        served, port, out = f"pipeline-{key}", free_port(), tmp_path / "runs" / key
        serve = ["serve", "--served-name", served, "--model-path", str(model)]
        serve += ["--port", str(port), "--gpu-memory-utilization", "0.25", *flags]
        capsys.readouterr()
        assert rpb.main(serve + ["--out", str(out)]) == 1
        assert f"set {setting}" in capsys.readouterr().err
        assert launches == [] and not out.exists()
        record = dict(served_name=served, model_path=str(model), port=port)
        rpb.save(out / "server.json", record)
        run = ["run", "--served-name", served, "--tokenizer", str(model)]
        run += ["--revision", rpb.BACKBONES[key]["revision"], "--port", str(port)]
        assert rpb.main(run + ["--out", str(out), "--method", "evidence_map"]) == 1
        assert f"set {setting}" in capsys.readouterr().err
        assert not (out / "run_manifest.json").exists()
        assert not (out / "full").exists()


@core
def test_serve_shares_a_gpu_leaving_16_gib_and_records_with_whom(
    tmp_path, fake_smi, monkeypatch, capsys
):
    monkeypatch.setattr(rpb.socket, "gethostname", lambda: "beast")
    vllm = fake_venv(tmp_path / "venv", "0.32.0")
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    users = {"4242": "neighbour", "4343": "neighbour", str(os.getpid()): None}
    monkeypatch.setattr(rpb, "process_user", lambda pid: users[pid])
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    out, port = tmp_path / "runs/pipeline-qwen25_7b", free_port()

    def args(util):
        argv = ["serve", "--served-name", "pipeline-qwen25_7b"]
        argv += ["--model-path", str(qwen), "--port", str(port)]
        argv += ["--gpu-memory-utilization", util, "--dtype", "bfloat16"]
        return argv + ["--max-num-seqs", "1", "--gpus", "3", "--out", str(out)]

    # Another user holds 19,797 MiB of GPU 3; 123,974 MiB are free. At share 0.75 we
    # would leave 15,761 MiB: refused. At 0.74, 17,583 MiB (over 16 GiB): launched.
    fake_smi(123974, total=143771, apps={3: [4242, 4343]})
    capsys.readouterr()
    assert rpb.main(args("0.75")) == 1
    assert "GPU 3 has 123974 MiB free; 124213 MiB needed" in capsys.readouterr().err
    try:
        assert rpb.main(args("0.74")) == 0
        server = load(out / "server.json")
        assert server["gpus"] == [3] and server["gpu_memory_utilization"] == 0.74
        assert server["shared_with"] == {"3": ["neighbour"]}
        assert "GPU 3 shared with neighbour" in capsys.readouterr().out
    finally:
        assert rpb.main(["stop", "--out", str(out)]) == 0


@core
@needs_checkpoint
def test_receipts_say_how_the_server_ran(tmp_path, fake):
    # Timings on a shared GPU are not comparable: every receipt names the server's
    # GPUs, memory share and who shared them (at launch), and score passes it on.
    out, run, record = cli(tmp_path, fake)
    shared = dict(gpus=[1], gpu_memory_utilization=0.45, shared_with={"1": ["xy"]})
    rpb.save(out / "server.json", {**record, **shared})
    pass_gates(run)
    full = ("--method", "evidence_map", "--datasets", "rgb", "--limit", "1")
    assert run(*full) == 0 and run(*full, "--replay") == 0
    for stage, name in (("smoke", "finished.json"), ("repeat", "finished.json")):
        assert load(out / stage / "evidence_map" / name)["server"] == shared
    assert load(out / "full/evidence_map/finished.json")["server"] == shared
    args = ("--method", "evidence_map", "--label", "L", "--precision", "P")
    proc = score_cli(out, tmp_path / "analysis", *args, "--partial")
    assert proc.returncode == 0, proc.stderr
    receipt = load(tmp_path / "analysis/score_receipt.json")
    assert receipt["servers"] == {"evidence_map": shared}


@core
def test_serve_stops_its_server_if_it_eats_into_the_headroom(
    tmp_path, monkeypatch, capsys
):
    # vLLM's footprint can exceed share x total (all-reduce workspaces and other
    # non-torch memory: 2.2 GB on a tensor-parallel Mistral launch), so the free
    # memory is checked again once the server is ready.
    monkeypatch.setattr(rpb.socket, "gethostname", lambda: "beast")
    vllm = fake_venv(tmp_path / "venv", "0.32.0")
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    monkeypatch.setattr(rpb, "gpu_users", lambda gpus: {str(g): [] for g in gpus})
    readings = []

    def gpu_memory(gpus):
        readings.append(gpus)
        free = 123974 if len(readings) == 1 else after
        return {g: (free, 143771) for g in gpus}

    monkeypatch.setattr(rpb, "gpu_memory", gpu_memory)
    qwen = snapshot(tmp_path, "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    for after, code in ((15360, 3), (16384, 0)):
        readings.clear()
        out, port = tmp_path / f"runs/after-{after}", free_port()
        argv = ["serve", "--served-name", "pipeline-qwen25_7b"]
        argv += ["--model-path", str(qwen), "--port", str(port)]
        argv += ["--gpu-memory-utilization", "0.74", "--dtype", "bfloat16"]
        argv += ["--max-num-seqs", "1", "--gpus", "3", "--out", str(out)]
        capsys.readouterr()
        try:
            assert rpb.main(argv) == code
            assert len(readings) == 2
            server = load(out / "server.json")
            if code:
                assert "15360 MiB free on GPU 3" in capsys.readouterr().err
                assert load(out / "server_release.json")["remaining"] == []
                assert rpb.group_members(server["pid"]) == []
            else:
                assert server["free_mib_ready"] == [16384]
        finally:
            assert rpb.main(["stop", "--out", str(out)]) == 0


@core
def test_serve_waits_as_long_as_the_backbone_needs(tmp_path, fake_smi, monkeypatch):
    # DeepSeek-V4-Flash's first launch may compile kernels for 10-20 min (readiness
    # doc); a server not ready in time is stopped, so its entry waits longer.
    assert rpb.BACKBONES["deepseek_v4_flash"]["ready_seconds"] == 3600
    waits = []

    def wait_ready(process, port, served, seconds):
        waits.append(seconds)

    monkeypatch.setattr(rpb, "wait_ready", wait_ready)
    monkeypatch.setattr(rpb.socket, "gethostname", lambda: "beast")
    vllm = fake_venv(tmp_path / "venv", "0.32.0")
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    fake_smi(140000, total=143771)
    for key in ("deepseek_v4_flash", "qwen25_7b"):
        entry = rpb.BACKBONES[key]
        model = snapshot(tmp_path, entry["name"], entry["revision"])
        out, gpus = tmp_path / "runs" / key, ",".join(["0", "1"][: entry["tp"][0]])
        argv = ["serve", "--served-name", f"pipeline-{key}", "--model-path", str(model)]
        argv += ["--port", str(free_port()), "--gpu-memory-utilization", "0.5"]
        argv += ["--dtype", "bfloat16", "--max-num-seqs", str(entry["max_num_seqs"])]
        try:
            assert rpb.main(argv + ["--gpus", gpus, "--out", str(out)]) == 0
        finally:
            assert rpb.main(["stop", "--out", str(out)]) == 0
    assert waits == [3600, rpb.READY_SECONDS]


@core
def test_tensor_parallel_on_beast(tmp_path, fake, fake_smi, monkeypatch, capsys):
    launches = []

    def launch(argv, env, log):
        launches.append((argv, env))
        raise Launched

    def refused(argv, reason):
        capsys.readouterr()
        assert rpb.main(argv) == 1, argv
        assert reason in capsys.readouterr().err, argv

    monkeypatch.setattr(rpb, "launch", launch)
    monkeypatch.setattr(rpb.socket, "gethostname", lambda: "beast")
    vllm = fake_venv(tmp_path / "venv", "0.32.0")
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    # A beast backbone pinned to run on one GPU or on two with tensor parallelism.
    entry = dict(rpb.BACKBONES["qwen25_7b"], name="org/tp-model", tp=(1, 2))
    monkeypatch.setitem(rpb.BACKBONES, "tp_model", entry)
    model = snapshot(tmp_path, "org/tp-model", REV_QWEN)
    served, port = "pipeline-tp_model", free_port()
    args = ["serve", "--served-name", served, "--model-path", str(model)]
    args += ["--port", str(port), "--gpu-memory-utilization", "0.5"]
    args += ["--dtype", "bfloat16", "--max-num-seqs", "1"]
    args += ["--out", str(tmp_path / "runs" / served)]
    fake_smi(100000, total=143771)
    refused(args + ["--gpus", "0,2"], "GPU 2 is not allowed")
    refused(args + ["--gpus", "0,0"], "each GPU once")
    fake_smi(100000, total=143771, per_gpu={1: 80000})  # 0.5 of 143771 + 16384
    refused(args + ["--gpus", "0,1"], "GPU 1 has 80000 MiB free; 88270 MiB needed")
    qwen = snapshot(tmp_path / "qwen", "Qwen/Qwen2.5-7B-Instruct", REV_QWEN)
    one_gpu = [str(qwen) if a == str(model) else a for a in args]
    refused(one_gpu + ["--gpus", "0,1"], "qwen25_7b runs on 1 GPU")
    assert launches == []
    fake_smi(100000, total=143771)
    for gpus in ("0,1", "0"):
        with pytest.raises(Launched):
            rpb.main(args + ["--gpus", gpus])
    [(two, env_two), (one, env_one)] = launches
    assert options(two[3:])["--tensor-parallel-size"] == "2"
    assert env_two["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert (
        "--tensor-parallel-size" not in one and env_one["CUDA_VISIBLE_DEVICES"] == "0"
    )
    rpb.check_flags(two)
    with pytest.raises(rpb.Refuse, match="flags"):  # Qwen is pinned to one GPU
        rpb.check_flags(
            rpb.server_argv(served, qwen, port, 0.5, "bfloat16", 1, False, 2)
        )
    # Before a chat call, the server must see exactly its recorded GPUs, as many as
    # its tensor-parallel size.
    fake.served, fake.root = served, str(model)
    server = rpb.server_record(os.getpid(), two, [0, 1])
    seen = proc_reader(server, env={"CUDA_VISIBLE_DEVICES": "0,1"})
    rpb.check_server(server, served, model, fake.port, seen)
    for devices in ("0", "1,0", "0,1,2", "0,2"):
        reader = proc_reader(server, env={"CUDA_VISIBLE_DEVICES": devices})
        with pytest.raises(rpb.Refuse, match="GPU"):
            rpb.check_server(server, served, model, fake.port, reader)
    short = rpb.server_record(os.getpid(), two, [0])
    with pytest.raises(rpb.Refuse, match="GPU"):
        reader = proc_reader(short, env={"CUDA_VISIBLE_DEVICES": "0"})
        rpb.check_server(short, served, model, fake.port, reader)


@core
def test_stop_kills_only_own_group(tmp_path):
    ours, other = sleeper(), sleeper()
    out = tmp_path / "runs" / SERVED
    try:
        rpb.save(
            out / "server.json", dict(pid=ours.pid, cmdline=proc_cmdline(ours.pid))
        )
        release = rpb.stop(out)
        assert ours.wait(timeout=10) == -signal.SIGTERM
        assert other.poll() is None  # the other group was not touched
        assert release["signals"] == ["SIGTERM"] and release["remaining"] == []
        assert load(out / "server_release.json") == release
        assert rpb.stop(out) == release  # idempotent
        assert load(out / "server_release.json") == release
        # A recorded pid whose command line changed (pid reuse) is refused.
        reused = tmp_path / "runs/reused"
        rpb.save(reused / "server.json", dict(pid=other.pid, cmdline=["vllm", "serve"]))
        with pytest.raises(rpb.Refuse, match="command line"):
            rpb.stop(reused)
        assert other.poll() is None
        assert rpb.main(["stop", "--out", str(tmp_path / "never-served")]) == 1
    finally:
        for proc in (ours, other):
            kill_group(proc.pid)
            proc.wait()


FAKE_VLLM = """#!PYTHON
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
value = lambda flag: args[args.index(flag) + 1]
card = dict(id=value("--served-model-name"), object="model", root=args[1],
            max_model_len=int(value("--max-model-len")))
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        data = json.dumps(dict(object="list", data=[card])).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
ThreadingHTTPServer(("127.0.0.1", int(value("--port"))), Handler).serve_forever()
"""


@core
@needs_checkpoint
def test_serve_launch_identity_and_stop(tmp_path, fake_smi, monkeypatch):
    runtime = rpb.RUNTIMES[PINNED["runtime"]]
    vllm = fake_venv(tmp_path / "venv", runtime["vllm_version"])
    monkeypatch.setitem(runtime, "vllm", vllm)
    out = tmp_path / "runs" / SERVED
    port = free_port()
    try:
        assert rpb.main(serve_args(out, port)) == 0
        server = load(out / "server.json")
        assert server["cmdline"] == [sys.executable, str(vllm), *server["argv"][1:]]
        assert proc_cmdline(server["pid"]) == server["cmdline"]
        rpb.check_server(server, SERVED, MODEL, port)  # the real /proc reading
        assert rpb.main(["stop", "--out", str(out)]) == 0
        assert rpb.group_members(server["pid"]) == []
        assert load(out / "server_release.json")["signals"] == ["SIGTERM"]
    finally:
        if (out / "server.json").exists():
            kill_group(load(out / "server.json")["pid"])
