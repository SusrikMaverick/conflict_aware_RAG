"""Tests for scripts/fetch_third_party.py: each pinned file is checked by its git blob
id before it is written, lands in every package folder, and is downloaded only once."""

import io
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fetch_third_party as fetch  # noqa: E402

CONTENT = b"def f():\n    return 1\n"
URL = "https://raw.githubusercontent.com/owner/repo/c0ffee/src/x.py"


class Network:
    """Stands in for urllib.request.urlopen: serves `data` or raises `error`, and
    records each URL asked for."""

    def __init__(self, data=CONTENT, error=None):
        self.data, self.error, self.urls = data, error, []

    def __call__(self, url, timeout):
        self.urls.append(url)
        if self.error:
            raise self.error
        return io.BytesIO(self.data)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    """One pinned file, two package folders under tmp_path, and a fake network."""
    monkeypatch.setattr(fetch, "ROOT", tmp_path)
    monkeypatch.setattr(fetch, "PACKAGES", ["a/upstream", "b/upstream"])
    pin = (("owner/repo", "c0ffee"), "src/x.py", fetch.blob_id(CONTENT), "X/x.py")
    monkeypatch.setattr(fetch, "FILES", [pin])
    targets = [tmp_path / "a/upstream/X/x.py", tmp_path / "b/upstream/X/x.py"]

    def network(**kwargs):
        fake = Network(**kwargs)
        monkeypatch.setattr(fetch.urllib.request, "urlopen", fake)
        return fake

    return targets, network


def test_blob_id_equals_git_hash_object():
    assert fetch.blob_id(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert fetch.blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_one_download_fills_both_folders_and_a_second_run_downloads_nothing(setup):
    targets, network = setup
    net = network()
    assert fetch.main([]) == 0
    assert net.urls == [URL]
    assert [t.read_bytes() for t in targets] == [CONTENT, CONTENT]
    assert fetch.main([]) == 0
    assert net.urls == [URL]


def test_a_missing_copy_is_restored_beside_one_in_place(setup):
    targets, network = setup
    targets[0].parent.mkdir(parents=True)
    targets[0].write_bytes(CONTENT)
    net = network()
    assert fetch.main([]) == 0
    assert net.urls == [URL]
    assert targets[1].read_bytes() == CONTENT


def test_a_download_that_differs_from_the_pin_is_not_written(setup):
    targets, network = setup
    network(data=b"changed upstream\n")
    with pytest.raises(SystemExit, match="git blob id"):
        fetch.main([])
    assert not any(t.exists() for t in targets)
    assert not list(fetch.ROOT.rglob("*.part"))


def test_a_network_error_stops_with_the_url(setup):
    targets, network = setup
    network(error=urllib.error.URLError("unreachable"))
    with pytest.raises(SystemExit, match="Could not download " + URL):
        fetch.main([])
    assert not any(t.exists() for t in targets)


def test_a_changed_file_in_place_stops_before_any_download(setup):
    targets, network = setup
    targets[1].parent.mkdir(parents=True)
    targets[1].write_bytes(b"edited\n")
    net = network()
    with pytest.raises(SystemExit, match="Move it aside"):
        fetch.main([])
    assert net.urls == []
    assert targets[1].read_bytes() == b"edited\n"
    assert not targets[0].exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_every_upstream_folder_beside_a_madam_copy_is_a_target():
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", ":(glob)**/upstream/MADAM/LICENSE"],
        cwd=fetch.ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    found = sorted(
        Path(path).parents[1].as_posix() for path in listed.split("\0") if path
    )
    assert sorted(fetch.PACKAGES) == found


def test_every_fetched_folder_is_kept_out_of_commits():
    ignored = (fetch.ROOT / ".gitignore").read_text().splitlines()
    for package in fetch.PACKAGES:
        for name in sorted({name.split("/")[0] for *_, name in fetch.FILES}):
            assert f"{package}/{name}/" in ignored
