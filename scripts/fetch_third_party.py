"""Fetch the FaithfulRAG and RobustRAG files that the baselines packages read.

FaithfulRAG and RobustRAG publish no license, so the current tree of this repository
keeps no copy of their files. This script downloads each file from its upstream
repository at a pinned commit, checks its git blob id before writing it, and writes it
into each of the three packages that read them, where it keeps its upstream terms:

  xiaoyi implementation/code/upstream/
  xiaoyi_2026-11-22_supplementary_code/source/deliverables/Conflict_QA_Submission_v7/code/upstream/
  final_xiaoyi_implementation/engine/library/upstream/

Run it once, before the two older packages' `run.py verify`, `baselines generate` and
`preprocess` commands, and before a fresh `run.py generate` in
final_xiaoyi_implementation/ with faithful, robust, cardinality_select,
cardinality_review_control, quote_route, complete_routes or --method all. It finds
the repository from its own location, so any working folder works:

  python3 scripts/fetch_third_party.py

It needs Python 3.10 or newer, its standard library and the network. Files already
in place with the pinned content stay as they are, so a second run downloads nothing.
It exits with status 1 and a message when a download fails, when a download is not
the pinned file, or when a file already in place differs from the pinned one.
"""

import argparse
import hashlib
import http.client
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    "xiaoyi implementation/code/upstream",
    "xiaoyi_2026-11-22_supplementary_code/source/deliverables/"
    "Conflict_QA_Submission_v7/code/upstream",
    "final_xiaoyi_implementation/engine/library/upstream",
]
FAITHFUL = ("XMUDeepLIT/Faithful-RAG", "9181b1132f2f6548775e4f992a9a44fccdd018e9")
ROBUST = ("inspire-group/RobustRAG", "9bc35b2fa5fa7d1088383b2789ec19a512d316b1")
# (upstream repository and commit, upstream path, git blob id, path in each package)
FILES = [
    (
        FAITHFUL,
        "faithfulrag/modules.py",
        "e7987cacd1a8b6bb2ecdcf204a0cd565e622fc72",
        "FaithfulRAG/modules.py",
    ),
    (
        FAITHFUL,
        "faithfulrag/prompts.py",
        "91399ddf4250687ab88c2c35bafeadcb5bb21da5",
        "FaithfulRAG/prompts.py",
    ),
    (
        ROBUST,
        "src/defense.py",
        "dcebedf9d7629963e6cd2998426243d92ac0252f",
        "RobustRAG/defense.py",
    ),
    (
        ROBUST,
        "src/models.py",
        "7d9ad2b483a2e7a09bce40ccf07c490a8893592a",
        "RobustRAG/models.py",
    ),
    (
        ROBUST,
        "src/prompt_template.py",
        "80b7382c59192a124454d0a5a6c709b86b839237",
        "RobustRAG/prompt_template.py",
    ),
]


def blob_id(data):
    """The git blob id of `data`, as `git hash-object` gives it."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def download(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except (OSError, http.client.HTTPException) as error:
        sys.exit(f"Could not download {url}: {error}")


def write(path, data):
    """Write through a temporary file beside `path`, so no partial file stays behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def main(argv=None):
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args(argv)
    missing = []
    for (repository, commit), source, blob, name in FILES:
        for package in PACKAGES:
            path = ROOT / package / name
            if not path.exists():
                missing.append(path)
            elif blob_id(path.read_bytes()) != blob:
                sys.exit(
                    f"{path} differs from {source} at {repository} commit {commit}. "
                    "Move it aside and run this again."
                )
    for (repository, commit), source, blob, name in FILES:
        paths = [ROOT / package / name for package in PACKAGES]
        if not any(path in missing for path in paths):
            continue
        url = f"https://raw.githubusercontent.com/{repository}/{commit}/{source}"
        data = download(url)
        if blob_id(data) != blob:
            sys.exit(
                f"{url} has git blob id {blob_id(data)}, not the pinned {blob}; "
                "it was not written."
            )
        for path in paths:
            if path in missing:
                write(path, data)
                print(f"fetched {path.relative_to(ROOT)}")
    total = len(FILES) * len(PACKAGES)
    print(
        f"All {total} files match their pinned upstream versions "
        f"({len(missing)} fetched, {total - len(missing)} already in place)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
