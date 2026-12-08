"""The runner, which two of the test modules import, stops on import without
CONFLICT_AWARE_RAG; pytest stops before collection instead, with the same message."""

import os

import pytest


def pytest_configure(config):
    if not os.environ.get("CONFLICT_AWARE_RAG"):
        pytest.exit(
            "set CONFLICT_AWARE_RAG to a clone of"
            " github.com/SusrikMaverick/conflict_aware_RAG (README.md, Settings)",
            returncode=1,
        )
