#!/usr/bin/env python3
"""Unified current ConflictQA entry point."""
import sys
sys.dont_write_bytecode = True
from conflictqa.cli import main
if __name__ == '__main__':
    raise SystemExit(main())
