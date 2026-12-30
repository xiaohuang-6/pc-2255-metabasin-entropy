"""Shared runtime guards and deterministic JSON helpers for PC-2255."""

from __future__ import annotations

import json
import os
import sys


def enforce_no_optimize() -> None:
    """Refuse python -O / PYTHONOPTIMIZE execution with literal exit code 2."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "")
    if (not __debug__) or (opt_env not in ("", "0")):
        sys.stderr.write(
            "ERROR: Optimization flags (-O / PYTHONOPTIMIZE) are forbidden; "
            "assertions must remain active. Exiting with code 2.\n"
        )
        raise SystemExit(2)


def write_canonical_json(path: str, payload: dict) -> None:
    """Write deterministic canonical UTF-8 JSON with sorted keys."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def fmt_arb(val, digits: int = 20) -> str:
    """Format a python-flint arb value deterministically via its midpoint."""
    return val.mid().str(digits, more=False)
