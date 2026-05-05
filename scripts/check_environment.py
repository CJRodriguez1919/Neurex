#!/usr/bin/env python3
"""Sanity-check the runtime environment.

Exits non-zero if anything looks wrong. Useful in CI as a smoke test
before running the test suite, and useful locally if you suspect a
botched install.
"""
from __future__ import annotations

import importlib
import sys


REQUIRED = [
    ("numpy", "1.26"),
    ("scipy", "1.11"),
    ("sklearn", "1.4"),
    ("yaml", "6.0"),
    ("click", "8.1"),
    ("rich", "13.7"),
]

OPTIONAL = [
    ("brainflow", "BrainFlow board adapters"),
    ("pylsl", "LSL board adapter"),
    ("matplotlib", "viz extra"),
    ("jupyter", "notebook extra"),
]


def _version_at_least(module_name: str, required: str) -> bool:
    mod = importlib.import_module(module_name)
    actual = getattr(mod, "__version__", "0.0")
    actual_parts = [int(p) for p in actual.split(".")[:2] if p.isdigit()]
    req_parts = [int(p) for p in required.split(".")[:2] if p.isdigit()]
    return actual_parts >= req_parts


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {sys.platform}")
    if sys.version_info < (3, 11):
        print("ERROR: Python 3.11+ required")
        return 1

    failed = False
    for name, required in REQUIRED:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", "?")
            ok = _version_at_least(name, required)
            marker = "OK" if ok else "OLD"
            print(f"  [{marker}] {name} {version} (required >= {required})")
            if not ok:
                failed = True
        except ImportError:
            print(f"  [MISSING] {name} (required >= {required})")
            failed = True

    print()
    print("optional:")
    for name, description in OPTIONAL:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", "?")
            print(f"  [OK]      {name} {version}  ({description})")
        except ImportError:
            print(f"  [SKIP]    {name}  ({description}) - install if you need this")

    if failed:
        print()
        print("Required dependencies are missing or outdated.")
        print("Run: pip install -e \".[dev]\"")
        return 1

    try:
        import neurex
        print()
        print(f"Neurex {neurex.__version__} importable")
        return 0
    except Exception as exc:
        print()
        print(f"ERROR: cannot import neurex: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
