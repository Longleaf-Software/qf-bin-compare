"""Shared helpers for the qf-bin-compare test suite (stdlib unittest)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent / "qf-bin-compare.py"
V0 = HERE / "golden" / "qf_bin_compare_v0.py"

# Make sibling test helpers importable no matter how the tests are invoked
# (unittest discover, direct module, IDE runners).
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

_MOD = None


def load_tool():
    """Import the hyphen-named tool as a module (cached).

    The module must be registered in sys.modules BEFORE exec: dataclass
    processing resolves `cls.__module__` through sys.modules and dies on an
    unregistered module.
    """
    global _MOD
    if _MOD is None:
        spec = importlib.util.spec_from_file_location("qfbincompare", TOOL)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["qfbincompare"] = mod
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def run_tool(args, tool: Path = TOOL) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(tool), *[str(a) for a in args]],
        capture_output=True, text=True, timeout=600,
    )


def strip_policy_header(md: str) -> str:
    """Drop the (v1.0.0-added) policy header line so v0 reports compare equal.
    Pass BOTH sides through this — it also normalizes the trailing newline."""
    return "\n".join(ln for ln in md.splitlines()
                     if not ln.lstrip().startswith("policy="))


def normalize_json(payload: str) -> dict:
    """Normalize a report JSON down to the v0-comparable core."""
    d = json.loads(payload)
    d.pop("version", None)
    for extra in ("schema", "policy", "thresholds", "selection", "jobs"):
        d.pop(extra, None)
    return d
