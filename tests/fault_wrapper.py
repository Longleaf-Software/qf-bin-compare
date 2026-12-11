"""Run qf-bin-compare with an injected fault (test helper, never used in production).

    python fault_wrapper.py <fault> <qf-bin-compare args...>

Faults:
  blake2b  hashlib.blake2b refuses digest_size, as a RHEL Python on a FIPS host does
           (OpenSSL-backed blake2b)
  fire     every burned-mass computation raises (the fire family's tasks fail)
  fuel     every fuel-mass computation raises (the fuel family's tasks fail)

The patches are made before main() runs, so forked --jobs workers inherit them.
"""
from __future__ import annotations

import hashlib
import sys

from common import load_tool


def _refuse_blake2b(*args, **kwargs):
    if "digest_size" in kwargs:
        raise ValueError("[digital envelope routines] unsupported (digest_size)")
    return _real_blake2b(*args, **kwargs)


_real_blake2b = hashlib.blake2b


def _boom(*_a, **_k):
    raise RuntimeError("injected fault")


def main() -> int:
    fault, args = sys.argv[1], sys.argv[2:]
    if fault == "blake2b":
        hashlib.blake2b = _refuse_blake2b
    tool = load_tool()
    if fault == "fire":
        tool.compute_firespread = _boom
        tool._firespread_from_cache = _boom
    elif fault == "fuel":
        tool.compute_fuel = _boom
    elif fault != "blake2b":
        raise SystemExit(f"unknown fault {fault!r}")
    return tool.main(args)


if __name__ == "__main__":
    sys.exit(main())
