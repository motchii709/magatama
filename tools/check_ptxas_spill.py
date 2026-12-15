#!/usr/bin/env python3
"""Parse `nvcc --ptxas-options=-v` logs and enforce the 0-Spill Gate."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

RE_ENTRY = re.compile(r"ptxas info\s*:\s*Compiling entry function '([^']+)' for '(sm_\d+)'")
RE_SPILL = re.compile(
    r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
)
RE_REGS = re.compile(r"ptxas info\s*:\s*Used\s+(\d+)\s+registers(?:,\s*(\d+)\s+bytes smem)?")


def _read_log_text(log_path: Path) -> str:
    raw = log_path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def audit_log(log_path: Path, allow_stack: bool = False, expect_archs: list[str] | None = None) -> int:
    try:
        text = _read_log_text(log_path)
    except OSError as exc:
        print(f"[CI GATE FAIL] {log_path}: Cannot read log ({exc}).", file=sys.stderr)
        return 1

    records = []
    current = None
    for line in text.splitlines():
        m = RE_ENTRY.search(line)
        if m:
            current = {
                "kernel": m.group(1),
                "arch": m.group(2),
                "regs": 0,
                "smem": 0,
                "stack": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "seen_resource_record": False,
            }
            records.append(current)
            continue
        if current is None:
            continue
        m = RE_SPILL.search(line)
        if m:
            current["stack"] = int(m.group(1))
            current["spill_stores"] = int(m.group(2))
            current["spill_loads"] = int(m.group(3))
            current["seen_resource_record"] = True
            continue
        m = RE_REGS.search(line)
        if m:
            current["regs"] = int(m.group(1))
            if m.group(2):
                current["smem"] = int(m.group(2))
            current["seen_resource_record"] = True

    if not records:
        print(f"[CI GATE FAIL] {log_path}: No ptxas entry functions found.", file=sys.stderr)
        return 1

    unaudited = [r for r in records if not r["seen_resource_record"]]
    if unaudited:
        print(
            f"[CI GATE FAIL] {log_path}: {len(unaudited)}/{len(records)} kernel(s) missing ptxas resource/spill lines.",
            file=sys.stderr,
        )
        for u in unaudited[:10]:
            print(f"  UNAUDITED arch={u['arch']} kernel={u['kernel']}", file=sys.stderr)
        return 1

    if expect_archs:
        seen_archs = {r["arch"] for r in records}
        missing = [a for a in expect_archs if a not in seen_archs]
        if missing:
            print(
                f"[CI GATE FAIL] {log_path}: Missing expected arch(s): {', '.join(missing)} (seen: {', '.join(sorted(seen_archs))}).",
                file=sys.stderr,
            )
            return 1

    violations = [
        r for r in records
        if r["spill_stores"] > 0 or r["spill_loads"] > 0 or ((not allow_stack) and r["stack"] > 0)
    ]
    print(f"ptxas 0-Spill Gate ({log_path.name}): audited={len(records)} violations={len(violations)}")
    if violations:
        for v in violations:
            print(
                f"  VIOLATION arch={v['arch']} regs={v['regs']} stack={v['stack']} "
                f"spill_stores={v['spill_stores']} spill_loads={v['spill_loads']} kernel={v['kernel']}",
                file=sys.stderr,
            )
        return 1
    print(f"[CI GATE PASS] All {len(records)} kernel instances have 0 bytes spill.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Enforce 0-byte ptxas register spill gate.")
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("--allow-stack-frame", action="store_true")
    ap.add_argument(
        "--expect-archs",
        default="",
        help="Comma-separated list of sm_XX architectures that must all appear in the ptxas log.",
    )
    args = ap.parse_args()
    expect_archs = [a.strip() for a in args.expect_archs.split(",") if a.strip()]
    rc = 0
    for log_path in args.logs:
        rc |= audit_log(log_path, allow_stack=args.allow_stack_frame, expect_archs=expect_archs)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
