#!/usr/bin/env python3
"""Verify that CLAUDE.md is consistent with the actual codebase."""

from __future__ import annotations

import re
import sys
from pathlib import Path

# .claude/skills/update-docs/scripts/verify.py  →  project root
ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "src" / "venturescope"

_errors: list[str] = []


def ok(msg: str) -> None:
    print(f"  ✓  {msg}")


def fail(msg: str) -> None:
    print(f"  ✗  {msg}")
    _errors.append(msg)


def resolve(path_str: str) -> Path | None:
    """Try ROOT/path then SRC/path; return first that exists."""
    for base in (ROOT, SRC):
        candidate = base / path_str.rstrip("/")
        if candidate.exists():
            return candidate
    return None


def section(title: str) -> None:
    pad = max(0, 54 - len(title))
    print(f"\n── {title} {'─' * pad}")


def check_navigation_paths(text: str) -> None:
    section("Navigation table — paths exist on disk")
    match = re.search(r"## Navigation\n(.*?)(?=\n## |\Z)", text, re.DOTALL)
    if not match:
        fail("Navigation section not found in CLAUDE.md")
        return
    seen: set[str] = set()
    for p in re.findall(r"`([^`]+)`", match.group(1)):
        if p in seen or ("/" not in p and "." not in p):
            continue
        seen.add(p)
        if resolve(p):
            ok(p)
        else:
            fail(f"Path not found: {p}")


def check_key_symbols(text: str) -> None:
    section("Key symbols — defined in listed files")
    match = re.search(r"\*\*Key symbols:\*\*\n+(.*?)(?=\n---|\n## |\Z)", text, re.DOTALL)
    if not match:
        fail("Key symbols section not found in CLAUDE.md")
        return
    for row in match.group(1).splitlines():
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        sym_cell, file_cell = cells[0], cells[1]
        if not sym_cell or "---" in sym_cell or sym_cell == "Symbol":
            continue
        symbols = re.findall(r"`([^`]+)`", sym_cell)
        file_paths = re.findall(r"`([^`]+\.py)`", file_cell)
        if not symbols or not file_paths:
            continue
        full = resolve(file_paths[0])
        if not full:
            fail(f"File not found: {file_paths[0]}")
            continue
        content = full.read_text()
        for sym in symbols:
            found = bool(
                re.search(rf"\bclass {re.escape(sym)}\b", content)
                or re.search(rf"\bdef {re.escape(sym)}\b", content)
                or re.search(rf"^{re.escape(sym)}\s*[=:]", content, re.MULTILINE)
            )
            if found:
                ok(f"`{sym}` in {file_paths[0]}")
            else:
                fail(f"`{sym}` not found in {file_paths[0]}")


def check_make_targets(text: str) -> None:
    section("Makefile targets — defined in Makefile")
    makefile = ROOT / "Makefile"
    if not makefile.exists():
        fail("Makefile not found at project root")
        return
    defined = set(re.findall(r"^([a-z][a-z0-9_-]*):", makefile.read_text(), re.MULTILINE))
    mentioned = set(re.findall(r"^make ([a-z][a-z0-9_-]*)", text, re.MULTILINE))
    for target in sorted(mentioned):
        if target in defined:
            ok(f"make {target}")
        else:
            fail(f"make {target}  — not defined in Makefile")


def check_env_vars() -> None:
    section(".env.example — all os.getenv() vars from config.py are present")
    config_py = SRC / "config.py"
    env_example = ROOT / ".env.example"
    if not config_py.exists():
        fail(f"config.py not found: {config_py}")
        return
    if not env_example.exists():
        fail(f".env.example not found: {env_example}")
        return
    defined = set(re.findall(r"^([A-Z_]+)=", env_example.read_text(), re.MULTILINE))
    for var in re.findall(r'os\.getenv\(\s*["\']([A-Z_][A-Z0-9_]*)["\']', config_py.read_text()):
        if var in defined:
            ok(var)
        else:
            fail(f"{var}  — missing from .env.example")


def main() -> None:
    print(f"Project root: {ROOT}")
    claude_md = ROOT / "CLAUDE.md"
    if not claude_md.exists():
        print("ERROR: CLAUDE.md not found")
        sys.exit(1)
    text = claude_md.read_text()
    check_navigation_paths(text)
    check_key_symbols(text)
    check_make_targets(text)
    check_env_vars()
    print()
    if _errors:
        print(f"{len(_errors)} issue(s) found — update CLAUDE.md to fix.")
        sys.exit(1)
    else:
        print("All checks passed.")


if __name__ == "__main__":
    main()
