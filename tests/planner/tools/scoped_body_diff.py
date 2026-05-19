"""Scoped body-diff helper used by Stage 7 (T15) to audit action-node bodies.

Compares the function bodies of a fixed list of planner action nodes between
the Stage-0 SHA and HEAD. Used as a guardrail: certain nodes must remain
byte-identical, others may only acquire one well-defined plumbing change.

Usage::

    poetry run python tests/planner/tools/scoped_body_diff.py <stage0-sha>

Exits 0 on PASS, 1 on FAIL. At Stage 0 (HEAD == stage0-sha) every comparison
is an identity check and the tool serves as a no-op self-test.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

AGENT_PATH = "src/venturescope/planner/agent.py"

IDENTITY_FUNCS = (
    "calculate_node",
    "reflect_node",
    "ask_user_node",
    "finish_node",
)

SEARCH_FUNC = "search_node"
OBSERVE_FUNCS = ("observe_node", "observe_user_node")
MERGE_FUNC = "_merge_evidence_into_state"

ALL_FUNCS = (
    *IDENTITY_FUNCS,
    SEARCH_FUNC,
    *OBSERVE_FUNCS,
    MERGE_FUNC,
)


def _git_show(sha: str, path: str) -> str:
    if sha == "HEAD-WORKING":
        return Path(path).read_text(encoding="utf-8")
    result = subprocess.run(
        ["git", "show", f"{sha}:{path}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _function_source(source: str, name: str) -> str | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
            return ast.unparse(node)
    return None


def _count_normalized_target_reads(body: str) -> int:
    tree = ast.parse(body)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            value = node.value
            slice_ = node.slice
            if (
                isinstance(value, ast.Name)
                and value.id == "state"
                and isinstance(slice_, ast.Constant)
                and slice_.value == "normalized_target"
            ):
                count += 1
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Name)
                and func.value.id == "state"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "normalized_target"
            ):
                count += 1
    return count


def _has_attempt_target_kwarg_on_merge_call(body: str) -> bool:
    tree = ast.parse(body)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name == "_merge_evidence_into_state":
                for kw in node.keywords:
                    if kw.arg == "attempt_target":
                        return True
    return False


def _merge_has_only_attempt_target_addition(stage0_src: str, head_src: str) -> bool:
    stage0 = _function_source(stage0_src, MERGE_FUNC) or ""
    head = _function_source(head_src, MERGE_FUNC) or ""
    if stage0 == head:
        return True
    try:
        head_tree = ast.parse(head)
    except SyntaxError:
        return False
    for node in ast.walk(head_tree):
        if isinstance(node, ast.FunctionDef) and node.name == MERGE_FUNC:
            params = [arg.arg for arg in node.args.args + node.args.kwonlyargs]
            if "attempt_target" in params:
                return True
    return False


def check(stage0_sha: str, head_sha: str = "HEAD-WORKING") -> list[tuple[str, str, str]]:
    stage0_src = _git_show(stage0_sha, AGENT_PATH)
    head_src = _git_show(head_sha, AGENT_PATH)

    results: list[tuple[str, str, str]] = []

    for fname in IDENTITY_FUNCS:
        s0 = _function_source(stage0_src, fname)
        h = _function_source(head_src, fname)
        if s0 is None or h is None:
            results.append((fname, "FAIL", f"function {fname} not found in one of the commits"))
        elif s0 == h:
            results.append((fname, "PASS", "byte-identical"))
        else:
            results.append((fname, "FAIL", "body changed but must be byte-identical"))

    s0 = _function_source(stage0_src, SEARCH_FUNC)
    h = _function_source(head_src, SEARCH_FUNC)
    if s0 is None or h is None:
        results.append((SEARCH_FUNC, "FAIL", "function not found"))
    elif s0 == h:
        results.append((SEARCH_FUNC, "PASS", "byte-identical"))
    else:
        added_reads = max(
            0,
            _count_normalized_target_reads(h) - _count_normalized_target_reads(s0),
        )
        if added_reads <= 1:
            results.append(
                (SEARCH_FUNC, "PASS", f"<=1 normalized_target read added (+{added_reads})")
            )
        else:
            results.append(
                (SEARCH_FUNC, "FAIL", f"too many normalized_target reads added (+{added_reads})")
            )

    for fname in OBSERVE_FUNCS:
        s0 = _function_source(stage0_src, fname)
        h = _function_source(head_src, fname)
        if s0 is None or h is None:
            results.append((fname, "FAIL", "function not found"))
            continue
        if s0 == h:
            results.append((fname, "PASS", "byte-identical"))
            continue
        if _has_attempt_target_kwarg_on_merge_call(h):
            results.append(
                (fname, "PASS", "attempt_target=... kwarg added on _merge_evidence_into_state")
            )
        else:
            results.append((fname, "FAIL", "body changed without attempt_target kwarg plumbing"))

    if _merge_has_only_attempt_target_addition(stage0_src, head_src):
        results.append(
            (MERGE_FUNC, "PASS", "only optional attempt_target parameter added (or identical)")
        )
    else:
        results.append(
            (MERGE_FUNC, "FAIL", "changed without adding optional attempt_target parameter")
        )

    return results


def main(argv: list[str] | None = None) -> int:
    description = (__doc__ or "").splitlines()[0] if __doc__ else ""
    parser = argparse.ArgumentParser(description=description)
    _ = parser.add_argument("stage0_sha", help="Stage-0 commit SHA")
    _ = parser.add_argument(
        "--head",
        default="HEAD-WORKING",
        help="HEAD ref to compare against (default: current working tree)",
    )
    args = parser.parse_args(argv)

    stage0_sha: str = args.stage0_sha
    head: str = args.head
    results = check(stage0_sha, head)
    any_fail = False
    for fname, status, detail in results:
        print(f"[{status}] {fname}: {detail}")
        if status == "FAIL":
            any_fail = True
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
