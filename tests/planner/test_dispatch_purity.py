from __future__ import annotations

import ast
import inspect

from venturescope.planner import agent as planner_agent


def _dispatch_ast() -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(planner_agent))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "dispatch":
            return node
    raise AssertionError("dispatch function not found")


def test_dispatch_is_pure_ast() -> None:
    node = _dispatch_ast()
    forbidden_calls = {
        "_emit_event",
        "_emit",
        "_emit_structured",
        "_emit_decision_event",
        "_record",
        "_apply_retry_policy",
    }
    for child in ast.walk(node):
        if isinstance(child, ast.Assign | ast.AugAssign):
            targets: list[ast.expr]
            if isinstance(child, ast.Assign):
                targets = list(child.targets)
            else:
                targets = [child.target]
            assert not any(isinstance(target, ast.Subscript | ast.Attribute) for target in targets)
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                assert func.id not in forbidden_calls
            elif isinstance(func, ast.Attribute):
                assert func.attr not in forbidden_calls
