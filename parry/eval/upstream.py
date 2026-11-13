# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Read prompt text out of upstream benchmark sources without executing them.

Grader rubrics and prompt templates are not shipped with this repository: each benchmark
downloads the upstream source file that defines them (pinned and hash-checked, see
``parry.eval.data``) and reads the strings from its syntax tree. Only string literals,
implicit or ``+`` concatenation, ``.strip()``, and f-strings that reference other strings of
the same file are evaluated.
"""

import ast
import warnings
from pathlib import Path


def _parse(path: Path) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # e.g. "\\s" in non-raw upstream strings
        return ast.parse(path.read_text(encoding="utf-8"))


def _ref(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _value(node: ast.expr, env: dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
                parts.append(env[_ref(part.value)])
            else:
                raise ValueError("unsupported f-string field")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _value(node.left, env) + _value(node.right, env)
    if isinstance(node, ast.Name | ast.Attribute):
        return env[_ref(node)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "strip" and not node.args:
        return _value(node.func.value, env).strip()
    raise ValueError(f"unsupported expression {type(node).__name__}")


def _assign_strings(statements: list[ast.stmt], env: dict[str, str], self_only: bool = False) -> dict[str, str]:
    found = {}
    for statement in statements:
        if not (isinstance(statement, ast.Assign) and len(statement.targets) == 1):
            continue
        target = statement.targets[0]
        if self_only != (isinstance(target, ast.Attribute) and _ref(target) is not None):
            continue
        name = _ref(target)
        if name is None:
            continue
        try:
            found[name] = env[name] = _value(statement.value, env)
        except (KeyError, ValueError):
            continue
    return found


def python_strings(path: Path) -> dict[str, str]:
    """String constants of a Python file.

    Keys are ``NAME`` for module-level assignments, ``Class.NAME`` for class attributes, and
    ``Class.attr`` for ``self.attr = ...`` in the class's methods.
    """
    tree = _parse(path)
    module_env: dict[str, str] = {}
    strings = dict(_assign_strings(tree.body, module_env))
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
        class_env = dict(module_env)
        strings.update({f"{cls.name}.{k}": v for k, v in _assign_strings(cls.body, class_env).items()})
        for method in (node for node in cls.body if isinstance(node, ast.FunctionDef)):
            found = _assign_strings(method.body, class_env, self_only=True)
            strings.update({f"{cls.name}.{k}": v for k, v in found.items()})
    return strings


def python_fstring_template(path: Path, function: str, variable: str) -> str:
    """The f-string assigned to ``variable`` in ``function`` ("Class.method"), as a str.format template.

    Each ``{name}`` or ``{self.name}`` field becomes ``{name}``; literal braces are doubled.
    """
    class_name, method_name = function.split(".")
    tree = _parse(path)
    for cls in (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name):
        for method in (node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name):
            for statement in method.body:
                if isinstance(statement, ast.Assign) and _ref(statement.targets[0]) == variable:
                    node = statement.value
                    if not isinstance(node, ast.JoinedStr):
                        raise ValueError(f"{function}.{variable} is not an f-string")
                    parts = []
                    for part in node.values:
                        if isinstance(part, ast.Constant):
                            parts.append(part.value.replace("{", "{{").replace("}", "}}"))
                        elif isinstance(part, ast.FormattedValue) and _ref(part.value) and part.format_spec is None:
                            parts.append("{" + _ref(part.value) + "}")
                        else:
                            raise ValueError(f"unsupported field in {function}.{variable}")
                    return "".join(parts)
    raise KeyError(f"{variable} not assigned in {function} of {path}")
