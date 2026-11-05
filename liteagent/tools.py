"""A small, safe default tool set used by the demo and the speed test."""
from __future__ import annotations

import ast
import operator
import os

from .toolpath import Tool

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def _calc(expression: str) -> str:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only + - * / ** % // and numbers are allowed")
    try:
        v = ev(ast.parse(expression, mode="eval"))
        return str(round(v, 6) if isinstance(v, float) else v)
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def default_tools(workdir: str) -> list[Tool]:
    root = os.path.abspath(workdir)

    def _safe(path: str) -> str:
        p = os.path.abspath(os.path.join(root, path))
        if not p.startswith(root):
            raise ValueError("path outside the work folder")
        return p

    def list_files(folder: str = ".") -> str:
        try:
            return "\n".join(sorted(os.listdir(_safe(folder)))) or "(empty)"
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    def read_file(path: str) -> str:
        try:
            with open(_safe(path), encoding="utf-8", errors="replace") as f:
                text = f.read()
            # Trim tool output: long results are the #1 cause of slow agent turns.
            return text if len(text) <= 2000 else text[:2000] + "\n...[trimmed]"
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    def write_note(path: str, text: str) -> str:
        try:
            with open(_safe(path), "w", encoding="utf-8") as f:
                f.write(text)
            return "ok"
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    s = lambda **props: {"type": "object", "properties": props,  # noqa: E731
                         "required": list(props), "additionalProperties": False}
    string = {"type": "string"}
    return [
        Tool("calculator", "evaluate arithmetic, e.g. 12*(3+4)", s(expression=string), _calc),
        Tool("list_files", "list files in a folder of the work folder", s(folder=string), list_files),
        Tool("read_file", "read a text file from the work folder", s(path=string), read_file),
        Tool("write_note", "write a text file in the work folder", s(path=string, text=string), write_note),
    ]
