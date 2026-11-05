"""Layer 3: tool-call fast path.

Instead of hoping the model writes valid tool-call JSON, we build one JSON
schema covering every tool and hand it to llama-server, which turns it into a
grammar. Every step's output is then guaranteed to parse and to name a real
tool with arguments of the right shape. No retries for broken JSON.

Output shape the model is forced into:
    {"thought": "...short...", "tool": "<name>", "args": {...}}
"thought" is capped so small models cannot ramble.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    params: dict            # JSON schema of the arguments object
    fn: Callable[..., Any]


FINAL = "final_answer"
ESCALATE = "ask_bigger_model"


def step_schema(tools: list[Tool], *, allow_escalate: bool, thought_chars: int = 200) -> dict:
    branches = []
    names = [t.name for t in tools] + [FINAL] + ([ESCALATE] if allow_escalate else [])
    arg_schemas = {t.name: t.params for t in tools}
    arg_schemas[FINAL] = {"type": "object", "properties": {"answer": {"type": "string"}},
                          "required": ["answer"], "additionalProperties": False}
    arg_schemas[ESCALATE] = {"type": "object", "properties": {"reason": {"type": "string", "maxLength": 120}},
                             "required": ["reason"], "additionalProperties": False}
    for n in names:
        branches.append({
            "type": "object",
            "properties": {
                "thought": {"type": "string", "maxLength": thought_chars},
                "tool": {"const": n},
                "args": arg_schemas[n],
            },
            "required": ["thought", "tool", "args"],
            "additionalProperties": False,
        })
    return {"oneOf": branches}


def tools_prompt(tools: list[Tool], *, allow_escalate: bool) -> str:
    lines = ["You can use these tools. Reply with exactly one JSON object per step:",
             '{"thought": "<one short sentence>", "tool": "<name>", "args": {...}}', ""]
    for t in tools:
        lines.append(f"- {t.name}: {t.description} args={json.dumps(t.params.get('properties', {}))}")
    lines.append(f'- {FINAL}: give the final answer to the user. args={{"answer": "string"}}')
    if allow_escalate:
        lines.append(f'- {ESCALATE}: use if the step is too hard for you. args={{"reason": "string"}}')
    return "\n".join(lines)


def parse_step(text: str) -> dict | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "tool" not in obj or not isinstance(obj.get("args"), dict):
        return None
    return obj
