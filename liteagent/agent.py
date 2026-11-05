"""Layers 4 + 5: model cascade and the agent loop.

Each step goes to the small model first. It can answer, call a tool, or pick
`ask_bigger_model`. The big model is only woken up for those steps, or when the
small model's tool call fails validation. With one server (no small model) the
big model does every step.

The conversation only ever grows at the end, so the rendered prompt keeps an
identical prefix every turn and llama-server's cache_prompt reuses it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .client import CallStats, LlamaServer
from .prefix_store import PrefixStore
from .toolpath import ESCALATE, FINAL, Tool, parse_step, step_schema, tools_prompt

SYSTEM = ("You are a careful assistant that solves tasks step by step using tools. "
          "Use tools for arithmetic and for anything about files; never guess file contents. "
          "Keep thoughts to one short sentence.")


@dataclass
class Brain:
    server: LlamaServer
    system: str
    schema: dict
    store: PrefixStore

    @classmethod
    def make(cls, server: LlamaServer, tools: list[Tool], *, escalate: bool, save_dir: str | None):
        system = SYSTEM + "\n\n" + tools_prompt(tools, allow_escalate=escalate)
        return cls(server, system, step_schema(tools, allow_escalate=escalate), PrefixStore(server, save_dir))

    def shared_prefix(self) -> str:
        """The part of the prompt that is the same on every task: the longest
        common prefix of two renders that differ only in the user message."""
        a = self.server.render([{"role": "system", "content": self.system}, {"role": "user", "content": "A"}])
        b = self.server.render([{"role": "system", "content": self.system}, {"role": "user", "content": "B"}])
        i = 0
        while i < min(len(a), len(b)) and a[i] == b[i]:
            i += 1
        return a[:i]

    def step(self, convo: list[dict], n_predict: int) -> tuple[dict | None, str, CallStats]:
        if self.server.cache:
            self.store.ensure(self.shared_prefix())
        prompt = self.server.render([{"role": "system", "content": self.system}] + convo)
        text, st = self.server.complete(prompt, json_schema=self.schema, n_predict=n_predict)
        return parse_step(text), text, st


@dataclass
class RunResult:
    answer: str | None
    steps: list[dict] = field(default_factory=list)
    calls: list[CallStats] = field(default_factory=list)
    escalations: int = 0
    invalid: int = 0
    wall_s: float = 0.0


class Agent:
    def __init__(self, tools: list[Tool], big: LlamaServer, small: LlamaServer | None = None,
                 *, slot_save_dir: str | None = None, max_steps: int = 8, n_predict: int = 384,
                 verbose: bool = False):
        self.tools = {t.name: t for t in tools}
        self.big = Brain.make(big, tools, escalate=False, save_dir=slot_save_dir)
        self.small = Brain.make(small, tools, escalate=True, save_dir=slot_save_dir) if small else None
        self.max_steps, self.n_predict, self.verbose = max_steps, n_predict, verbose

    def _run_tool(self, step: dict) -> str:
        tool = self.tools.get(step["tool"])
        if tool is None:
            return f"error: unknown tool {step['tool']}"
        try:
            return str(tool.fn(**step["args"]))
        except TypeError as e:
            return f"error: bad arguments: {e}"

    def run(self, task: str) -> RunResult:
        t0 = time.perf_counter()
        res = RunResult(answer=None)
        convo = [{"role": "user", "content": task}]
        for _ in range(self.max_steps):
            step = None
            if self.small:
                step, raw, st = self.small.step(convo, self.n_predict)
                res.calls.append(st)
                if step is None:
                    res.invalid += 1
                if step is None or step["tool"] == ESCALATE or (
                        step["tool"] not in self.tools and step["tool"] != FINAL):
                    res.escalations += 1
                    step = None
            if step is None:
                step, raw, st = self.big.step(convo, self.n_predict)
                res.calls.append(st)
                if step is None:
                    res.invalid += 1
                    convo += [{"role": "assistant", "content": raw},
                              {"role": "user", "content": "That was not valid. Reply with one JSON step."}]
                    continue
            res.steps.append(step)
            if self.verbose:
                print(f"  [{res.calls[-1].model}] {step['tool']} {json.dumps(step['args'])[:120]}")
            convo.append({"role": "assistant", "content": json.dumps(step)})
            if step["tool"] == FINAL:
                res.answer = step["args"].get("answer", "")
                break
            convo.append({"role": "user", "content": "Tool result:\n" + self._run_tool(step)})
        res.wall_s = time.perf_counter() - t0
        return res
