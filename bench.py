"""Speed + reliability test for the runtime.

Runs a fixed set of agent tasks with checkable answers and reports, per mode:
  * time to first token (prompt processing time per step)
  * generation speed (tokens/s)
  * prompt tokens actually processed vs reused from cache
  * valid tool-call rate, escalations, tasks solved, total wall time

Usage (with llama-server running, see README):
  python bench.py --big http://127.0.0.1:8080
  python bench.py --big http://127.0.0.1:8080 --small http://127.0.0.1:8081
  python bench.py --big ... --no-cache      # baseline: caching off, to see the gain
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile

from liteagent import Agent, LlamaServer, default_tools

FILES = {
    "invoices/jan.txt": "Invoice total: R 1250\nClient: Mokoena Bakery\n",
    "invoices/feb.txt": "Invoice total: R 980\nClient: Mokoena Bakery\n",
    "invoices/mar.txt": "Invoice total: R 1415\nClient: Dlamini Motors\n",
    "notes/meeting.txt": "Next meeting: Thursday 14:00. Bring the price list.\n",
    "prices.csv": "item,price\ncoffee,32\nmuffin,28\nsandwich,55\n",
}

# (task, check) pairs. check = substring(s) that must appear in the answer.
TASKS = [
    ("What is 17.5% of 2340?", ["409.5"]),
    ("Multiply 1250 by 12, then subtract 3999.", ["11001"]),
    ("What time is the next meeting? Check notes/meeting.txt.", ["14:00"]),
    ("Add up the invoice totals for jan, feb and mar in the invoices folder.", ["3645"]),
    ("Which client is on the March invoice?", ["Dlamini"]),
    ("How much do 3 coffees and 2 muffins cost? Use prices.csv.", ["152"]),
    ("List the files in the invoices folder and tell me how many there are.", ["3"]),
    ("Write a note called todo.txt that says 'call Mokoena Bakery', then confirm.", "file:todo.txt"),
    ("What is the average of the jan and feb invoice totals?", ["1115"]),
    ("Price of a sandwich plus 15% VAT?", ["63.25"]),
]


def make_workdir() -> str:
    d = tempfile.mkdtemp(prefix="liteagent_bench_")
    for rel, text in FILES.items():
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", default="http://127.0.0.1:8080")
    ap.add_argument("--small", default=None)
    ap.add_argument("--slot-dir", default=None, help="same folder as llama-server --slot-save-path")
    ap.add_argument("--no-cache", action="store_true", help="disable prompt caching (baseline)")
    ap.add_argument("--tasks", type=int, default=len(TASKS))
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", default=None, help="write raw results to this file")
    a = ap.parse_args()

    big = LlamaServer(a.big, name="big")
    small = LlamaServer(a.small, name="small") if a.small else None
    for s in filter(None, [big, small]):
        if not s.health():
            raise SystemExit(f"llama-server not reachable at {s.url}")
        s.cache = not a.no_cache

    work = make_workdir()
    agent = Agent(default_tools(work), big, small, slot_save_dir=a.slot_dir, verbose=a.verbose)

    rows, solved = [], 0
    for i, (task, checks) in enumerate(TASKS[: a.tasks], 1):
        r = agent.run(task)
        if isinstance(checks, str) and checks.startswith("file:"):
            ok = os.path.exists(os.path.join(work, checks[5:]))   # judge by the effect, not the wording
        else:
            ok = r.answer is not None and all(c.lower() in r.answer.lower() for c in checks)
        solved += ok
        steps = len(r.calls)
        rows.append({
            "task": task, "ok": ok, "answer": r.answer, "wall_s": round(r.wall_s, 2),
            "calls": steps, "escalations": r.escalations, "invalid": r.invalid, "repeats": r.repeats,
            "prompt_tokens": sum(c.prompt_tokens for c in r.calls),
            "cached_tokens": sum(c.cached_tokens for c in r.calls),
            "prompt_ms": sum(c.prompt_ms for c in r.calls),
            "gen_tokens": sum(c.gen_tokens for c in r.calls),
            "gen_ms": sum(c.gen_ms for c in r.calls),
        })
        print(f"[{i:2}] {'PASS' if ok else 'FAIL'} {r.wall_s:6.1f}s  calls={steps} esc={r.escalations} "
              f"| {task[:50]}  -> {str(r.answer)[:60]}")

    calls = sum(r["calls"] for r in rows) or 1
    gen_t = sum(r["gen_tokens"] for r in rows)
    gen_s = sum(r["gen_ms"] for r in rows) / 1000
    pt = sum(r["prompt_tokens"] for r in rows)
    ct = sum(r["cached_tokens"] for r in rows)
    print("\n=== summary ===")
    print(f"tasks solved        : {solved}/{len(rows)}")
    print(f"total time          : {sum(r['wall_s'] for r in rows):.1f} s "
          f"(median task {statistics.median(r['wall_s'] for r in rows):.1f} s)")
    print(f"avg time to 1st tok : {sum(r['prompt_ms'] for r in rows) / calls / 1000:.2f} s per step")
    print(f"generation speed    : {gen_t / gen_s if gen_s else 0:.1f} tok/s")
    print(f"prompt tokens       : {pt} processed, {ct} reused from cache "
          f"({100 * ct / (pt + ct) if pt + ct else 0:.0f}% reused)")
    print(f"invalid tool calls  : {sum(r['invalid'] for r in rows)} of {calls} model calls")
    print(f"escalations to big  : {sum(r['escalations'] for r in rows)}")
    print(f"repeated calls caught: {sum(r['repeats'] for r in rows)}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
