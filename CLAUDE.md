# liteagent: context for Claude Code

## What this is
A lightweight agent runtime that makes local LLMs fast enough for agentic tool use on cheap,
RAM-only PCs (no discrete GPU). Rin and a friend are building it as a South African local-AI
venture. The plan is to prove the speed-up on Rin's laptop before buying a mini PC (target: GMKtec M6 Ultra,
Ryzen 5 7640HS, 32 GB DDR5-4800).

Rin is new to Linux and low-level work. Explain plainly, give copy-paste commands, keep
downloads small and ask before anything large (they pushed back on a 20 GB download).

## Core principle
On RAM-only machines, generation speed ~= memory bandwidth / bytes of active weights per token.
No flag beats that. We win by (1) MoE models with few active params, (2) never redoing work in
agent loops. Design doc: https://claude.ai/artifact/3MpZsWficn3vanf5rFqVf7

## Layers
| Layer | Code | Status |
| --- | --- | --- |
| 1. Expert streaming (MoE experts from SSD, hot experts pinned in RAM) | none yet | not started, C++ in llama.cpp |
| 2. Prefix store (KV cache of system prompt + tools saved/restored via llama-server slots) | liteagent/prefix_store.py | works on real model |
| 3. Tool fast path (one JSON schema for all tools, enforced as a grammar) | liteagent/toolpath.py | works: 0 invalid calls of 122 |
| 4. Cascade (small model first, escalate hard or stuck steps to big) | liteagent/agent.py | tested on fake server only |
| 5. Agent loop + loop guard (repeat call -> grammar forces final_answer) | liteagent/agent.py | v0.2, not yet run on real model |

Talks to llama.cpp `llama-server` native API: /apply-template, /completion (json_schema,
cache_prompt, id_slot), /slots/{id}?action=save|restore (needs --slot-save-path).

## Dev machine (Rin's laptop)
i7-13620H (6P+4E, AVX2), 32 GB DDR5-5200 dual channel, Intel UHD iGPU only, ~46 GB free disk.
llama.cpp b12125 CPU build at C:\Users\schol\projects\llama. Old v0.1 copy + result JSONs at
C:\Users\schol\projects\liteagent. Model in use: Qwen3-4B-Instruct-2507 Q4_K_M (LM Studio models folder).

Start the server (Rin may need to approve running the exe):
```
C:\Users\schol\projects\llama\llama-server.exe -m <gguf> --port 8080 -c 8192 -fa on -np 1 -t 6 --jinja --slot-save-path C:\Users\schol\projects\liteagent-repo\slots
```

## Commands
- Tests (no model needed): `python -m pytest -q tests` (fake llama-server in tests/fake_server.py)
- Benchmark: `python bench.py --big http://127.0.0.1:8080 --slot-dir <slots dir> [--no-cache] [-v] [--json out.json]`

## Results so far
v0.1, Qwen2.5-Coder-1.5B Q8, 10 tasks: caching 420 s -> 113 s total, 4.71 s -> 0.35 s wait per
step, 94% prompt reuse, 25.5 tok/s generation (unchanged, bandwidth-bound), 3-4/10 solved
(model repeated tool calls; fixed by the v0.2 loop guard).

## Next steps
1. Rerun bench on v0.2 with the 4B model; then try the cascade (4B small + bigger MoE as big when disk allows).
2. Speculative decoding (draft model / n-gram) for JSON tool calls.
3. Trace-based expert pinning + SSD expert streaming (layer 1); try existing PoCs first:
   llama.cpp discussions #23324 and #27149, github.com/Helldez/BigMoeOnEdge.
