# liteagent

A lightweight agent runtime for local models on RAM-only PCs. It does not make the model faster at generating tokens. It stops the agent loop from redoing the same prompt work, and it stops the model from emitting tool calls that will not parse.

Two implementations live in this repo:

| | What |
| --- | --- |
| Python prototype | `liteagent/*.py`, `bench.py`, `tests/`. The original runtime. |
| Rust crate | `Cargo.toml` and `src/` at the repo root. A tokio port of the same loop. It does not depend on any Legate crate. |

The loop only appends messages, so the prompt prefix stays byte-for-byte the same on every step.

| Piece | What it does |
| --- | --- |
| Prefix store | On llama-server, the system prompt and tool list are processed once. The KV cache is saved and restored with `/slots/{id}?action=save\|restore` (`--slot-save-path`). |
| Tool grammar | One JSON schema covers every tool. llama-server enforces it as a grammar. Ollama receives it as `format`. |
| Cascade | The small model tries each step. Hard, invalid, or stuck steps go to the big model. |
| Loop guard | A repeated tool call is not run again. The model is shown the old result, then the grammar allows only `final_answer`. A small model that repeats is handed to the big model instead. |

Ollama has no slot files. The prefix store is a no-op there. The message list is still append-only, so Ollama's own prompt cache can hit.

Built-in tools, all jailed to a work folder: `calculator`, `list_files`, `read_file`, `write_note`. There is no shell. `final_answer` ends the task. `ask_bigger_model` is added only on the small model.

| Layer | Status | What it does |
| --- | --- | --- |
| 2. Prefix store | built, tested on fake server | System prompt + tool list processed once, KV cache saved to disk, restored after restarts |
| 3. Tool fast path | built, tested on fake server | One JSON schema for all tools, enforced as a grammar: every step is valid JSON naming a real tool |
| 4. Cascade | built, tested on fake server | Small model tries each step, hands hard ones to the big model |
| 5. Agent loop | built, tested on fake server | Append-only conversation so the prompt prefix is reused every step |
| 1. Expert streaming | not started | Run MoE models bigger than RAM (later; needs C++ work in llama.cpp) |

## First real run (2026-11-05)

Laptop: i7-13620H, 32 GB DDR5-5200 dual channel, CPU only (6 threads).
Model: Qwen2.5-Coder-1.5B-Instruct Q8_0, llama.cpp b12125, 10 bench tasks. Python prototype.

| Metric | Caching off | liteagent caching | Change |
| --- | --- | --- | --- |
| Total time, 10 tasks | 420.1 s | 113.4 s | 3.7x faster |
| Median task | 52.4 s | 11.5 s | 4.6x faster |
| Wait before each step | 4.71 s | 0.35 s | 13x shorter |
| Prompt tokens processed | 26,905 | 1,281 (94% reused) | 21x less work |
| Generation speed | 25.5 tok/s | 25.8 tok/s | same (bandwidth-bound) |
| Invalid tool calls | 0 / 65 | 0 / 57 | grammar works |
| Tasks solved | 3 / 10 | 4 / 10 | model too small |

Failures were the 1.5B model repeating the same tool call until the step limit.
v0.2 adds a loop guard: a repeated call is not re-run, the model is reminded of
the result, and the grammar then only allows `final_answer` (with a small model,
the step is handed to the big model instead).

## llama-server on Windows

1. Download a llama.cpp release zip from https://github.com/ggml-org/llama.cpp/releases
   (`llama-bXXXX-bin-win-cpu-x64.zip`; also try `...-win-vulkan-x64.zip`) and unzip to `C:\llama`.
2. Start the big model (an MoE model, ~16-21 GB; ~12 GB for gpt-oss-20b):

```powershell
mkdir C:\liteagent\slots
C:\llama\llama-server.exe -hf unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M --port 8080 -c 16384 -fa on -np 1 --jinja --slot-save-path C:\liteagent\slots
```

3. Optional small model for the cascade (second terminal, its own `--slot-save-path` or the same folder):

```powershell
C:\llama\llama-server.exe -hf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --port 8081 -c 8192 -fa on -np 1 --jinja --slot-save-path C:\liteagent\slots
```

Exact Hugging Face repo names change; if `-hf` cannot find one, search the model name on huggingface.co and use any Q4_K_M GGUF.

## Python prototype

Python 3.10+, no extra packages. Run from this repo.

```powershell
python bench.py --big http://127.0.0.1:8080 --slot-dir C:\liteagent\slots --no-cache   # baseline
python bench.py --big http://127.0.0.1:8080 --slot-dir C:\liteagent\slots              # with prefix cache
python bench.py --big http://127.0.0.1:8080 --small http://127.0.0.1:8081 --slot-dir C:\liteagent\slots -v  # + cascade
```

Tests, no model needed:

```powershell
python -m pytest -q tests
```

## Rust crate

Same tasks and the same four pieces (prefix store, tool grammar, cascade, loop guard), plus Ollama and OpenAI-compatible backends. Register your own tools with `Tool::new` or `Agent::register_tool`.

`--no-cache` turns off `cache_prompt`. That is the baseline.

```powershell
cargo run --bin liteagent-bench -- --big http://127.0.0.1:8080 --slot-dir C:\liteagent\slots
cargo run --bin liteagent-bench -- --big http://127.0.0.1:8080 --small http://127.0.0.1:8081 --slot-dir C:\liteagent\slots -v
cargo run --bin liteagent-bench -- --big http://127.0.0.1:8080 --slot-dir C:\liteagent\slots --no-cache
```

### Ollama

Ollama must already have the model. This crate does not pull one. Pass context length with `Backend::with_num_ctx` (`options.num_ctx`).

```powershell
ollama list
cargo run --bin liteagent-bench -- --big http://127.0.0.1:11434 --model coder-agent:latest --num-ctx 65536 -v --tasks 1
```

`Backend::connect` checks `/api/version` for Ollama and `/props` or `/health` for llama-server. Anything else that answers `/v1/models` is treated as an OpenAI-compatible server (`/v1/chat/completions` with tools).

### Library

```rust
use liteagent::{default_tools, Agent, Backend, DEFAULT_SYSTEM};

let big = Backend::connect("http://127.0.0.1:8080").await?
    .with_slot_dir(r"C:\liteagent\slots");
let mut agent = Agent::new(big, None, default_tools(r"C:\work"), DEFAULT_SYSTEM);
let outcome = agent.run("What is 17.5% of 2340?").await?;
println!(
    "{}  processed {}  reused {}  {:.1} tok/s",
    outcome.answer.unwrap_or_default(),
    outcome.stats.prompt_tokens,
    outcome.stats.cached_tokens,
    outcome.stats.tokens_per_sec,
);
```

`agent.run_stream(task)` yields `ToolCall`, `ToolResult`, `Escalation`, `Repeat`, and a final `Final` that carries the same stats.

### Tests

No model required. A fake llama-server, a fake Ollama, and a fake OpenAI server run inside the tests.

```powershell
cargo test
```

## Known risks to check on a real model

- Hybrid-attention models (Qwen3.5) may reuse less of the cache than standard-attention models (Gemma 4, gpt-oss), because llama.cpp can only rewind them to saved checkpoints.
- Forcing JSON straight after the chat template may hurt models that expect their own reasoning or channel tokens first (gpt-oss). Gemma 4 or Qwen instruct models are the safer first test.
