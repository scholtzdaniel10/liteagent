# liteagent: a lightweight agent runtime for cheap PCs (prototype v0.1)

Makes local models faster *for agents* on RAM-only PCs by cutting wasted work,
not by changing the model. It sits on top of llama.cpp's `llama-server`.

| Layer | Status | What it does |
| --- | --- | --- |
| 2. Prefix store | built, tested on fake server | System prompt + tool list processed once, KV cache saved to disk, restored after restarts |
| 3. Tool fast path | built, tested on fake server | One JSON schema for all tools, enforced as a grammar: every step is valid JSON naming a real tool |
| 4. Cascade | built, tested on fake server | Small model tries each step, hands hard ones to the big model |
| 5. Agent loop | built, tested on fake server | Append-only conversation so the prompt prefix is reused every step |
| 1. Expert streaming | not started | Run MoE models bigger than RAM (later; needs C++ work in llama.cpp) |

## First real run (2026-11-05)

Laptop: i7-13620H, 32 GB DDR5-5200 dual channel, CPU only (6 threads).
Model: Qwen2.5-Coder-1.5B-Instruct Q8_0, llama.cpp b12125, 10 bench tasks.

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

## Run it on Windows (laptop or mini PC)

1. Download a llama.cpp release zip from https://github.com/ggml-org/llama.cpp/releases
   (`llama-bXXXX-bin-win-cpu-x64.zip`; also try `...-win-vulkan-x64.zip`) and unzip to `C:\llama`.
2. Start the big model (an MoE model, ~16-21 GB; ~12 GB for gpt-oss-20b):

```powershell
mkdir C:\liteagent\slots
C:\llama\llama-server.exe -hf unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M --port 8080 -c 16384 -fa on -np 1 --jinja --slot-save-path C:\liteagent\slots
```

3. Optional small model for the cascade (second terminal):

```powershell
C:\llama\llama-server.exe -hf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --port 8081 -c 8192 -fa on -np 1 --jinja --slot-save-path C:\liteagent\slots
```

4. Run the speed test (Python 3.10+, no extra packages):

```powershell
cd lite-runtime
python bench.py --big http://127.0.0.1:8080 --slot-dir C:\liteagent\slots --no-cache   # baseline
python bench.py --big http://127.0.0.1:8080 --slot-dir C:\liteagent\slots              # with prefix cache
python bench.py --big http://127.0.0.1:8080 --small http://127.0.0.1:8081 --slot-dir C:\liteagent\slots -v  # + cascade
```

Exact Hugging Face repo names change; if `-hf` cannot find one, search the model name on huggingface.co and use any Q4_K_M GGUF.

## Tests (no model needed)

```
python -m pytest -q tests
```

## Known risks to check on the first real run

- Hybrid-attention models (Qwen3.5) may reuse less of the cache than standard-attention models (Gemma 4, gpt-oss), because llama.cpp can only rewind them to saved checkpoints.
- Forcing JSON straight after the chat template may hurt models that expect their own reasoning or channel tokens first (gpt-oss). Gemma 4 or Qwen instruct models are the safer first test.
