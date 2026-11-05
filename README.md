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

On the fake server the cached run reused 94% of prompt tokens and cut simulated
time-to-first-token from 0.46 s to 0.03 s per step. Real numbers come from the
first run on a real model.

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
