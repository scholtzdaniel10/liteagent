"""Thin client for llama.cpp's llama-server native API.

We use the native endpoints (not /v1/chat/completions) because they give us
three things the speed tricks need:
  * /apply-template  -> render the prompt ourselves, so the prefix is byte-stable
  * /completion      -> json_schema constrained output + per-call timings
  * /slots/{id}      -> save / restore the KV cache to disk (the prefix store)
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field


@dataclass
class CallStats:
    model: str
    prompt_tokens: int = 0          # tokens actually processed this call
    cached_tokens: int = 0          # tokens reused from the KV cache
    prompt_ms: float = 0.0          # ~ time to first token
    gen_tokens: int = 0
    gen_ms: float = 0.0
    wall_ms: float = 0.0

    @property
    def gen_tps(self) -> float:
        return self.gen_tokens / (self.gen_ms / 1000) if self.gen_ms else 0.0


@dataclass
class LlamaServer:
    url: str = "http://127.0.0.1:8080"
    name: str = "big"
    slot: int = 0
    timeout: float = 600
    cache: bool = True              # False = baseline with prompt caching off
    history: list[CallStats] = field(default_factory=list)

    # -- low level -------------------------------------------------------
    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read() or b"{}")

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    # -- prompt rendering -------------------------------------------------
    def render(self, messages: list[dict]) -> str:
        """Use the model's own chat template, rendered by the server."""
        return self._post("/apply-template", {"messages": messages})["prompt"]

    # -- generation -------------------------------------------------------
    def complete(self, prompt: str, *, json_schema: dict | None = None,
                 n_predict: int = 512, temperature: float = 0.2) -> tuple[str, CallStats]:
        body = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "cache_prompt": self.cache, # reuse the KV cache for the shared prefix
            "id_slot": self.slot,       # always the same slot, so the cache sticks
            "stream": False,
        }
        if json_schema is not None:
            body["json_schema"] = json_schema   # server turns this into a grammar
        t0 = time.perf_counter()
        out = self._post("/completion", body)
        wall = (time.perf_counter() - t0) * 1000
        t = out.get("timings", {})
        st = CallStats(
            model=self.name,
            prompt_tokens=int(t.get("prompt_n", 0)),
            cached_tokens=int(out.get("tokens_cached", 0)) - int(t.get("prompt_n", 0)) - int(t.get("predicted_n", 0)),
            prompt_ms=float(t.get("prompt_ms", 0.0)),
            gen_tokens=int(t.get("predicted_n", 0)),
            gen_ms=float(t.get("predicted_ms", 0.0)),
            wall_ms=wall,
        )
        st.cached_tokens = max(st.cached_tokens, 0)
        self.history.append(st)
        return out.get("content", ""), st

    # -- KV cache persistence (needs llama-server --slot-save-path DIR) -----
    def slot_save(self, filename: str) -> dict:
        return self._post(f"/slots/{self.slot}?action=save", {"filename": filename})

    def slot_restore(self, filename: str) -> dict:
        return self._post(f"/slots/{self.slot}?action=restore", {"filename": filename})
