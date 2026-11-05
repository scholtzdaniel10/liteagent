"""Layer 2: prefix store.

An agent's system prompt + tool list is identical on every turn. Reading it
costs thousands of tokens of prompt processing, the slowest thing a cheap PC
does. We process it once, save the resulting KV cache to disk, and restore it
(a file read, ~1 s) whenever the slot has lost it: after a restart, or after
another agent used the slot.
"""
from __future__ import annotations

import hashlib
import os

from .client import LlamaServer


class PrefixStore:
    def __init__(self, server: LlamaServer, save_dir: str | None = None):
        self.server = server
        # Must match llama-server --slot-save-path; only used to check existence.
        self.save_dir = save_dir
        self.loaded_key: str | None = None
        self.stats = {"warm_hits": 0, "restores": 0, "builds": 0}

    @staticmethod
    def key_for(prefix_text: str, model_tag: str) -> str:
        return hashlib.sha256((model_tag + "\0" + prefix_text).encode()).hexdigest()[:24]

    def ensure(self, prefix_text: str) -> str:
        """Make sure the server slot holds the KV cache for prefix_text."""
        key = self.key_for(prefix_text, self.server.name)
        if self.loaded_key == key:
            self.stats["warm_hits"] += 1
            return "warm"
        fname = f"{key}.bin"
        on_disk = self.save_dir is None or os.path.exists(os.path.join(self.save_dir, fname))
        if on_disk:
            try:
                self.server.slot_restore(fname)
                self.loaded_key = key
                self.stats["restores"] += 1
                return "restored"
            except Exception:
                pass  # not there yet / server built without --slot-save-path
        # Build: process the prefix once (no generation), then save it.
        self.server.complete(prefix_text, n_predict=0)
        try:
            self.server.slot_save(fname)
        except Exception:
            pass  # still fine: the in-memory cache works, just not across restarts
        self.loaded_key = key
        self.stats["builds"] += 1
        return "built"
