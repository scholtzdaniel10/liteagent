"""A fake llama-server for testing the plumbing without a model.

It mimics the endpoints the runtime uses and simulates the costs that matter:
prompt processing is charged per *uncached* character, so caching effects show
up in the timings exactly as they would on a real server. Replies come from a
script so tests are deterministic.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PP_MS_PER_CHAR = 0.5     # pretend prompt processing cost
GEN_MS_PER_CHAR = 2.0


class Fake:
    def __init__(self, script):
        self.script = list(script)   # list of reply strings (JSON steps)
        self.slots = {}              # slot id -> cached prompt text
        self.saved = {}              # filename -> prompt text
        self.calls = []


def make_handler(fake: Fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send({"status": "ok"} if self.path == "/health" else {}, 200 if self.path == "/health" else 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            path, _, query = self.path.partition("?")
            if path == "/apply-template":
                out = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in body["messages"])
                return self._send({"prompt": out + "<|assistant|>"})
            if path.startswith("/slots/"):
                sid = int(path.split("/")[2])
                fn = body["filename"]
                if "action=save" in query:
                    fake.saved[fn] = fake.slots.get(sid, "")
                    return self._send({"id_slot": sid, "filename": fn})
                if fn not in fake.saved:
                    return self._send({"error": "no file"}, 400)
                fake.slots[sid] = fake.saved[fn]
                return self._send({"id_slot": sid, "filename": fn})
            if path == "/completion":
                sid = body.get("id_slot", 0)
                prompt = body["prompt"]
                prev = fake.slots.get(sid, "") if body.get("cache_prompt") else ""
                n = 0
                while n < min(len(prev), len(prompt)) and prev[n] == prompt[n]:
                    n += 1
                new = len(prompt) - n
                content = "" if body.get("n_predict") == 0 else fake.script.pop(0)
                fake.slots[sid] = prompt + content
                fake.calls.append({"cached": n, "new": new, "schema": "json_schema" in body})
                return self._send({
                    "content": content,
                    "tokens_cached": len(prompt) + len(content),
                    "timings": {"prompt_n": new, "prompt_ms": new * PP_MS_PER_CHAR,
                                "predicted_n": len(content), "predicted_ms": len(content) * GEN_MS_PER_CHAR},
                })
            self._send({}, 404)
    return H


def serve(script, port=0):
    fake = Fake(script)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(fake))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return fake, srv, f"http://127.0.0.1:{srv.server_address[1]}"
