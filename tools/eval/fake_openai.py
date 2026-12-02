"""Instant OpenAI-compatible stand-ins (chat / embeddings / rerank) for measuring our own CPU time.

Model latency is removed so the query time that remains is the work our code does itself
(graph retrieval, evidence selection, prompt and image preparation), which stays the same
on the judges' machine. Responses are deterministic but meaningless.
"""
import argparse, hashlib, json, random, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = ""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.send({"data": [{"id": "m"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.endswith("/embeddings"):
            inp = body["input"]; inp = [inp] if isinstance(inp, str) else inp
            out = []
            for i, t in enumerate(inp):
                r = random.Random(hashlib.md5(t.encode()).hexdigest()); out.append({"index": i, "embedding": [r.uniform(-1, 1) for _ in range(1024)]})
            return self.send({"data": out, "model": body.get("model"), "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        if self.path.endswith("/rerank"):
            docs = body.get("documents", [])
            return self.send({"results": [{"index": i, "relevance_score": 1.0 / (i + 1)} for i in range(min(len(docs), body.get("top_n") or len(docs)))]})
        text = json.dumps(body.get("messages", []))
        if LOG:
            with open(LOG, "a") as f:
                f.write(hashlib.md5(json.dumps(body.get("messages", []), sort_keys=True).encode()).hexdigest() + "\n")
            def strip(m):
                c = m.get("content")
                if isinstance(c, list):
                    c = [{"type": "image", "md5": hashlib.md5(p.get("image_url", {}).get("url", "").encode()).hexdigest()} if p.get("type") == "image_url" else p for p in c]
                return {"role": m.get("role"), "content": c}
            with open(LOG + ".bodies.jsonl", "a") as f:
                f.write(json.dumps({k: v for k, v in body.items() if k != "messages"} | {"messages": [strip(m) for m in body.get("messages", [])]}, ensure_ascii=False) + "\n")
        ans = '{"high_level_keywords":["topic"],"low_level_keywords":["entity"]}' if "keywords" in text.lower() and "json" in text.lower() else "Placeholder answer."
        self.send({"id": "x", "object": "chat.completion", "model": body.get("model"),
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": 3, "total_tokens": len(text) // 4 + 3}})

p = argparse.ArgumentParser(); p.add_argument("--ports", default="8100,8001,8102"); p.add_argument("--log", default=""); a = p.parse_args()
LOG = a.log
for port in map(int, a.ports.split(",")):
    s = ThreadingHTTPServer(("127.0.0.1", port), H); threading.Thread(target=s.serve_forever, daemon=True).start()
print("fake services on", a.ports, flush=True)
while True: time.sleep(3600)
