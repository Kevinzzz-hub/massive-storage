"""Pass-through recorder in front of cloud8b_proxy: saves each chat request (images as files) and the reply."""
import argparse, base64, hashlib, json, os, threading, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
A = None; LOCK = threading.Lock(); N = [0]
class H(BaseHTTPRequestHandler):
    def _fwd(self, method, raw=None):
        req = urllib.request.Request(A.upstream + self.path, data=raw, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r: return r.status, r.read()
        except urllib.error.HTTPError as e: return e.code, e.read()
    def _send(self, code, data):
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self): self._send(*self._fwd("GET"))
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
        code, data = self._fwd("POST", raw)
        if self.path.endswith("/chat/completions"):
            with LOCK: N[0] += 1; n = N[0]
            body = json.loads(raw); imgs = []
            for m in body.get("messages", []):
                if isinstance(m.get("content"), list):
                    for p in m["content"]:
                        if p.get("type") == "image_url":
                            u = p["image_url"]["url"]
                            if u.startswith("data:"):
                                b = base64.b64decode(u.split(",", 1)[1]); h = hashlib.md5(b).hexdigest()[:10]
                                ext = "jpg" if "jpeg" in u[:30] else "png"
                                open(f"{A.dir}/img_{h}.{ext}", "wb").write(b); p["image_url"]["url"] = f"img_{h}.{ext}"; imgs.append(p["image_url"]["url"])
            try: reply = json.loads(data)["choices"][0]["message"]["content"]
            except Exception: reply = data.decode("utf-8", "replace")[:500]
            json.dump({"n": n, "status": code, "images": imgs, "messages": body.get("messages"), "max_tokens": body.get("max_tokens"), "reply": reply},
                      open(f"{A.dir}/call_{n:03d}.json", "w"), ensure_ascii=False, indent=1)
        self._send(code, data)
    def log_message(self, *a): pass
p = argparse.ArgumentParser(); p.add_argument("--port", type=int); p.add_argument("--upstream"); p.add_argument("--dir")
A = p.parse_args(); os.makedirs(A.dir, exist_ok=True)
ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
