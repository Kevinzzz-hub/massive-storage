"""Judge-like endpoint for local evaluation.

Chat requests go to the official Qwen3-VL-8B-Instruct model on the DashScope
OpenAI-compatible API (full precision, long context, like the judges' vLLM);
embedding requests go to the local bge-m3 service. Like a strict vLLM server,
requests with fields outside the OpenAI schema are rejected with HTTP 400.

The API key is read from credentials.json inside this process and is never
printed or logged. Token usage is logged per request and a hard cap on input
tokens stops further chat requests (HTTP 429) once reached.
"""
import argparse, json, sys, threading, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAT = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "n", "stream",
        "stream_options", "stop", "presence_penalty", "frequency_penalty", "seed", "response_format",
        "tools", "tool_choice", "logprobs", "top_logprobs", "user", "logit_bias"}
EMBED = {"model", "input", "encoding_format", "dimensions", "user"}


class State:
    lock = threading.Lock()
    prompt = completion = calls = rejected = errors = 0
    cap = 0
    base = key = model = embed_upstream = embed_model = ""
    log = sys.stdout


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _log(self, record):
        with State.lock:
            State.log.write(json.dumps(record) + "\n"); State.log.flush()

    def do_GET(self):
        if self.path.endswith("/usage"):
            with State.lock:
                body = dict(prompt_tokens=State.prompt, completion_tokens=State.completion, calls=State.calls,
                            rejected=State.rejected, errors=State.errors, cap=State.cap)
            return self._send(200, json.dumps(body).encode())
        try:
            with urllib.request.urlopen(State.embed_upstream + self.path, timeout=30) as r:
                self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
        except Exception as exc:
            self._send(502, json.dumps({"error": type(exc).__name__}).encode())

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {}
        is_chat = self.path.endswith("/chat/completions")
        allowed = CHAT if is_chat else EMBED if self.path.endswith("/embeddings") else None
        extra = sorted(set(body) - allowed) if allowed is not None else []
        record = {"path": self.path, "fields": sorted(body), "rejected_fields": extra}
        if extra:
            with State.lock:
                State.rejected += 1
            record["status"] = 400; self._log(record)
            return self._send(400, json.dumps({"error": {"message": f"Unsupported fields: {extra}",
                                                         "type": "BadRequestError"}}).encode())
        if not is_chat:
            if State.embed_model and isinstance(body, dict) and "model" in body:
                body["model"] = State.embed_model
                raw = json.dumps(body).encode()
            req = urllib.request.Request(State.embed_upstream + self.path, data=raw, method="POST",
                                         headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))
            except urllib.error.HTTPError as e:
                return self._send(e.code, e.read())
        with State.lock:
            over = State.prompt >= State.cap
        if over:
            record["status"] = 429; record["cap_reached"] = True; self._log(record)
            return self._send(429, json.dumps({"error": {"message": "local evaluation token cap reached"}}).encode())
        record["images"] = sum(1 for m in body.get("messages", []) if isinstance(m.get("content"), list)
                               for part in m["content"] if isinstance(part, dict) and part.get("type") == "image_url")
        record["max_tokens"] = body.get("max_tokens")
        record["t"] = round(__import__("time").time(), 2)
        body["model"] = State.model
        body["stream"] = False
        body.pop("stream_options", None)
        req = urllib.request.Request(State.base + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + State.key})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = r.read(); record["status"] = r.status
            usage = (json.loads(data).get("usage") or {})
            with State.lock:
                State.calls += 1
                State.prompt += int(usage.get("prompt_tokens", 0) or 0)
                State.completion += int(usage.get("completion_tokens", 0) or 0)
            record["usage"] = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")}
            self._log(record)
            return self._send(200, data)
        except urllib.error.HTTPError as e:
            data = e.read(); record["status"] = e.code
            with State.lock:
                State.errors += 1
            record["error"] = data.decode("utf-8", "replace").replace(State.key, "[REDACTED]")[:400]
            self._log(record)
            return self._send(e.code, data.replace(State.key.encode(), b"[REDACTED]"))
        except Exception as exc:
            with State.lock:
                State.errors += 1
            record["status"] = 502; record["error"] = type(exc).__name__; self._log(record)
            return self._send(502, json.dumps({"error": {"message": type(exc).__name__}}).encode())

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--credentials", required=True)
    p.add_argument("--model", default="qwen3-vl-8b-instruct")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--embed-upstream", default="http://127.0.0.1:11435")
    p.add_argument("--embed-model", default="", help="rewrite the embedding model name (local Ollama alias)")
    p.add_argument("--cap-prompt-tokens", type=int, default=2_000_000)
    p.add_argument("--log", default="-")
    p.add_argument("--check-model", action="store_true")
    a = p.parse_args()
    cred = json.load(open(a.credentials))
    State.base = cred["base_url"].rstrip("/"); State.key = cred["api_key"]; State.model = a.model
    State.embed_upstream = a.embed_upstream.rstrip("/"); State.cap = a.cap_prompt_tokens; State.embed_model = a.embed_model
    if a.check_model:
        req = urllib.request.Request(State.base + "/chat/completions", method="POST",
                                     data=json.dumps({"model": a.model, "max_tokens": 8,
                                                      "messages": [{"role": "user", "content": "Reply OK."}]}).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + State.key})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.load(r)
            print("model_ok", a.model, repr(out["choices"][0]["message"]["content"])[:40], out.get("usage"))
        except urllib.error.HTTPError as e:
            print("model_check_failed", e.code, e.read().decode("utf-8", "replace").replace(State.key, "[REDACTED]")[:300])
            sys.exit(1)
        return
    if a.log != "-":
        State.log = open(a.log, "a", encoding="utf-8")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
