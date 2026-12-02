"""Strict OpenAI-compatible proxy used to imitate a vLLM endpoint in local tests.

Requests whose JSON body contains a field outside the standard OpenAI chat or
embeddings schema are rejected with HTTP 400 (as a strict server would); every
accepted request is forwarded unchanged to the upstream (local Ollama bridge).
Each request is logged as one JSON line: path, fields, accepted or rejected.
"""
import argparse, json, sys, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAT = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "n", "stream",
        "stream_options", "stop", "presence_penalty", "frequency_penalty", "seed", "response_format",
        "tools", "tool_choice", "logprobs", "top_logprobs", "user", "logit_bias"}
EMBED = {"model", "input", "encoding_format", "dimensions", "user"}


class Handler(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:11435"
    log = sys.stdout

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        with urllib.request.urlopen(self.upstream + self.path, timeout=30) as r:
            self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"))

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = {}
        allowed = CHAT if self.path.endswith("/chat/completions") else EMBED if self.path.endswith("/embeddings") else None
        extra = sorted(set(body) - allowed) if allowed is not None else []
        record = {"path": self.path, "fields": sorted(body), "rejected_fields": extra}
        if extra:
            record["status"] = 400
            self.log.write(json.dumps(record) + "\n"); self.log.flush()
            msg = json.dumps({"error": {"message": f"Unsupported fields: {extra}", "type": "BadRequestError"}}).encode()
            return self._send(400, msg)
        request = urllib.request.Request(self.upstream + self.path, data=raw, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": self.headers.get("Authorization", "Bearer x")})
        try:
            with urllib.request.urlopen(request, timeout=1200) as r:
                data = r.read(); record["status"] = r.status
                self._send(r.status, data, r.headers.get("Content-Type", "application/json"))
        except urllib.error.HTTPError as e:
            data = e.read(); record["status"] = e.code
            self._send(e.code, data)
        self.log.write(json.dumps(record) + "\n"); self.log.flush()

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--upstream", default="http://127.0.0.1:11435")
    p.add_argument("--log", default="-")
    a = p.parse_args()
    Handler.upstream = a.upstream.rstrip("/")
    if a.log != "-":
        Handler.log = open(a.log, "a", encoding="utf-8")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
