"""Project-local WSL-to-Windows bridge for Ollama's HTTP API.

Windows executables launched from WSL use the Windows network namespace, so
curl.exe can reach a Windows service bound only to 127.0.0.1.  This bridge
keeps both sides loopback-only and avoids changing global WSL networking or
exposing Ollama on the LAN.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar


class OllamaBridgeHandler(BaseHTTPRequestHandler):
    upstream: ClassVar[str] = "http://127.0.0.1:11434"
    curl_exe: ClassVar[str] = "/mnt/c/Windows/System32/curl.exe"
    timeout_s: ClassVar[int] = 1200

    def do_GET(self) -> None:  # noqa: N802
        self._forward()

    def do_POST(self) -> None:  # noqa: N802
        self._forward()

    def do_DELETE(self) -> None:  # noqa: N802
        self._forward()

    def _forward(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        url = f"{self.upstream}{self.path}"
        args = [
            self.curl_exe,
            "--silent",
            "--show-error",
            "--request",
            self.command,
            "--connect-timeout",
            "5",
            "--max-time",
            str(self.timeout_s),
            "--write-out",
            "\\n%{http_code}",
            "--url",
            url,
        ]
        content_type = self.headers.get("Content-Type")
        authorization = self.headers.get("Authorization")
        if content_type:
            args.extend(["--header", f"Content-Type: {content_type}"])
        if authorization:
            args.extend(["--header", f"Authorization: {authorization}"])
        if body:
            args.extend(["--data-binary", "@-"])

        try:
            completed = subprocess.run(
                args,
                input=body,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=self.timeout_s + 10,
            )
            response_body, separator, status_text = completed.stdout.rpartition(b"\n")
            if completed.returncode != 0 or not separator or not status_text.isdigit():
                error = completed.stderr.decode("utf-8", errors="replace").strip()
                self._json_error(502, error or "Windows Ollama request failed")
                return
            status = int(status_text)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)
        except subprocess.TimeoutExpired:
            self._json_error(504, "Windows Ollama request timed out")
        except Exception as exc:  # keep bridge failures visible to preflight
            self._json_error(502, f"Bridge failure: {exc}")

    def _json_error(self, status: int, message: str) -> None:
        body = json.dumps({"error": message}, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[ollama-bridge] {self.address_string()} {fmt % args}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--upstream", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    OllamaBridgeHandler.upstream = args.upstream.rstrip("/")
    OllamaBridgeHandler.timeout_s = args.timeout
    server = ThreadingHTTPServer((args.host, args.port), OllamaBridgeHandler)
    print(
        f"Ollama bridge listening on http://{args.host}:{args.port} "
        f"-> {OllamaBridgeHandler.upstream}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

