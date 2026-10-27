"""Configure local Bailian credentials and send one minimal connection probe.

Standard library only. Credentials are saved in the ignored .run directory.
This tool does not change RAG configuration or rebuild the index.
"""

import argparse
import getpass
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings


ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = ROOT / ".run" / "bailian_api"
CREDENTIALS = STATE_DIR / "credentials.json"
MODEL = "qwen3.8-max-0902"
LEGACY_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def write_private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
        if os.name == "posix":
            path.chmod(0o600)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_base_url(base_url):
    if not isinstance(base_url, str):
        raise ValueError("Invalid API endpoint.")
    parsed = urllib.parse.urlsplit(base_url)
    host_ok = parsed.hostname == "dashscope.aliyuncs.com" or re.fullmatch(
        r"[a-zA-Z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com",
        parsed.hostname or "",
    )
    if not (
        parsed.scheme == "https"
        and host_ok
        and parsed.path == "/compatible-mode/v1"
        and parsed.netloc == parsed.hostname
        and not parsed.query
        and not parsed.fragment
    ):
        raise ValueError("Only the official Beijing Bailian endpoint is allowed.")


def load_credentials():
    if not CREDENTIALS.exists():
        raise ValueError("Credentials missing. Run this script with configure first.")
    try:
        config = json.loads(CREDENTIALS.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ValueError("Cannot read the local credential file.") from None
    if not isinstance(config, dict):
        raise ValueError("Invalid credential file.")
    key = config.get("api_key")
    if not isinstance(key, str) or not key or any(c.isspace() for c in key):
        raise ValueError("Invalid API Key in the local credential file.")
    validate_base_url(config.get("base_url", ""))
    if config.get("model") != MODEL or config.get("region") != "cn-beijing":
        raise ValueError("This probe requires the selected Beijing model snapshot.")
    return config


def configure():
    print("Bailian setup: Beijing region, qwen3.8-max-0902, test budget RMB 10.")
    print("Paste the API Key below. Input is hidden and will not be printed.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        key = getpass.getpass("API Key (hidden): ").strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("API Key must be non-empty and contain no whitespace.")
    workspace = input("Workspace ID (optional; press Enter if unknown): ").strip()
    if workspace and not re.fullmatch(r"[a-zA-Z0-9-]+", workspace):
        raise ValueError("Invalid Workspace ID. Enter the ID, not a URL.")
    base_url = (
        f"https://{workspace.lower()}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
        if workspace else LEGACY_BASE_URL
    )
    validate_base_url(base_url)
    write_private_json(CREDENTIALS, {
        "api_key": key,
        "base_url": base_url,
        "model": MODEL,
        "region": "cn-beijing",
        "test_budget_rmb": 10,
    })
    print("SAVED. Credentials are local; no API request has been sent.")
    print("Tell Codex: local Key configured. Do not send the Key or this file.")


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def probe():
    config = load_credentials()
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        "reasoning_effort": "none",
        "max_completion_tokens": 16,
        "stream": False,
    }
    request = urllib.request.Request(
        config["base_url"] + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + config["api_key"],
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.build_opener(NoRedirects()).open(request, timeout=60) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        hints = {
            401: "Check the API Key and region.",
            403: "Check model permissions, service activation and account balance.",
            404: "Check the Workspace ID and model availability.",
            429: "Rate or quota limit. No automatic retry was sent.",
        }
        raise ValueError(
            f"API returned HTTP {exc.code}. "
            + hints.get(exc.code, "Check the Bailian console. No automatic retry was sent.")
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ValueError("Network request failed. No automatic retry was sent.") from None
    except ValueError:
        raise ValueError("API returned an invalid JSON response.") from None
    try:
        answer = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("API returned no answer. Check the Bailian console usage.") from None
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("API returned an empty answer. Check the Bailian console usage.")
    usage = result.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    safe_usage = {
        name: value for name in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(value := usage.get(name), int) and value >= 0
    }
    report = {
        "status": "PASS",
        "requested_model": MODEL,
        "elapsed_s": round(time.monotonic() - started, 3),
        "usage": safe_usage,
        "expected_reply": answer.strip() == "OK",
    }
    if "prompt_tokens" in safe_usage and "completion_tokens" in safe_usage:
        report["estimated_cost_rmb"] = round(
            (safe_usage["prompt_tokens"] * 12 + safe_usage["completion_tokens"] * 36)
            / 1_000_000,
            6,
        )
    write_private_json(STATE_DIR / "probe_result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("configure", "status", "probe"))
    args = parser.parse_args()
    try:
        if args.command == "configure":
            configure()
        elif args.command == "status":
            config = load_credentials()
            print(json.dumps({"configured": True, "region": config["region"], "model": MODEL}))
        else:
            probe()
    except getpass.GetPassWarning:
        parser.exit(1, "ERROR: Hidden input unavailable. Run configure in an interactive terminal.\n")
    except (ValueError, EOFError, KeyboardInterrupt) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()