"""Optional budgeted Bailian generation for the query server."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from scripts import bailian_api as api

_LOCK = threading.Lock()
IDLE_TIMEOUT_S = 90      # maximum silence between streamed chunks
TOTAL_TIMEOUT_S = 420    # hard cap for one streamed answer
RETRY_PAUSES_S = (5, 20)  # pauses before the 2nd and 3rd attempt


class _Transient(Exception):
    """A failure that is safe and useful to retry (transport error, 429, 5xx)."""


AUTHORIZED_LIMIT_MICRO_RMB = 60_000_000
from raganything.answer_rules import ANSWER_RULES

# Kept as a module attribute: the evaluator reads and temporarily replaces it.
SYSTEM = ANSWER_RULES


def text_and_images(messages):
    text_bytes = 0
    images = 0
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            text_bytes += len(content.encode("utf-8"))
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    images += 1
                elif part.get("type") == "text":
                    text_bytes += len(part.get("text", "").encode("utf-8"))
    return text_bytes, images


class CloudGeneration:
    def __init__(self, state_dir=None, credentials_loader=None, opener=None, output_cap=None):
        self.state_dir = Path(state_dir) if state_dir else api.STATE_DIR
        self.credentials_loader = credentials_loader or api.load_credentials
        self.opener = opener or urllib.request.build_opener(api.NoRedirects())
        if output_cap is None:
            try:
                output_cap = int(os.getenv("QUERY_CLOUD_OUTPUT_TOKENS", "6144"))
            except ValueError:
                raise ValueError("Invalid cloud output token cap.") from None
        if isinstance(output_cap, bool) or not isinstance(output_cap, int) or not 0 < output_cap <= 6144:
            raise ValueError("Cloud output token cap must be between 1 and 6144.")
        self.output_cap = output_cap
        self.budget_path = self.state_dir / "shared_budget.json"
        self.records_dir = Path(os.getenv(
            "QUERY_CLOUD_RECORD_DIR", str(self.state_dir / "calibration_20261004/cloud_calls")
        ))
        self.last_record = None

    def _budget(self):
        if self.budget_path.exists():
            ledger = json.loads(self.budget_path.read_text())
        else:
            prior_path = self.state_dir / "diagnostic_20261004/budget.json"
            prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
            ledger = {
                "limit_micro_rmb": AUTHORIZED_LIMIT_MICRO_RMB,
                "prior_spend_micro_rmb": prior.get("charged_or_reserved_micro_rmb", 0),
                "charged_or_reserved_micro_rmb": prior.get("charged_or_reserved_micro_rmb", 0),
                "events": [],
            }
        limit = ledger.get("limit_micro_rmb")
        if not isinstance(limit, int) or not 0 < limit <= AUTHORIZED_LIMIT_MICRO_RMB:
            raise ValueError("Cloud ledger exceeds the authorized RMB 60 cumulative budget.")
        return ledger

    def _stream(self, config, payload):
        """One streamed request. Returns (answer, finish_reason, usage, model).

        Streaming keeps bytes flowing while the model generates, so an idle
        connection is not silently dropped by intermediaries, and the socket
        timeout bounds silence between chunks instead of the whole answer.
        """
        request = urllib.request.Request(
            config["base_url"] + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + config["api_key"],
                     "Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST",
        )
        parts, finish, usage, model = [], None, None, None
        deadline = time.monotonic() + TOTAL_TIMEOUT_S
        with self.opener.open(request, timeout=IDLE_TIMEOUT_S) as response:
            headers = getattr(response, "headers", None)
            content_type = str(headers.get("Content-Type", "")) if headers is not None else ""
            if "text/event-stream" not in content_type:
                result = json.load(response)  # provider ignored streaming
                choice = result["choices"][0]
                return choice["message"]["content"], choice.get("finish_reason"), result.get("usage") or {}, result.get("model")
            for raw in response:
                if time.monotonic() > deadline:
                    raise TimeoutError("Cloud stream exceeded the total time limit.")
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                model = chunk.get("model") or model
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if isinstance(delta.get("content"), str):
                        parts.append(delta["content"])
                    finish = choice.get("finish_reason") or finish
        return "".join(parts), finish, usage or {}, model

    def _attempt(self, config, messages, text_bytes, images, reserved):
        """Reserve budget, send one request and settle it. Raises _Transient for retryable failures."""
        ledger = self._budget()
        if ledger["charged_or_reserved_micro_rmb"] + reserved > ledger["limit_micro_rmb"]:
            raise ValueError("Cloud budget cap reached before request; no request sent.")
        event_id = f"call_{len(ledger['events']) + 1:04d}"
        event = {"id": event_id, "state": "pending", "reserved_micro_rmb": reserved}
        ledger["events"].append(event)
        ledger["charged_or_reserved_micro_rmb"] += reserved
        api.write_private_json(self.budget_path, ledger)
        payload = {
            "model": api.MODEL, "messages": messages,
            "reasoning_effort": "low",
            "max_completion_tokens": self.output_cap, "stream": True,
            "stream_options": {"include_usage": True},
            "vl_high_resolution_images": False,
        }
        started = time.monotonic()
        try:
            answer, finish, usage, model = self._stream(config, payload)
            if not all(isinstance(usage.get(field), int) and usage[field] >= 0
                       for field in ("prompt_tokens", "completion_tokens")):
                raise ValueError("Cloud response did not include valid usage.")
            actual = usage["prompt_tokens"] * 12 + usage["completion_tokens"] * 36
            ledger["charged_or_reserved_micro_rmb"] += actual - reserved
            event.update(state="completed", estimated_cost_micro_rmb=actual)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Cloud model returned an empty answer.")
            record = {
                "id": event_id, "model": model,
                "message_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
                "image_count": images, "text_bytes": text_bytes, "output_token_cap": self.output_cap,
                "usage": {key: usage[key] for key in
                          ("prompt_tokens", "completion_tokens", "total_tokens")
                          if isinstance(usage.get(key), int)},
                "elapsed_s": round(time.monotonic() - started, 3),
                "finish_reason": finish, "estimated_cost_rmb": actual / 1_000_000,
                "answer": answer.replace(config["api_key"], "[REDACTED]"),
            }
            self.last_record = record
            api.write_private_json(self.records_dir / f"{event_id}.json", record)
            if finish == "length":
                raise ValueError("Cloud answer was truncated; do not treat it as correct.")
            return record["answer"]
        except urllib.error.HTTPError as exc:
            safe_detail = ""
            try:
                body = json.loads(exc.read(8192))
                detail = body.get("error", body) if isinstance(body, dict) else {}
                if isinstance(detail, dict):
                    safe_detail = str(detail.get("message", "")).replace(config["api_key"], "[REDACTED]")[:512]
                    event["provider_error_code"] = str(detail.get("code", ""))[:80]
                    event["provider_error_message"] = safe_detail
            except (ValueError, TypeError, OSError):
                pass
            if exc.code == 429 or exc.code >= 500:
                # Rejected before generation: nothing was produced or billed.
                event["state"] = "rejected_not_billed"
                ledger["charged_or_reserved_micro_rmb"] -= reserved
                raise _Transient(f"Cloud HTTP {exc.code}. {safe_detail}") from None
            event["state"] = "error_cost_unknown"
            raise ValueError(f"Cloud HTTP {exc.code}; no automatic retry. {safe_detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            event["state"] = "error_cost_unknown"
            event["transport_error"] = (type(exc).__name__ + ": " + str(exc))[:200]
            event["elapsed_s"] = round(time.monotonic() - started, 3)
            raise _Transient("Cloud request failed: " + event["transport_error"]) from None
        except _Transient:
            raise
        except (ValueError, TypeError, KeyError, IndexError):
            if event["state"] == "pending":
                event["state"] = "error_cost_unknown"
            raise ValueError("Invalid or incomplete cloud response; no automatic retry.") from None
        finally:
            api.write_private_json(self.budget_path, ledger)

    def complete(self, messages):
        config = self.credentials_loader()
        api.validate_base_url(config["base_url"])
        if config["model"] != api.MODEL:
            raise ValueError("Unexpected cloud model snapshot.")
        messages = [dict(message) for message in messages]
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = SYSTEM + "\n\n" + str(messages[0]["content"])
        else:
            messages.insert(0, {"role": "system", "content": SYSTEM})
        for message in messages:
            if isinstance(message.get("content"), list):
                message["content"] = [
                    {**part, "max_pixels": 2621440} if part.get("type") == "image_url" else dict(part)
                    for part in message["content"]
                ]
        text_bytes, images = text_and_images(messages)
        # Qwen3.8 uses 32x32 pixels per image token. Explicitly bounding
        # pixels gives <=2560 image tokens; allow 512 more for image overhead.
        reserved = ((text_bytes + 1024 + images * 3072) * 12
                    + (self.output_cap + 10) * 36)
        with _LOCK:
            for attempt, pause in enumerate(RETRY_PAUSES_S + (None,)):
                try:
                    return self._attempt(config, messages, text_bytes, images, reserved)
                except _Transient as error:
                    if pause is None:
                        raise ValueError(f"{error} (after {attempt + 1} attempts)") from None
                    time.sleep(pause)

    async def __call__(self, prompt, system_prompt=None, history_messages=None,
                       image_data=None, messages=None, **kwargs):
        if messages is None:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": str(system_prompt)})
            messages.extend(history_messages or [])
            content = str(prompt)
            if image_data:
                content = [
                    {"type": "text", "text": content},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + image_data
                    }},
                ]
            messages.append({"role": "user", "content": content})
        draft = await asyncio.to_thread(self.complete, messages)
        verify = os.getenv("QUERY_CLOUD_VERIFY_VISUAL", "false").lower() in (
            "1", "true", "yes", "on"
        )
        if verify and text_and_images(messages)[1]:
            review_messages = [dict(message) for message in messages]
            review_messages.extend([
                {"role": "assistant", "content": draft},
                {"role": "user", "content": (
                    "Check the draft against the original source images and raw text above. "
                    "The draft is not evidence. For procedures, check prerequisite control settings "
                    "and activation actions as well as the final requested values. Check each "
                    "verbatim focused control instruction against the draft; keep activation and "
                    "conditional settings rather than only describing what happens during use. Preserve the "
                    "author's comparison qualifiers and verify that each feature belongs to the "
                    "exact named subject. Verify every requested component, activity, "
                    "condition, named view, row, series and value, including other relevant "
                    "pictures and panels. If the draft lists fewer items than the matched source "
                    "cell, row or list contains, restore the omitted items in source order. "
                    "Correct omitted items and misread labels or numbers "
                    "only when supported by the original evidence. For charts requesting "
                    "variations, give the available numerical values by series, not just a "
                    "qualitative pattern. For pictured tasks, inspect the relevant photos "
                    "individually and include each distinct requested activity. Preserve "
                    "source qualifiers and actual column names. In a tree or ontology, "
                    "trace the full requested branch and its nested or linked groups; do "
                    "not stop at the first matching or boxed list. Recheck whether the "
                    "question names a broader framework than the matched subtype and "
                    "include relevant sibling branches at their actual hierarchy levels. "
                    "For indented trees, reread from the selected root to its actual "
                    "dedent, including all child rows after highlighted rectangles. "
                    "Follow indentation rather than treating a box as a subtree boundary. "
                    "Do not invent details or "
                    "change categories to satisfy an assumption in the question. Return only "
                    "the complete final answer to the original question, with source citations."
                )},
            ])
            return await asyncio.to_thread(self.complete, review_messages)
        return draft
