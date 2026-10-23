"""Anthropic Messages API client.

A separate adapter rather than a base-url swap, because the wire format differs
in ways that matter to this study:

  * the system prompt is a TOP-LEVEL field, not a message with role="system"
  * content arrives as a list of typed blocks, so text must be gathered rather
    than read from a single string
  * usage is reported as input_tokens/output_tokens
  * `stop_reason` uses "max_tokens" where OpenAI says "length" -- and we must
    detect truncation identically across providers, since a truncated response
    is not a considered answer and would otherwise silently bias later turns
  * there is no seed parameter; determinism rests on temperature alone, which
    is recorded honestly in the manifest rather than papered over
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .model import Completion, Message, ModelClient

_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}

#: Pinned per the provider's versioning header. Recorded in the manifest: the
#: same model id under a different API version is not necessarily the same
#: behaviour, and a replication needs both.
API_VERSION = "2023-06-01"


class ApiError(RuntimeError):
    pass


@dataclass
class AnthropicModel(ModelClient):
    name: str
    model_id: str
    base_url: str = "https://api.anthropic.com/v1"
    api_key_env: str = "ANTHROPIC_API_KEY"
    temperature: float | None = 0.0
    timeout_s: float = 180.0
    max_retries: int = 5

    def _key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ApiError(f"{self.name}: environment variable {self.api_key_env} is not set")
        return key

    def describe(self) -> dict:
        return {
            "name": self.name,
            "class": type(self).__name__,
            "model_id": self.model_id,
            "base_url": self.base_url,
            "api_version": API_VERSION,
            "temperature": self.temperature,
            # Stated explicitly: this provider offers no seed, so runs are not
            # bit-reproducible even at temperature 0. The variance substudy
            # quantifies what that costs.
            "seed": None,
        }

    def complete(self, messages: list[Message], *, max_tokens: int) -> Completion:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        payload: dict = {"model": self.model_id, "max_tokens": max_tokens, "messages": turns}
        if system:
            payload["system"] = system
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self._key(),
                "anthropic-version": API_VERSION,
                "Content-Type": "application/json",
            },
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    completion = self._to_completion(json.loads(resp.read().decode("utf-8")))
                # See the note in openai_client: an empty body with a normal
                # stop reason is a transport anomaly, not an answer, and must be
                # retried rather than recorded as a turn where nothing was said.
                if not completion.text.strip() and not completion.truncated:
                    last_error = ApiError(
                        f"{self.name}: empty content with stop_reason="
                        f"{completion.finish_reason!r} (attempt {attempt + 1})"
                    )
                    if attempt < self.max_retries - 1:
                        time.sleep(min(2**attempt, 30) * (0.5 + random.random()))
                        continue
                    raise last_error
                return completion
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                if exc.code not in _RETRY_STATUS:
                    raise ApiError(f"{self.name}: HTTP {exc.code}: {detail}") from exc
                last_error = ApiError(f"{self.name}: HTTP {exc.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = ApiError(f"{self.name}: {type(exc).__name__}: {exc}")

            if attempt < self.max_retries - 1:
                time.sleep(min(2**attempt, 30) * (0.5 + random.random()))

        raise last_error or ApiError(f"{self.name}: exhausted retries")

    @staticmethod
    def _to_completion(data: dict) -> Completion:
        # Content is a list of typed blocks; only text blocks carry the program.
        text = "".join(
            b.get("text", "") for b in (data.get("content") or []) if b.get("type") == "text"
        )
        usage = data.get("usage") or {}
        stop = data.get("stop_reason") or "stop"
        return Completion(
            text=text,
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
            # Normalised so truncation detection is provider-independent.
            finish_reason="length" if stop == "max_tokens" else stop,
            raw={"usage": usage, "model": data.get("model"), "stop_reason": stop},
        )
