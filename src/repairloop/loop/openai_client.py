"""OpenAI-compatible chat client.

Plain HTTP against the /chat/completions shape rather than a vendor SDK. That
shape is implemented by OpenAI and by most hosts serving open-weight models, so
one client covers the frontier, mid-tier and open-weight arms of the design
with only a base URL and model id changing -- and the artifact gains no SDK
version to drift.

Everything the run manifest needs for reproducibility (endpoint, model id,
sampling settings, and the provider's own reported usage) is captured per call.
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

#: Retried: transient server and rate-limit conditions. A 400-class response
#: other than 429 is a request defect and is raised immediately -- retrying it
#: would burn budget re-sending something that cannot succeed.
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}

#: Extra attempts granted specifically to rate limits, beyond the normal
#: budget, and the ceiling on a single wait. A shared upstream pool can throttle
#: for several minutes; giving up in 30 seconds turns a pause into a failure.
_MAX_RATE_LIMIT_RETRIES = 8
_MAX_BACKOFF_S = 480.0


class ApiError(RuntimeError):
    pass


def _parameter_hint(detail: str) -> str:
    """Turn a sampling-parameter rejection into actionable advice.

    Newer frontier models increasingly reject `temperature`/`top_p`/`seed`
    outright, returning 400 on any non-default value, and reasoning models have
    done so for a while. Without this hint the failure reads as a generic bad
    request, and the natural (wrong) reaction is to retry or to blame the key.

    The correct fix is to set the parameter to None in the model config, which
    omits it from the payload. Doing so is a REPORTABLE fact, not a silent
    workaround: decoding control then differs across arms, which is an
    internal-validity threat the paper must state per model rather than
    claiming "temperature=0 everywhere".
    """
    low = detail.lower()
    for param in ("temperature", "top_p", "seed"):
        if param in low and ("unsupported" in low or "not supported" in low
                             or "does not support" in low or "unrecognized" in low):
            return (
                f"\n  HINT: this model rejects '{param}'. Set \"{param}\": null in the "
                f"model config to omit it, and record the asymmetry in decoding "
                f"control across models as a threat to validity."
            )
    return ""


@dataclass
class OpenAICompatibleModel(ModelClient):
    """One configured model endpoint.

    Args:
        name: identifier used in records and the manifest.
        model_id: provider's model name.
        base_url: API root, e.g. https://api.openai.com/v1
        api_key_env: environment variable holding the key. The key itself is
            never stored on the instance or written to any record.
        temperature: None omits the parameter entirely, for models that reject
            it. Which models did so is reported in the paper's threats section.
    """

    name: str
    model_id: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = 0.0
    seed: int | None = 0
    timeout_s: float = 180.0
    max_retries: int = 5
    #: Gateway routing control (OpenRouter). Left unset for a direct vendor API.
    #:
    #: A gateway may serve the same model slug from several backends at
    #: different quantizations and pick between them per request. That silently
    #: changes the model mid-experiment: two trajectories nominally from the
    #: "same" model could come from an fp16 and an fp8 deployment. Pinning one
    #: provider with fallbacks disabled makes the run fail loudly instead, which
    #: is the behaviour a reproducible study needs.
    provider_order: tuple[str, ...] | None = None
    allow_fallbacks: bool = False
    require_quantization: str | None = None

    def _key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ApiError(f"{self.name}: environment variable {self.api_key_env} is not set")
        return key

    def describe(self) -> dict:
        """Provenance for the run manifest. Never includes the key."""
        return {
            "name": self.name,
            "class": type(self).__name__,
            "model_id": self.model_id,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "seed": self.seed,
            "provider_order": list(self.provider_order) if self.provider_order else None,
            "allow_fallbacks": self.allow_fallbacks,
            "require_quantization": self.require_quantization,
        }

    def complete(self, messages: list[Message], *, max_tokens: int) -> Completion:
        payload: dict = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_completion_tokens": max_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.seed is not None:
            payload["seed"] = self.seed
        if self.provider_order or self.require_quantization:
            routing: dict = {"allow_fallbacks": self.allow_fallbacks}
            if self.provider_order:
                routing["order"] = list(self.provider_order)
            if self.require_quantization:
                routing["quantizations"] = [self.require_quantization]
            payload["provider"] = routing

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._key()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        last_error: Exception | None = None
        retry_after: float | None = None
        #: A rate limit is a "wait longer" signal, not a broken request, and it
        #: gets its own budget. The shared 5-attempt budget with backoff capped
        #: at 30s spent itself in about half a minute against an upstream limit
        #: measured in minutes -- so a transient throttle looked identical to a
        #: permanent failure and killed a 30-hour run 210 trajectories in.
        rate_limited = 0
        attempt = 0
        while attempt < self.max_retries + rate_limited:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                completion = self._to_completion(data)
                # An empty body with a normal stop reason is a transport-level
                # anomaly, not an answer. Measured on a 200-call gate: 13-14%
                # of calls to some hosted endpoints came back with empty
                # content, and every one of a sampled 8 succeeded on a plain
                # retry. Accepting them would have recorded phantom "the model
                # produced nothing" turns -- and, worse, nearly disqualified a
                # model for a defect in this client.
                if not completion.text.strip() and not completion.truncated:
                    last_error = ApiError(
                        f"{self.name}: empty content with finish_reason="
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
                    raise ApiError(
                        f"{self.name}: HTTP {exc.code}: {detail}{_parameter_hint(detail)}"
                    ) from exc
                last_error = ApiError(f"{self.name}: HTTP {exc.code}: {detail}")
                if exc.code == 429 and rate_limited < _MAX_RATE_LIMIT_RETRIES:
                    rate_limited += 1
                    # The provider's own Retry-After wins over any guess.
                    hdr = None
                    try:
                        hdr = exc.headers.get("Retry-After")
                    except Exception:
                        pass
                    retry_after = float(hdr) if hdr and str(hdr).isdigit() else None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = ApiError(f"{self.name}: {type(exc).__name__}: {exc}")

            attempt += 1
            if attempt < self.max_retries + rate_limited:
                # Exponential backoff with jitter: synchronised retries from
                # parallel workers would re-trigger the same rate limit.
                if retry_after is not None:
                    delay = retry_after * (1.0 + random.random() * 0.25)
                    retry_after = None
                elif rate_limited:
                    # Throttles clear on the provider's schedule, not ours, so
                    # back off in minutes rather than seconds.
                    delay = min(30 * 2**(rate_limited - 1), _MAX_BACKOFF_S)
                    delay *= 0.5 + random.random()
                else:
                    delay = min(2**attempt, 30) * (0.5 + random.random())
                time.sleep(delay)

        raise last_error or ApiError(f"{self.name}: exhausted retries")

    @staticmethod
    def _to_completion(data: dict) -> Completion:
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return Completion(
            text=(choice.get("message") or {}).get("content") or "",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason") or "stop",
            # OpenRouter reports the backend it routed to; the OpenAI API does
            # not send this field, so it is simply empty there.
            served_by=str(data.get("provider") or ""),
            served_model=str(data.get("model") or ""),
            # Usage is kept verbatim: cost-per-point in RQ4 is computed from the
            # provider's own accounting, not from our estimate of it.
            raw={"usage": usage, "model": data.get("model")},
        )
