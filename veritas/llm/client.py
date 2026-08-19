"""The single seam between VERITAS and any LLM.

Everything that talks to a model goes through `LLMClient.complete`. Extraction,
canonicalization, and (in Phase 2) relation classification all share this one
interface, so caching, cost accounting, and refusal handling are implemented
once instead of three times.

Every call is disk-cached on `sha256(model + prompt + params)` and written to a
JSONL trace with tokens, latency, and cost.
"""

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

from veritas.config import Settings
from veritas.llm.cache import DiskCache, cache_key
from veritas.llm.pricing import cost_usd
from veritas.llm.trace import JsonlTracer, TraceRecord

# Beta flag for the scalar `fallbacks: "default"` form, which routes a refusal
# to Anthropic's recommended substitute by refusal category. The array form uses
# a different (earlier) header; pairing either header with the other form 400s.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMRefusal(RuntimeError):
    """The model declined the request (`stop_reason == "refusal"`)."""

    def __init__(self, category: str | None, explanation: str | None) -> None:
        self.category = category
        self.explanation = explanation
        super().__init__(f"model refused (category={category!r}): {explanation}")


@dataclass(frozen=True)
class LLMResponse:
    """One completion, plus the accounting needed to report cost and latency."""

    text: str
    model: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int
    cache_read_tokens: int
    latency_ms: float
    cost_usd: float | None
    cache_hit: bool
    prompt_sha: str

    def json(self) -> Any:
        """Parse the response text as JSON. Raises `json.JSONDecodeError` on malformed output."""
        return json.loads(self.text)


class LLMClient(Protocol):
    """The only LLM surface the rest of the codebase may depend on."""

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        stage: str = "unspecified",
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> LLMResponse:
        """Run one completion, using the disk cache when the request is identical."""
        ...


class AnthropicLLMClient:
    """`LLMClient` backed by the Anthropic Messages API.

    The SDK client is injected rather than constructed here so tests can pass a
    fake without patching module globals.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        sdk_client: Any | None = None,
        cache: DiskCache | None = None,
        tracer: JsonlTracer | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache if cache is not None else DiskCache(settings.cache_dir)
        self.tracer = tracer if tracer is not None else JsonlTracer(settings.trace_path)
        self._sdk_client = sdk_client

    @property
    def sdk_client(self) -> Any:
        if self._sdk_client is None:
            import anthropic  # imported lazily so `veritas --help` needs no API key

            self._sdk_client = anthropic.Anthropic()
        return self._sdk_client

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        stage: str = "unspecified",
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> LLMResponse:
        model = self.settings.llm_model
        params: dict[str, Any] = {
            "system": system,
            "max_tokens": max_tokens or self.settings.llm_max_tokens,
            "effort": effort or self.settings.llm_effort,
            "json_schema": json_schema,
            # Fallback routing can change which model answers, so it is part of
            # the cache identity.
            "fallbacks": self.settings.llm_fallback_enabled,
        }
        key = cache_key(model, prompt, params)

        cached = self.cache.get(key)
        if cached is not None:
            response = self._response_from_cache(cached, key)
            self._trace(stage, response)
            return response

        response = self._call_api(prompt, model, params, key)
        self.cache.put(key, self._cache_payload(response))
        self._trace(stage, response)
        return response

    # -- internals ----------------------------------------------------------

    def _call_api(
        self, prompt: str, model: str, params: dict[str, Any], key: str
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": params["max_tokens"],
            "messages": [{"role": "user", "content": prompt}],
        }

        if params["system"]:
            # Cache the system prompt: it is byte-identical across every document
            # in an extraction run, so this is the whole prefix on most calls.
            request["system"] = [
                {
                    "type": "text",
                    "text": params["system"],
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        output_config: dict[str, Any] = {"effort": params["effort"]}
        if params["json_schema"] is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": params["json_schema"],
            }
        request["output_config"] = output_config

        started = time.perf_counter()
        if params["fallbacks"]:
            raw = self.sdk_client.beta.messages.create(
                **request, betas=[_FALLBACK_BETA], fallbacks="default"
            )
        else:
            raw = self.sdk_client.messages.create(**request)
        latency_ms = (time.perf_counter() - started) * 1000

        stop_reason = getattr(raw, "stop_reason", None)
        usage = getattr(raw, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        cache_creation = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        served_by = getattr(raw, "model", model)

        if stop_reason == "refusal":
            details = getattr(raw, "stop_details", None)
            self.tracer.record(
                TraceRecord(
                    ts=JsonlTracer.now(),
                    stage="refusal",
                    model=model,
                    prompt_sha=key,
                    cache_hit=False,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_creation_tokens=cache_creation,
                    cache_read_tokens=cache_read,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd(
                        served_by,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cache_creation_tokens=cache_creation,
                        cache_read_tokens=cache_read,
                    ),
                    stop_reason=stop_reason,
                    served_by_model=served_by,
                    error="refusal",
                )
            )
            raise LLMRefusal(
                getattr(details, "category", None), getattr(details, "explanation", None)
            )

        text = "".join(
            block.text
            for block in getattr(raw, "content", [])
            if getattr(block, "type", "") == "text"
        )

        return LLMResponse(
            text=text,
            model=served_by,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_tokens=cache_creation,
            cache_read_tokens=cache_read,
            latency_ms=latency_ms,
            cost_usd=cost_usd(
                served_by,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_creation_tokens=cache_creation,
                cache_read_tokens=cache_read,
            ),
            cache_hit=False,
            prompt_sha=key,
        )

    @staticmethod
    def _cache_payload(response: LLMResponse) -> dict[str, Any]:
        return {
            "text": response.text,
            "model": response.model,
            "stop_reason": response.stop_reason,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "cache_creation_tokens": response.cache_creation_tokens,
            "cache_read_tokens": response.cache_read_tokens,
        }

    @staticmethod
    def _response_from_cache(payload: dict[str, Any], key: str) -> LLMResponse:
        # A cache hit costs nothing and takes no measurable time; recording the
        # original call's numbers here would double-count the run's spend.
        return LLMResponse(
            text=payload["text"],
            model=payload["model"],
            stop_reason=payload.get("stop_reason"),
            input_tokens=payload.get("input_tokens", 0),
            output_tokens=payload.get("output_tokens", 0),
            cache_creation_tokens=payload.get("cache_creation_tokens", 0),
            cache_read_tokens=payload.get("cache_read_tokens", 0),
            latency_ms=0.0,
            cost_usd=0.0,
            cache_hit=True,
            prompt_sha=key,
        )

    def _trace(self, stage: str, response: LLMResponse) -> None:
        self.tracer.record(
            TraceRecord(
                ts=JsonlTracer.now(),
                stage=stage,
                model=response.model,
                prompt_sha=response.prompt_sha,
                cache_hit=response.cache_hit,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cache_creation_tokens=response.cache_creation_tokens,
                cache_read_tokens=response.cache_read_tokens,
                latency_ms=response.latency_ms,
                cost_usd=response.cost_usd,
                stop_reason=response.stop_reason,
                served_by_model=response.model,
            )
        )


__all__ = ["AnthropicLLMClient", "LLMClient", "LLMRefusal", "LLMResponse"]
