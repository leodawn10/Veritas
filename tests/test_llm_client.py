"""LLM client: caching, cost accounting, tracing, and refusal handling.

A fake SDK client stands in for Anthropic so these run offline and free.
"""

import json
from types import SimpleNamespace

import pytest

from veritas.config import Settings
from veritas.llm.cache import DiskCache, cache_key
from veritas.llm.client import AnthropicLLMClient, LLMRefusal
from veritas.llm.pricing import cost_usd
from veritas.llm.trace import JsonlTracer, summarize


class FakeMessages:
    def __init__(self, response, recorder):
        self._response = response
        self._recorder = recorder

    def create(self, **kwargs):
        self._recorder.append(kwargs)
        return self._response


class FakeSDK:
    """Mimics the two call paths the client uses: beta and non-beta messages."""

    def __init__(self, response):
        self.calls: list[dict] = []
        self.messages = FakeMessages(response, self.calls)
        self.beta = SimpleNamespace(messages=FakeMessages(response, self.calls))


def make_response(text="{}", stop_reason="end_turn", model="claude-opus-5", **usage):
    defaults = {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        model=model,
        stop_details=None,
        usage=SimpleNamespace(**{**defaults, **usage}),
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        cache_dir=tmp_path / "cache",
        trace_path=tmp_path / "trace.jsonl",
        artifacts_dir=tmp_path,
    )


class TestCacheKey:
    def test_key_is_stable_across_dict_ordering(self):
        a = cache_key("m", "p", {"x": 1, "y": 2})
        b = cache_key("m", "p", {"y": 2, "x": 1})
        assert a == b

    def test_key_changes_with_model_prompt_and_params(self):
        base = cache_key("m", "p", {"x": 1})
        assert base != cache_key("m2", "p", {"x": 1})
        assert base != cache_key("m", "p2", {"x": 1})
        assert base != cache_key("m", "p", {"x": 2})

    def test_partial_write_is_treated_as_a_miss(self, tmp_path):
        cache = DiskCache(tmp_path)
        key = "a" * 64
        path = tmp_path / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"text": "truncat')
        assert cache.get(key) is None


class TestCaching:
    def test_second_identical_call_hits_the_cache(self, settings):
        sdk = FakeSDK(make_response(text='{"claims": []}'))
        client = AnthropicLLMClient(settings, sdk_client=sdk)

        first = client.complete("prompt", system="sys", stage="extract")
        second = client.complete("prompt", system="sys", stage="extract")

        assert len(sdk.calls) == 1, "identical request must not re-hit the API"
        assert first.cache_hit is False
        assert second.cache_hit is True
        assert second.text == first.text

    def test_cache_hits_are_not_counted_as_spend(self, settings):
        sdk = FakeSDK(make_response())
        client = AnthropicLLMClient(settings, sdk_client=sdk)
        client.complete("prompt")
        cached = client.complete("prompt")
        assert cached.cost_usd == 0.0
        assert cached.latency_ms == 0.0

    def test_different_prompts_do_not_share_a_cache_entry(self, settings):
        sdk = FakeSDK(make_response())
        client = AnthropicLLMClient(settings, sdk_client=sdk)
        client.complete("prompt one")
        client.complete("prompt two")
        assert len(sdk.calls) == 2

    def test_cache_survives_a_new_client_instance(self, settings):
        sdk = FakeSDK(make_response(text="cached text"))
        AnthropicLLMClient(settings, sdk_client=sdk).complete("prompt")

        fresh_sdk = FakeSDK(make_response(text="SHOULD NOT BE CALLED"))
        response = AnthropicLLMClient(settings, sdk_client=fresh_sdk).complete("prompt")

        assert response.text == "cached text"
        assert fresh_sdk.calls == []


class TestRequestShape:
    def test_system_prompt_is_cache_controlled(self, settings):
        sdk = FakeSDK(make_response())
        AnthropicLLMClient(settings, sdk_client=sdk).complete("p", system="shared system")
        system_blocks = sdk.calls[0]["system"]
        assert system_blocks[0]["cache_control"] == {"type": "ephemeral"}

    def test_json_schema_is_passed_as_structured_output(self, settings):
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        sdk = FakeSDK(make_response())
        AnthropicLLMClient(settings, sdk_client=sdk).complete("p", json_schema=schema)
        output_config = sdk.calls[0]["output_config"]
        assert output_config["format"] == {"type": "json_schema", "schema": schema}
        assert output_config["effort"] == settings.llm_effort

    def test_fallback_opt_in_uses_the_beta_path(self, settings):
        sdk = FakeSDK(make_response())
        AnthropicLLMClient(settings, sdk_client=sdk).complete("p")
        assert sdk.calls[0]["fallbacks"] == "default"
        assert sdk.calls[0]["betas"] == ["server-side-fallback-2026-07-01"]

    def test_fallback_can_be_disabled(self, settings):
        sdk = FakeSDK(make_response())
        disabled = settings.model_copy(update={"llm_fallback_enabled": False})
        AnthropicLLMClient(disabled, sdk_client=sdk).complete("p")
        assert "fallbacks" not in sdk.calls[0]


class TestRefusal:
    def test_refusal_raises_rather_than_returning_empty_text(self, settings):
        # Reading content[0] on a refusal is the classic silent failure here:
        # an empty extraction that looks like "this document had no claims".
        refused = make_response(stop_reason="refusal")
        refused.content = []
        refused.stop_details = SimpleNamespace(category="cyber", explanation="declined")
        client = AnthropicLLMClient(settings, sdk_client=FakeSDK(refused))

        with pytest.raises(LLMRefusal) as excinfo:
            client.complete("p", stage="extract")
        assert excinfo.value.category == "cyber"

    def test_refusal_is_traced(self, settings):
        refused = make_response(stop_reason="refusal")
        refused.stop_details = SimpleNamespace(category="bio", explanation=None)
        client = AnthropicLLMClient(settings, sdk_client=FakeSDK(refused))
        with pytest.raises(LLMRefusal):
            client.complete("p")
        rows = [json.loads(line) for line in settings.trace_path.read_text().splitlines()]
        assert rows[0]["error"] == "refusal"


class TestCostAndTrace:
    def test_cost_matches_published_rates(self):
        # 1M input + 1M output on Opus 5 at $5 / $25.
        assert cost_usd("claude-opus-5", input_tokens=1_000_000, output_tokens=0) == 5.0
        assert cost_usd("claude-opus-5", input_tokens=0, output_tokens=1_000_000) == 25.0

    def test_cache_reads_are_cheaper_than_fresh_input(self):
        fresh = cost_usd("claude-opus-5", input_tokens=1_000_000, output_tokens=0)
        cached = cost_usd(
            "claude-opus-5", input_tokens=0, output_tokens=0, cache_read_tokens=1_000_000
        )
        assert cached == pytest.approx(fresh * 0.1)

    def test_unknown_model_returns_none_not_zero(self):
        assert cost_usd("some-future-model", input_tokens=100, output_tokens=100) is None

    def test_every_call_is_traced(self, settings):
        sdk = FakeSDK(make_response())
        client = AnthropicLLMClient(settings, sdk_client=sdk)
        client.complete("a", stage="extract")
        client.complete("b", stage="canonicalize")
        client.complete("a", stage="extract")  # cache hit, still traced

        summary = summarize(settings.trace_path)
        assert summary["calls"] == 3
        assert summary["cache_hits"] == 1
        assert summary["total_cost_usd"] > 0

    def test_trace_records_stage_and_tokens(self, settings):
        sdk = FakeSDK(make_response(input_tokens=500, output_tokens=50))
        AnthropicLLMClient(settings, sdk_client=sdk).complete("p", stage="extract")
        row = json.loads(settings.trace_path.read_text().splitlines()[0])
        assert row["stage"] == "extract"
        assert row["input_tokens"] == 500
        assert row["output_tokens"] == 50
        assert row["cache_hit"] is False


class TestTracerDurability:
    def test_summarize_handles_a_missing_trace(self, tmp_path):
        assert summarize(tmp_path / "nope.jsonl")["calls"] == 0

    def test_tracer_appends_rather_than_truncating(self, tmp_path):
        tracer = JsonlTracer(tmp_path / "t.jsonl")
        from veritas.llm.trace import TraceRecord

        for i in range(3):
            tracer.record(
                TraceRecord(
                    ts=JsonlTracer.now(),
                    stage=f"s{i}",
                    model="m",
                    prompt_sha="x",
                    cache_hit=False,
                    input_tokens=1,
                    output_tokens=1,
                    cache_creation_tokens=0,
                    cache_read_tokens=0,
                    latency_ms=1.0,
                    cost_usd=0.0,
                    stop_reason="end_turn",
                )
            )
        assert len((tmp_path / "t.jsonl").read_text().strip().splitlines()) == 3
