"""Rule B: pinned OpenRouter calls wait out transient capacity errors (20-minute budget).

Black-box: every test goes through ``call_llm`` with an OpenAI SDK client wired to an
``httpx.MockTransport`` that plays a scripted sequence of HTTP replies. ``time.sleep`` and
``random.uniform`` in ``src.utils`` are patched, so the tests are instant and the waits
can be asserted. Error bodies copy the shapes recorded on 2026-12-11 in
docs/research/sonnet45_bedrock_route_20261211/responses.jsonl (402 in-flight hold) and
data/analysis/gpt5nano_route_replay_20261211/responses.jsonl (502 high demand, Azure).
"""

from email.utils import formatdate

import httpx
import pytest
from openai import OpenAI

import src.utils
from src.llm_settings import resolve_request_plan
from src.utils import DIRECT_MODEL_ALIASES, LLMClient, LLMRequestError, call_llm, create_llm_client

BUDGET_S = 1200
JITTER = 0.5
SONNET45 = "anthropic/claude-sonnet-4.5"
NANO = "openai/gpt-5-nano"


# --- plans ---------------------------------------------------------------------------

def _settings(provider, reasoning, cap, upstream=None):
    block = {"provider": provider, "reasoning": reasoning, "temperature": "default", "max_output_tokens": cap}
    if upstream is not None:
        block["upstream"] = upstream
    return block


def bedrock_plan():
    return resolve_request_plan(SONNET45, _settings("openrouter", {"reasoning": {"max_tokens": 8192}}, 64000, "amazon-bedrock"), DIRECT_MODEL_ALIASES)


def azure_plan():
    return resolve_request_plan(NANO, _settings("openrouter", {"reasoning": {"enabled": False}}, 128, "azure"), DIRECT_MODEL_ALIASES)


def direct_openai_plan():
    return resolve_request_plan(NANO, _settings("direct", {"reasoning_effort": "low"}, 128), DIRECT_MODEL_ALIASES)


# --- scripted replies ----------------------------------------------------------------

def ok(model=SONNET45, host="Amazon Bedrock"):
    body = {
        "id": "test-response", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"send": 3}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }
    if host is not None:
        body["provider"] = host
    return (200, body, {})


def in_flight_402(retry_after="120"):
    # Recorded 2026-12-11 on the Sonnet 4.5 Bedrock replay.
    body = {"error": {
        "message": "This request would exceed your available credits given your current in-flight requests. "
                   "Retry after in-flight requests settle, or add credits.",
        "code": 402,
        "metadata": {"reason": "in_flight_budget_exhausted", "limit_source": "openrouter_in_flight"},
    }}
    return (402, body, {"retry-after": retry_after} if retry_after is not None else {})


def out_of_credit_402():
    body = {"error": {"message": "Insufficient credits. Add more using https://openrouter.ai/settings/credits", "code": 402}}
    return (402, body, {})


def high_demand_502():
    # Recorded 2026-12-11 on the GPT-5 Nano Azure replay.
    body = {"error": {
        "message": "The system is currently experiencing high demand and cannot process your request. Your request "
                   "exceeds the maximum usage size allowed during peak load. For improved capacity reliability, "
                   "consider switching to Provisioned Throughput.",
        "code": 502,
        "metadata": {"provider_name": "Azure"},
    }}
    return (502, body, {})


def status(code, message="upstream error"):
    return (code, {"error": {"message": message, "code": code}}, {})


def scripted_client(plan, script, provider=None):
    """Client whose HTTP replies come from ``script`` in order; an exception item is raised."""
    requests = []

    def transport(request):
        requests.append(request)
        item = script[min(len(requests), len(script)) - 1]
        if isinstance(item, Exception):
            raise item
        code, body, headers = item
        return httpx.Response(code, json=body, headers=headers)

    base_url = plan.as_dict()["endpoint"] if plan is not None else "https://openrouter.ai/api/v1"
    native = OpenAI(api_key="test-key", base_url=base_url, max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(transport)))
    client = LLMClient(provider or (plan.provider if plan is not None else "openrouter"), native)
    client.request_plan = plan
    return client, requests


class RunawayRetry(BaseException):
    """Escapes every ``except Exception`` so a budget that never ends fails the test, not hangs it."""


@pytest.fixture
def waits(monkeypatch):
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) > 2000 or sum(slept) > 10 * BUDGET_S:
            raise RunawayRetry(f"{len(slept)} waits, {sum(slept):.0f}s: the budget must count the waits")

    monkeypatch.setattr("src.utils.time.sleep", sleep)
    monkeypatch.setattr("src.utils.random.uniform", lambda a, b: JITTER)
    return slept


def backoff(k):
    """Spec wait for the k-th transient retry (k from 0) without Retry-After."""
    return min(60, 5 * 2 ** k) + JITTER


# --- 402 in-flight hold ------------------------------------------------------------------

def test_in_flight_402_is_retried_honoring_retry_after(waits):
    client, requests = scripted_client(bedrock_plan(), [in_flight_402("120"), ok()])
    result = call_llm(client, SONNET45, 0.8, [])
    assert result["content"] == '{"send": 3}'
    assert len(requests) == 2
    assert waits == [120]


def test_in_flight_402_without_retry_after_uses_backoff(waits):
    client, requests = scripted_client(bedrock_plan(), [in_flight_402(None), in_flight_402(None), ok()])
    call_llm(client, SONNET45, 0.8, [])
    assert len(requests) == 3
    assert waits == pytest.approx([backoff(0), backoff(1)])


def test_402_without_in_flight_reason_fails_at_once(waits):
    client, requests = scripted_client(bedrock_plan(), [out_of_credit_402(), ok()])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, [])
    assert len(requests) == 1
    assert waits == []
    assert failure.value.usage["outcome"] == "error"


# --- 429 / 5xx ------------------------------------------------------------------------------

@pytest.mark.parametrize("failure", [status(429, "Rate limit exceeded"), status(500, "Internal error"), high_demand_502()],
                         ids=["429", "500", "502-high-demand"])
def test_429_and_5xx_retried_with_capped_exponential_backoff(waits, failure):
    # Seven failures in a row: more than max_retries=3, so the old loop would have given up,
    # and long enough for the wait to hit the 60 s cap (5, 10, 20, 40, 60, 60, 60).
    client, requests = scripted_client(azure_plan(), [failure] * 7 + [ok(NANO, "Azure")])
    result = call_llm(client, NANO, 0.8, [])
    assert result["content"] == '{"send": 3}'
    assert len(requests) == 8
    assert waits == pytest.approx([backoff(k) for k in range(7)])
    assert max(waits) == pytest.approx(60 + JITTER)


def test_5xx_retry_after_header_is_honored(waits):
    code, body, _ = high_demand_502()
    client, requests = scripted_client(azure_plan(), [(code, body, {"retry-after": "7"}), ok(NANO, "Azure")])
    call_llm(client, NANO, 0.8, [])
    assert len(requests) == 2
    assert waits == [7]


# --- errors inside an HTTP 200 body ------------------------------------------------------------

def test_http_200_with_top_level_error_object_is_retried(waits):
    body = {"error": {"message": "Provider returned error", "code": 502, "metadata": {"provider_name": "Azure"}}}
    client, requests = scripted_client(azure_plan(), [(200, body, {}), ok(NANO, "Azure")])
    result = call_llm(client, NANO, 0.8, [])
    assert result["content"] == '{"send": 3}'
    assert len(requests) == 2
    assert waits == pytest.approx([backoff(0)])


def test_http_200_with_error_on_first_choice_is_retried(waits):
    body = {
        "id": "gen-err", "object": "chat.completion", "created": 0, "model": NANO, "provider": "Azure",
        "choices": [{"index": 0, "finish_reason": "error", "message": {"role": "assistant", "content": ""},
                     "error": {"message": "Upstream overloaded", "code": 503}}],
    }
    client, requests = scripted_client(azure_plan(), [(200, body, {}), ok(NANO, "Azure")])
    result = call_llm(client, NANO, 0.8, [])
    assert result["content"] == '{"send": 3}'
    assert len(requests) == 2
    assert len(waits) == 1


def test_http_200_with_non_transient_error_object_is_not_retried(waits):
    body = {"error": {"message": "Invalid request", "code": 400}}
    client, requests = scripted_client(azure_plan(), [(200, body, {}), ok(NANO, "Azure")])
    with pytest.raises(LLMRequestError):
        call_llm(client, NANO, 0.8, [])
    assert len(requests) == 1
    assert waits == []


# --- connection errors -----------------------------------------------------------------------------

@pytest.mark.parametrize("error", [httpx.ConnectError("connection reset"), httpx.ReadTimeout("read timed out")],
                         ids=["connect", "timeout"])
def test_connection_errors_and_timeouts_are_retried_past_max_retries(waits, error):
    client, requests = scripted_client(bedrock_plan(), [error] * 5 + [ok()])
    result = call_llm(client, SONNET45, 0.8, [])
    assert result["content"] == '{"send": 3}'
    assert len(requests) == 6
    assert waits == pytest.approx([backoff(k) for k in range(5)])


# --- the 20-minute budget ------------------------------------------------------------------------------

def test_budget_stops_exponential_retries_and_raises(waits):
    client, requests = scripted_client(azure_plan(), [high_demand_502()])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, NANO, 0.8, [])
    assert sum(waits) <= BUDGET_S
    # It stopped only because the next wait would not fit.
    assert sum(waits) + backoff(len(waits)) > BUDGET_S
    assert waits == pytest.approx([backoff(k) for k in range(len(waits))])
    assert len(requests) == len(waits) + 1
    assert failure.value.usage["outcome"] == "error"
    assert "502" in str(failure.value) or failure.value.usage.get("status_code") == 502


def test_budget_stops_retry_after_waits_and_raises(waits):
    client, requests = scripted_client(bedrock_plan(), [in_flight_402("7")])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, [])
    assert waits == [7] * (BUDGET_S // 7)
    assert len(requests) == BUDGET_S // 7 + 1
    assert "in_flight_budget_exhausted" in str(failure.value)


# --- billing exhaustion ----------------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    status(429, "You exceeded your current quota: insufficient_quota"),
    status(402, "credit_balance_exhausted"),
], ids=["429-insufficient-quota", "402-credit-balance"])
def test_exhausted_quota_fails_at_once(waits, reply):
    client, requests = scripted_client(bedrock_plan(), [reply, ok()])
    with pytest.raises(LLMRequestError):
        call_llm(client, SONNET45, 0.8, [])
    assert len(requests) == 1
    assert waits == []


# --- provenance -------------------------------------------------------------------------------------------

def test_successful_usage_records_transport_retries_and_errors(waits):
    client, requests = scripted_client(bedrock_plan(), [in_flight_402("120"), high_demand_502(), ok()])
    usage = call_llm(client, SONNET45, 0.8, [])["usage"]
    assert len(requests) == 3
    assert usage["transport_retries"] == 2
    errors = usage["transport_errors"]
    assert isinstance(errors, list) and len(errors) == 2 and all(isinstance(e, str) for e in errors)
    assert errors[0].startswith("402") and "in_flight_budget_exhausted" in errors[0]
    assert errors[1].startswith("502")
    assert usage["outcome"] == "complete"
    assert usage["response_provider"] == "Amazon Bedrock"


def test_call_without_retries_has_unchanged_usage(waits):
    plan = bedrock_plan()
    client, requests = scripted_client(plan, [ok()])
    usage = dict(call_llm(client, SONNET45, 0.8, [])["usage"])
    assert len(requests) == 1 and waits == []
    assert usage.pop("transport_retries", 0) == 0
    assert not usage.pop("transport_errors", None)
    assert usage == {
        "input_tokens": 3, "output_tokens": 4, "reasoning_tokens": None,
        "request_settings": plan.as_dict(), "finish_reason": "stop", "outcome": "complete",
        "response_model": SONNET45, "response_id": "test-response", "response_provider": "Amazon Bedrock",
    }


# --- scope: only pinned OpenRouter calls get the budget ---------------------------------------------------------

def test_unpinned_openrouter_keeps_max_retries_for_5xx(waits):
    client, requests = scripted_client(None, [high_demand_502()] * 10 + [ok(NANO, None)])
    with pytest.raises(Exception) as failure:
        call_llm(client, NANO, 0.8, [])
    assert not isinstance(failure.value, LLMRequestError)
    assert len(requests) == 3
    assert waits == pytest.approx([1 + JITTER, 2 + JITTER])


def test_unpinned_openrouter_in_flight_402_still_fails_at_once(waits):
    client, requests = scripted_client(None, [in_flight_402("120"), ok(NANO, None)])
    with pytest.raises(Exception):
        call_llm(client, NANO, 0.8, [])
    assert len(requests) == 1
    assert waits == []


def test_pinned_direct_openai_keeps_max_retries_for_5xx(waits):
    client, requests = scripted_client(direct_openai_plan(), [status(502, "Bad gateway")] * 10 + [ok("gpt-5-nano", None)])
    with pytest.raises(LLMRequestError):
        call_llm(client, NANO, 0.8, [])
    assert len(requests) == 3
    assert waits == pytest.approx([1 + JITTER, 2 + JITTER])


def test_pinned_direct_openai_429_keeps_max_retries(waits):
    client, requests = scripted_client(direct_openai_plan(), [status(429, "Rate limit")] * 10)
    with pytest.raises(LLMRequestError):
        call_llm(client, NANO, 0.8, [])
    assert len(requests) == 3
    assert waits == pytest.approx([1 + JITTER, 2 + JITTER])


# --- host/model pin is never retried --------------------------------------------------------------------------------

@pytest.mark.parametrize("reply,outcome", [
    (ok(host="Google Vertex"), "provider_mismatch"),
    (ok(model="anthropic/claude-sonnet-5.5"), "model_mismatch"),
], ids=["host", "model"])
def test_pin_mismatch_is_never_retried(waits, reply, outcome):
    client, requests = scripted_client(bedrock_plan(), [reply, ok()])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, [])
    assert failure.value.usage["outcome"] == outcome
    assert len(requests) == 1
    assert waits == []


def test_pin_mismatch_after_a_transient_retry_still_fails(waits):
    client, requests = scripted_client(bedrock_plan(), [high_demand_502(), ok(host="Google Vertex"), ok()])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, [])
    assert failure.value.usage["outcome"] == "provider_mismatch"
    assert len(requests) == 2
    assert len(waits) == 1


# --- review fixes (2026-12-11) ---------------------------------------------------------------------------------------

def _scripted_transport(script):
    requests = []

    def transport(request):
        requests.append(request)
        item = script[min(len(requests), len(script)) - 1]
        if isinstance(item, Exception):
            raise item
        code, body, headers = item
        return httpx.Response(code, json=body, headers=headers)

    return httpx.MockTransport(transport), requests


def factory_client(monkeypatch, script, plan=None, model=SONNET45, provider=None):
    """A client from the production factory, whose OpenAI SDK keeps its default retries."""
    mock, requests = _scripted_transport(script)
    real_openai = OpenAI
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(src.utils, "OpenAI", lambda **kwargs: real_openai(**kwargs, http_client=httpx.Client(transport=mock)))
    return create_llm_client(model, provider=provider, request_plan=plan), requests


def test_production_client_sdk_does_not_retry_pinned_openrouter_calls(waits, monkeypatch):
    client, requests = factory_client(monkeypatch, [high_demand_502(), high_demand_502(), ok()], bedrock_plan())
    assert client.client.max_retries == 2  # SDK default on the factory's client
    usage = call_llm(client, SONNET45, 0.8, [])["usage"]
    assert len(requests) == 3
    assert waits == pytest.approx([backoff(0), backoff(1)])
    assert usage["transport_retries"] == 2 and usage["transport_errors"] == ["502", "502"]
    assert client.client.max_retries == 2  # the factory's client itself is unchanged


def test_production_client_terminal_error_is_one_request(waits, monkeypatch):
    client, requests = factory_client(monkeypatch, [status(400, "Bad request"), ok()], bedrock_plan())
    with pytest.raises(LLMRequestError):
        call_llm(client, SONNET45, 0.8, [])
    assert len(requests) == 1
    assert waits == []


def test_unpinned_openrouter_client_keeps_sdk_retries(monkeypatch):
    client, _ = factory_client(monkeypatch, [ok(NANO, None)], model=NANO, provider="openrouter")
    assert client.request_plan is None
    assert client.client.max_retries == 2


def test_retry_after_zero_is_finite_and_exact(waits):
    code, body, _ = high_demand_502()
    client, requests = scripted_client(azure_plan(), [(code, body, {"retry-after": "0"})])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, NANO, 0.8, [])
    assert waits == [0] * src.utils.OPENROUTER_MAX_SHORT_WAIT_RETRIES
    assert len(requests) == src.utils.OPENROUTER_MAX_SHORT_WAIT_RETRIES + 1
    assert failure.value.usage["transport_retries"] == src.utils.OPENROUTER_MAX_SHORT_WAIT_RETRIES


def test_retry_after_zero_once_still_waits_exactly_zero(waits):
    code, body, _ = high_demand_502()
    client, requests = scripted_client(azure_plan(), [(code, body, {"retry-after": "0"}), ok(NANO, "Azure")])
    call_llm(client, NANO, 0.8, [])
    assert waits == [0]
    assert len(requests) == 2


def _choice_error_body(model=NANO, host="Azure", code=503, message="Upstream overloaded"):
    body = {
        "id": "gen-err", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": "error", "message": {"role": "assistant", "content": ""},
                     "error": {"message": message, "code": code}}],
    }
    if host is not None:
        body["provider"] = host
    return body


@pytest.mark.parametrize("body,outcome", [
    (_choice_error_body(host="Google Vertex"), "provider_mismatch"),
    (_choice_error_body(model="openai/gpt-5-mini"), "model_mismatch"),
    (_choice_error_body(model=None, host="OpenAI"), "provider_mismatch"),
], ids=["host", "model", "host-only"])
def test_http_200_error_from_wrong_host_or_model_fails_at_once(waits, body, outcome):
    client, requests = scripted_client(azure_plan(), [(200, body, {}), ok(NANO, "Azure")])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, NANO, 0.8, [])
    assert failure.value.usage["outcome"] == outcome
    assert len(requests) == 1
    assert waits == []


def test_pin_mismatch_in_http_200_error_after_retry_keeps_provenance(waits):
    client, requests = scripted_client(azure_plan(), [high_demand_502(), (200, _choice_error_body(host="Google Vertex"), {})])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, NANO, 0.8, [])
    assert failure.value.usage["outcome"] == "provider_mismatch"
    assert failure.value.usage["transport_errors"] == ["502"]
    assert len(requests) == 2


def test_terminal_error_after_transient_retries_keeps_provenance(waits):
    client, requests = scripted_client(azure_plan(), [high_demand_502(), status(400, "Invalid prompt field"), ok(NANO, "Azure")])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, NANO, 0.8, [])
    usage = failure.value.usage
    assert len(requests) == 2
    assert usage["transport_retries"] == 1
    assert usage["transport_errors"] == ["502"]
    assert usage["status_code"] == 400
    assert usage["outcome"] == "error"
    assert "Invalid prompt field" in str(failure.value)


@pytest.mark.parametrize("body", [
    {"error": {"message": "You exceeded your current quota: insufficient_quota", "code": 429}},
    _choice_error_body(code=429, message="insufficient_quota"),
], ids=["top-level", "choice"])
def test_http_200_billing_exhaustion_fails_at_once(waits, body):
    client, requests = scripted_client(azure_plan(), [(200, body, {}), ok(NANO, "Azure")])
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, NANO, 0.8, [])
    assert failure.value.usage["status_code"] == 429
    assert len(requests) == 1
    assert waits == []


def test_http_200_error_honors_retry_after_header(waits):
    body = {"error": {"message": "Provider returned error", "code": 502}}
    client, requests = scripted_client(azure_plan(), [(200, body, {"retry-after": "120"}), ok(NANO, "Azure")])
    call_llm(client, NANO, 0.8, [])
    assert waits == [120]
    assert len(requests) == 2


@pytest.mark.parametrize("http_200", [False, True], ids=["http-502", "http-200-body"])
def test_retry_after_http_date_is_honored(waits, monkeypatch, http_200):
    now = 1_800_000_000
    monkeypatch.setattr("src.utils.time.time", lambda: now)
    header = {"retry-after": formatdate(now + 300, usegmt=True)}
    code, body, _ = high_demand_502()
    first = (200, body, header) if http_200 else (code, body, header)
    client, requests = scripted_client(azure_plan(), [first, ok(NANO, "Azure")])
    call_llm(client, NANO, 0.8, [])
    assert waits == pytest.approx([300])
    assert len(requests) == 2
