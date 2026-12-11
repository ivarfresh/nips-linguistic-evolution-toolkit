"""Rule D: pinned calls fail on cut-off or blocked answers instead of returning them.

Black-box checks through ``call_llm`` for every provider (openai, openrouter,
anthropic, google, vertex). No network: OpenAI-compatible and Anthropic calls
go through the real SDKs over an httpx mock transport, Gemini/Vertex through a
mocked ``urllib.request.urlopen``. Sleeps are patched so a wrongly retried call
cannot slow the suite, and every test counts transport calls to prove that a
cut-off or blocked answer is not retried inside the call.
"""

import importlib
import json
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from src.agents import Agent
from src.llm_settings import resolve_request_plan
from src.utils import DIRECT_MODEL_ALIASES, LLMClient, LLMRequestError, call_llm

CUT_OFF = '{"return": 6.'
COMPLETE = '{"send": 3, "reason": "fair"}'
NANO = "openai/gpt-5-nano"
SONNET45 = "anthropic/claude-sonnet-4.5"
GEMINI = "google/gemini-2.5-flash"


@pytest.fixture(autouse=True)
def no_sleep():
    with patch("src.utils.time.sleep") as sleep, patch("src.utils.random.uniform", return_value=0.0):
        yield sleep


# --- plans -------------------------------------------------------------------

def _block(provider, reasoning, cap=128):
    return {"provider": provider, "reasoning": reasoning, "temperature": "default", "max_output_tokens": cap}


def openai_plan():
    return resolve_request_plan(NANO, _block("direct", {"reasoning_effort": "low"}), DIRECT_MODEL_ALIASES)


def nano_azure_plan():
    block = _block("openrouter", {"reasoning": {"enabled": False}})
    block["upstream"] = "azure"
    return resolve_request_plan(NANO, block, DIRECT_MODEL_ALIASES)


def sonnet_bedrock_plan():
    block = _block("openrouter", {"reasoning": {"max_tokens": 8192}}, cap=64000)
    block["upstream"] = "amazon-bedrock"
    return resolve_request_plan(SONNET45, block, DIRECT_MODEL_ALIASES)


def anthropic_plan():
    return resolve_request_plan(
        SONNET45, _block("direct", {"thinking": {"type": "enabled", "budget_tokens": 8192}}, cap=64000), DIRECT_MODEL_ALIASES
    )


def gemini_plan(provider):
    return resolve_request_plan(GEMINI, _block(provider, {"thinkingConfig": {"thinkingBudget": 0}}), DIRECT_MODEL_ALIASES)


# --- OpenAI-compatible (openai, openrouter) ---------------------------------

# (route name, plan factory, model slug, host reported by OpenRouter, model reported back)
OPENAI_ROUTES = [
    ("openai", openai_plan, NANO, None, "gpt-5-nano"),
    ("openrouter-azure-nano", nano_azure_plan, NANO, "Azure", NANO),
    ("openrouter-bedrock-sonnet", sonnet_bedrock_plan, SONNET45, "Amazon Bedrock", SONNET45),
]
ROUTE_IDS = [route[0] for route in OPENAI_ROUTES]


def chat_response(content, finish, model, host=None, refusal=None):
    message = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    body = {
        "id": "test-response", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }
    if host is not None:
        body["provider"] = host
    return body


def openai_client(plan, body, calls, provider=None):
    def transport(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    base_url = plan.as_dict()["endpoint"] if plan is not None else "https://api.openai.invalid/v1"
    native = OpenAI(api_key="test-key", base_url=base_url, max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(transport)))
    client = LLMClient(provider or plan.provider, native)
    client.request_plan = plan
    return client


@pytest.mark.parametrize("route,plan_factory,model,host,returned", OPENAI_ROUTES, ids=ROUTE_IDS)
def test_openai_compatible_cut_off_answer_fails_without_retry(no_sleep, route, plan_factory, model, host, returned):
    calls = []
    client = openai_client(plan_factory(), chat_response(CUT_OFF, "length", returned, host), calls)
    with pytest.raises(LLMRequestError, match="Incomplete response.*truncated") as failure:
        call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert failure.value.usage["outcome"] == "truncated"
    assert failure.value.usage["finish_reason"] == "length"
    assert failure.value.usage["output_tokens"] == 4
    assert len(calls) == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize("finish", ["content_filter", "refusal"])
@pytest.mark.parametrize("route,plan_factory,model,host,returned", OPENAI_ROUTES, ids=ROUTE_IDS)
def test_openai_compatible_blocked_answer_fails_without_retry(no_sleep, route, plan_factory, model, host, returned, finish):
    calls = []
    client = openai_client(plan_factory(), chat_response(COMPLETE, finish, returned, host), calls)
    with pytest.raises(LLMRequestError, match="Incomplete response.*blocked") as failure:
        call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert failure.value.usage["outcome"] == "blocked"
    assert len(calls) == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize("route,plan_factory,model,host,returned", OPENAI_ROUTES, ids=ROUTE_IDS)
def test_openai_compatible_refusal_field_means_blocked(no_sleep, route, plan_factory, model, host, returned):
    # finish_reason "stop" with a non-empty message.refusal: the model declined.
    calls = []
    body = chat_response(COMPLETE, "stop", returned, host, refusal="I can't help with that.")
    client = openai_client(plan_factory(), body, calls)
    with pytest.raises(LLMRequestError, match="Incomplete response.*blocked") as failure:
        call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert failure.value.usage["outcome"] == "blocked"
    assert len(calls) == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize("route,plan_factory,model,host,returned", OPENAI_ROUTES, ids=ROUTE_IDS)
def test_openai_compatible_empty_refusal_field_does_not_block(route, plan_factory, model, host, returned):
    calls = []
    client = openai_client(plan_factory(), chat_response(COMPLETE, "stop", returned, host, refusal=""), calls)
    result = call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert result["content"] == COMPLETE
    assert result["usage"]["outcome"] == "complete"


@pytest.mark.parametrize("route,plan_factory,model,host,returned", OPENAI_ROUTES, ids=ROUTE_IDS)
def test_openai_compatible_complete_answer_still_returns(no_sleep, route, plan_factory, model, host, returned):
    calls = []
    client = openai_client(plan_factory(), chat_response(COMPLETE, "stop", returned, host), calls)
    result = call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert result["content"] == COMPLETE
    assert result["usage"]["outcome"] == "complete"
    assert result["usage"]["finish_reason"] == "stop"
    assert len(calls) == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize("route,plan_factory,model,host,returned", OPENAI_ROUTES, ids=ROUTE_IDS)
def test_openai_compatible_empty_cut_off_answer(no_sleep, route, plan_factory, model, host, returned):
    # Rule D covers only NON-empty cut-off/blocked content. An empty answer
    # keeps the "Empty response" message (lead decision 2026-12-11). For an
    # Anthropic model (Sonnet on Bedrock) an empty answer is resent whatever
    # its finish reason, as the old direct Anthropic path did: max_retries
    # requests (default 3), two waits. Non-Anthropic routes send one request.
    anthropic_model = model.startswith("anthropic/")
    expected_requests = 3 if anthropic_model else 1
    calls = []
    client = openai_client(plan_factory(), chat_response(None, "length", returned, host), calls)
    with pytest.raises(LLMRequestError, match="Empty response from LLM") as failure:
        call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert failure.value.usage["outcome"] == "truncated"
    assert len(calls) == expected_requests
    assert all(call == calls[0] for call in calls)
    assert no_sleep.call_count == expected_requests - 1


# Unpinned direct OpenAI uses gpt-4o-mini: the unpinned gpt-5 path adds a
# ``reasoning_effort`` kwarg that older installed openai SDKs reject locally,
# which is unrelated to rule D.
@pytest.mark.parametrize("provider,model", [("openai", "openai/gpt-4o-mini"), ("openrouter", NANO)])
@pytest.mark.parametrize("finish", ["length", "content_filter"])
def test_unpinned_openai_compatible_cut_off_answer_still_returns(provider, model, finish):
    calls = []
    client = openai_client(None, chat_response(CUT_OFF, finish, model), calls, provider=provider)
    result = call_llm(client, model, 0.8, [{"role": "user", "content": "decision"}])
    assert result["content"] == CUT_OFF
    assert len(calls) == 1


# --- Anthropic (real SDK, mock transport) -----------------------------------

def _anthropic_http():
    import anthropic

    module = next(
        base.__module__.split(".")[0]
        for base in anthropic.DefaultHttpxClient.__mro__
        if base.__name__ == "Client"
    )
    return anthropic, importlib.import_module(module)


def anthropic_client(plan, text, stop_reason, calls):
    anthropic, provider_http = _anthropic_http()
    model = plan.provider_model if plan is not None else "claude-sonnet-4-5"

    def transport(request):
        calls.append(json.loads(request.content))
        return provider_http.Response(200, json={
            "id": "test-message", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "text", "text": text}] if text else [],
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 3, "output_tokens": 4},
        })

    native = anthropic.Anthropic(api_key="test-key", max_retries=0,
                                 http_client=provider_http.Client(transport=provider_http.MockTransport(transport)))
    client = LLMClient("anthropic", native)
    client.request_plan = plan
    return client


MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "decision"}]


def test_anthropic_cut_off_answer_fails_without_retry(no_sleep):
    calls = []
    client = anthropic_client(anthropic_plan(), CUT_OFF, "max_tokens", calls)
    with pytest.raises(LLMRequestError, match="Incomplete response.*truncated") as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert failure.value.usage["outcome"] == "truncated"
    assert failure.value.usage["finish_reason"] == "max_tokens"
    assert len(calls) == 1
    no_sleep.assert_not_called()


def test_anthropic_refusal_fails_without_retry(no_sleep):
    calls = []
    client = anthropic_client(anthropic_plan(), COMPLETE, "refusal", calls)
    with pytest.raises(LLMRequestError, match="Incomplete response.*blocked") as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert failure.value.usage["outcome"] == "blocked"
    assert len(calls) == 1
    no_sleep.assert_not_called()


def test_anthropic_empty_refusal_is_resent(no_sleep):
    # Empty content is not a rule-D failure: the direct Anthropic path resends
    # it whatever the stop reason, up to max_retries, then "Empty response".
    calls = []
    client = anthropic_client(anthropic_plan(), "", "refusal", calls)
    with pytest.raises(LLMRequestError, match="Empty response from LLM") as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert failure.value.usage["outcome"] == "blocked"
    assert len(calls) == 3
    assert all(call == calls[0] for call in calls)
    assert no_sleep.call_count == 2


def test_anthropic_complete_answer_still_returns():
    calls = []
    client = anthropic_client(anthropic_plan(), COMPLETE, "end_turn", calls)
    result = call_llm(client, SONNET45, 0.8, MESSAGES)
    assert result["content"] == COMPLETE
    assert result["usage"]["outcome"] == "complete"
    assert len(calls) == 1


def test_unpinned_anthropic_cut_off_answer_still_returns():
    calls = []
    client = anthropic_client(None, CUT_OFF, "max_tokens", calls)
    result = call_llm(client, SONNET45, 0.8, MESSAGES)
    assert result["content"] == CUT_OFF
    assert len(calls) == 1


# --- Google / Vertex (mocked urlopen) ---------------------------------------

def gemini_body(text, finish):
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4},
        "modelVersion": "gemini-2.5-flash",
    }


class _Response:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


def gemini_client(plan, provider="google"):
    base_url = plan.as_dict()["endpoint"] if plan is not None else "https://generativelanguage.googleapis.com/v1beta"
    client = LLMClient(plan.provider if plan is not None else provider, {"api_key": "test-key", "base_url": base_url})
    client.request_plan = plan
    return client


def run_gemini(client, body):
    calls = []

    def transport(request, **kwargs):
        calls.append(json.loads(request.data))
        return _Response(body)

    with patch("src.utils.urllib.request.urlopen", side_effect=transport):
        try:
            return call_llm(client, GEMINI, 0.8, [{"role": "user", "content": "decision"}]), calls
        except Exception as error:
            error.calls = calls
            raise


@pytest.mark.parametrize("provider", ["direct", "vertex"])
def test_gemini_cut_off_answer_fails_without_retry(no_sleep, provider):
    with pytest.raises(LLMRequestError, match="Incomplete response.*truncated") as failure:
        run_gemini(gemini_client(gemini_plan(provider)), gemini_body(CUT_OFF, "MAX_TOKENS"))
    assert failure.value.usage["outcome"] == "truncated"
    assert failure.value.usage["finish_reason"] == "MAX_TOKENS"
    assert len(failure.value.calls) == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize("finish", ["SAFETY", "PROHIBITED_CONTENT"])
@pytest.mark.parametrize("provider", ["direct", "vertex"])
def test_gemini_blocked_answer_fails_without_retry(no_sleep, provider, finish):
    with pytest.raises(LLMRequestError, match="Incomplete response.*blocked") as failure:
        run_gemini(gemini_client(gemini_plan(provider)), gemini_body(COMPLETE, finish))
    assert failure.value.usage["outcome"] == "blocked"
    assert len(failure.value.calls) == 1
    no_sleep.assert_not_called()


@pytest.mark.parametrize("provider", ["direct", "vertex"])
def test_gemini_complete_answer_still_returns(provider):
    result, calls = run_gemini(gemini_client(gemini_plan(provider)), gemini_body(COMPLETE, "STOP"))
    assert result["content"] == COMPLETE
    assert result["usage"]["outcome"] == "complete"
    assert len(calls) == 1


def test_unpinned_gemini_cut_off_answer_still_returns():
    result, calls = run_gemini(gemini_client(None), gemini_body(CUT_OFF, "MAX_TOKENS"))
    assert result["content"] == CUT_OFF
    assert len(calls) == 1


# --- end to end through the agent -------------------------------------------

def test_cut_off_game_answer_never_reaches_agent_memory(no_sleep):
    calls = []
    client = openai_client(sonnet_bedrock_plan(), chat_response(CUT_OFF, "length", SONNET45, "Amazon Bedrock"), calls)
    agent = Agent("Agent_1", SONNET45, 0.8, client, 10, None)
    agent.messages = [{"role": "system", "content": "rules"}]
    with pytest.raises(LLMRequestError, match="Incomplete response"):
        agent.respond("How much do you return?")
    assert agent.messages == [{"role": "system", "content": "rules"}]
    assert not any(CUT_OFF in str(m.get("content")) for m in agent.messages)
    assert len(agent.interaction_history) == 1
    event = agent.interaction_history[0]
    assert event["response"]["usage"]["outcome"] == "truncated"
    assert len(calls) == 1
    no_sleep.assert_not_called()


def test_complete_game_answer_still_reaches_agent_memory():
    client = openai_client(sonnet_bedrock_plan(), chat_response(COMPLETE, "stop", SONNET45, "Amazon Bedrock"), [])
    agent = Agent("Agent_1", SONNET45, 0.8, client, 10, None)
    agent.messages = [{"role": "system", "content": "rules"}]
    agent.respond("How much do you send?")
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.messages[-1]["content"] == COMPLETE
