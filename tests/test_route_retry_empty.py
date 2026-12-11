"""Rule A: pinned OpenRouter calls to Anthropic models resend empty answers.

Black-box checks through ``call_llm`` with httpx.MockTransport. No network, no paid calls.
Spec: retry and incomplete-answer fixes for pinned OpenRouter routes (2026-12-11), rule A,
with rule D taking precedence for cut-off/blocked answers.
"""

import json
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from src.llm_settings import resolve_request_plan
from src.utils import DIRECT_MODEL_ALIASES, LLMClient, LLMRequestError, call_llm

SONNET45 = "anthropic/claude-sonnet-4.5"
NANO = "openai/gpt-5-nano"
JITTER = 0.25
MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "decision"}]


def _plan(model, upstream, reasoning, cap):
    block = {
        "provider": "openrouter",
        "reasoning": reasoning,
        "temperature": "default",
        "max_output_tokens": cap,
        "upstream": upstream,
    }
    return resolve_request_plan(model, block, DIRECT_MODEL_ALIASES)


def bedrock_plan():
    return _plan(SONNET45, "amazon-bedrock", {"reasoning": {"max_tokens": 8192}}, 64000)


def azure_plan():
    return _plan(NANO, "azure", {"reasoning": {"effort": "low"}}, 4096)


def answer(content='{"send": 3}', finish="stop", host="Amazon Bedrock", model=SONNET45, choices=True):
    body = {
        "id": "test-response", "object": "chat.completion", "created": 0, "model": model,
        "provider": host,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    }
    if not choices:
        body["choices"] = []
    return body


def scripted_client(plan, responses, captured):
    """Client whose transport returns ``responses`` in order; fails the test on an extra request."""
    queue = list(responses)

    def transport(request):
        captured.append(json.loads(request.content))
        if not queue:
            raise AssertionError(f"unexpected request #{len(captured)}")
        return httpx.Response(200, json=queue.pop(0))

    native = OpenAI(
        api_key="test-key", base_url=plan.as_dict()["endpoint"], max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    client = LLMClient(plan.provider, native)
    client.request_plan = plan
    return client


@pytest.fixture
def waits():
    with patch("src.utils.time.sleep") as sleep, patch("src.utils.random.uniform", return_value=JITTER) as uniform:
        yield sleep, uniform


EMPTY_SHAPES = {
    "content_none": answer(content=None),
    "content_empty": answer(content=""),
    "content_whitespace": answer(content="  \n\t "),
    "no_choices": answer(choices=False),
}


@pytest.mark.parametrize("empty", EMPTY_SHAPES.values(), ids=EMPTY_SHAPES.keys())
def test_sonnet_bedrock_resends_empty_answer_and_returns_later_good_one(empty, waits):
    sleep, _ = waits
    captured = []
    client = scripted_client(bedrock_plan(), [empty, answer()], captured)
    result = call_llm(client, SONNET45, 0.8, MESSAGES)
    assert result["content"] == '{"send": 3}'
    assert len(captured) == 2
    assert captured[0] == captured[1], "retry must resend the identical request body"
    assert result["usage"]["outcome"] == "complete"
    assert result["usage"]["response_provider"] == "Amazon Bedrock"
    assert result["usage"]["response_model"] == SONNET45
    assert sleep.call_count == 1


def test_sonnet_bedrock_good_answer_after_two_empties_within_default_budget(waits):
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content=None), answer(content=" "), answer()], captured)
    result = call_llm(client, SONNET45, 0.8, MESSAGES)
    assert result["content"] == '{"send": 3}'
    assert len(captured) == 3
    assert captured[0] == captured[1] == captured[2]


@pytest.mark.parametrize("max_retries", [None, 1, 5])
def test_sonnet_bedrock_gives_up_after_max_retries_with_recorded_usage(max_retries, waits):
    sleep, _ = waits
    attempts = 3 if max_retries is None else max_retries
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content=None)] * attempts, captured)
    kwargs = {} if max_retries is None else {"max_retries": max_retries}
    with pytest.raises(LLMRequestError, match="Empty response") as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES, **kwargs)
    assert len(captured) == attempts
    assert all(body == captured[0] for body in captured)
    assert sleep.call_count == attempts - 1
    usage = failure.value.usage
    assert usage["outcome"] == "complete"
    assert usage["finish_reason"] == "stop"
    assert usage["response_provider"] == "Amazon Bedrock"
    assert usage["response_model"] == SONNET45
    assert usage["request_settings"] == bedrock_plan().as_dict()


def test_sonnet_bedrock_whitespace_only_final_attempt_still_fails(waits):
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content="\n\n")] * 3, captured)
    with pytest.raises(LLMRequestError, match="Empty response"):
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert len(captured) == 3


def test_empty_answer_backoff_is_two_to_the_attempt_plus_jitter(waits):
    sleep, uniform = waits
    client = scripted_client(bedrock_plan(), [answer(content=None)] * 4, [])
    with pytest.raises(LLMRequestError, match="Empty response"):
        call_llm(client, SONNET45, 0.8, MESSAGES, max_retries=4)
    assert [c.args[0] for c in sleep.call_args_list] == pytest.approx([1 + JITTER, 2 + JITTER, 4 + JITTER])
    assert all(c.args == (0, 1) for c in uniform.call_args_list)


@pytest.mark.parametrize("content", [None, ""])
def test_nano_azure_does_not_resend_empty_answer(content, waits):
    sleep, _ = waits
    captured = []
    client = scripted_client(azure_plan(), [answer(content=content, host="Azure", model=NANO)], captured)
    with pytest.raises(LLMRequestError, match="Empty response") as failure:
        call_llm(client, NANO, 0.8, MESSAGES)
    assert len(captured) == 1
    sleep.assert_not_called()
    assert failure.value.usage["response_provider"] == "Azure"


def test_nano_azure_whitespace_answer_handling_is_unchanged(waits):
    """Spec A: whitespace-only handling is unchanged for non-Anthropic models (returned as-is today)."""
    captured = []
    client = scripted_client(azure_plan(), [answer(content="   ", host="Azure", model=NANO)], captured)
    result = call_llm(client, NANO, 0.8, MESSAGES)
    assert result["content"] == "   "
    assert len(captured) == 1


FINISH_OUTCOMES = [("length", "truncated"), ("max_tokens", "truncated"), ("content_filter", "blocked"), ("refusal", "blocked")]


@pytest.mark.parametrize("finish,outcome", FINISH_OUTCOMES)
@pytest.mark.parametrize("content", [None, ""])
def test_sonnet_empty_cut_off_or_blocked_answer_is_resent_then_fails(finish, outcome, content, waits):
    """Lead decision: for Anthropic models an empty answer is resent whatever its finish reason."""
    sleep, _ = waits
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content=content, finish=finish)] * 3, captured)
    with pytest.raises(LLMRequestError, match="Empty response from LLM") as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert len(captured) == 3
    assert all(body == captured[0] for body in captured)
    assert sleep.call_count == 2
    assert failure.value.usage["outcome"] == outcome
    assert failure.value.usage["finish_reason"] == finish


@pytest.mark.parametrize("finish", [f for f, _ in FINISH_OUTCOMES])
def test_sonnet_empty_cut_off_or_blocked_answer_is_resent_then_good_returned(finish, waits):
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content=None, finish=finish), answer()], captured)
    result = call_llm(client, SONNET45, 0.8, MESSAGES)
    assert result["content"] == '{"send": 3}'
    assert result["usage"]["outcome"] == "complete"
    assert len(captured) == 2


def test_sonnet_non_empty_content_is_returned_stripped(waits):
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content='\n  {"send": 3} \n')], captured)
    result = call_llm(client, SONNET45, 0.8, MESSAGES)
    assert result["content"] == '{"send": 3}'
    assert len(captured) == 1


@pytest.mark.parametrize("finish,outcome", FINISH_OUTCOMES)
@pytest.mark.parametrize("content", [None, ""])
def test_nano_empty_cut_off_or_blocked_answer_is_not_resent(finish, outcome, content, waits):
    sleep, _ = waits
    captured = []
    client = scripted_client(azure_plan(), [answer(content=content, finish=finish, host="Azure", model=NANO)], captured)
    with pytest.raises(LLMRequestError, match="Empty response from LLM") as failure:
        call_llm(client, NANO, 0.8, MESSAGES)
    assert len(captured) == 1
    sleep.assert_not_called()
    assert failure.value.usage["outcome"] == outcome
    assert failure.value.usage["finish_reason"] == finish


@pytest.mark.parametrize("content", [None, "", "  "])
def test_empty_answer_from_wrong_host_fails_as_mismatch_without_retry(content, waits):
    sleep, _ = waits
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content=content, host="Google Vertex")], captured)
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert len(captured) == 1
    sleep.assert_not_called()
    assert failure.value.usage["outcome"] == "provider_mismatch"


@pytest.mark.parametrize("bad,outcome", [
    (answer(host="Google Vertex"), "provider_mismatch"),
    (answer(host=None), "provider_mismatch"),
    (answer(model="anthropic/claude-sonnet-5.5"), "model_mismatch"),
])
def test_host_or_model_mismatch_is_never_resent(bad, outcome, waits):
    sleep, _ = waits
    captured = []
    client = scripted_client(bedrock_plan(), [bad], captured)
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert len(captured) == 1
    sleep.assert_not_called()
    assert failure.value.usage["outcome"] == outcome


def test_mismatch_after_an_empty_retry_stops_at_once(waits):
    captured = []
    client = scripted_client(bedrock_plan(), [answer(content=None), answer(host="Google Vertex")], captured)
    with pytest.raises(LLMRequestError) as failure:
        call_llm(client, SONNET45, 0.8, MESSAGES)
    assert len(captured) == 2
    assert failure.value.usage["outcome"] == "provider_mismatch"
