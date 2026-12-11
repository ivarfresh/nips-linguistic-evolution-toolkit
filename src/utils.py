import email.utils
import os
import random
import re
import time
import json
import math
import urllib.error
import urllib.request

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, OpenAI, RateLimitError
from src.llm_settings import ENDPOINTS, LLMSettingsError, is_mixed_plan

try:
    import anthropic
except ImportError:
    anthropic = None

load_dotenv()

TOGETHER_API_KEY = os.environ.get("TOGETHER_API_KEY", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MAX_TOKENS = os.environ.get("OPENROUTER_MAX_TOKENS", "")
OPENROUTER_REASONING_EFFORT = os.environ.get("OPENROUTER_REASONING_EFFORT", "").strip()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "auto").strip().lower() or "auto"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
VALID_PROVIDER_MODES = {"auto", "direct", "openrouter", "openai", "anthropic", "google", "gemini"}

DIRECT_MODEL_ALIASES = {
    # OpenRouter-style Anthropic slugs used in repo configs -> direct Anthropic API IDs.
    "anthropic/claude-3-haiku": "claude-3-haiku-20240307",
    "anthropic/claude-3.5-sonnet": "claude-3-5-sonnet-latest",
    "anthropic/claude-haiku-4.5": "claude-haiku-4-5-20251001",
    "anthropic/claude-sonnet-4": "claude-sonnet-4-20250514",
    "anthropic/claude-sonnet-4.5": "claude-sonnet-4-5-20250929",
    "anthropic/claude-sonnet-4.6": "claude-sonnet-4-6",
    "anthropic/claude-opus-4": "claude-opus-4-20250514",
    "anthropic/claude-opus-4.1": "claude-opus-4-1-20250805",
    "anthropic/claude-opus-4.5": "claude-opus-4-5-20251101",
    "anthropic/claude-opus-4.6": "claude-opus-4-6",
    # OpenRouter-style Google slugs used in repo configs -> direct Gemini API IDs.
    "google/gemini-3.7-flash": "gemini-3.7-flash",
    "google/gemini-3.6-flash": "gemini-3.6-flash",
    "google/gemini-3-flash-preview": "gemini-3-flash-preview",
    "google/gemini-3-pro-preview": "gemini-3.1-pro-preview",
    "google/gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
}


class LLMClient:
    """Small provider wrapper around the concrete SDK client."""

    def __init__(self, provider, client):
        self.provider = provider
        self.client = client
        self.request_plan = None

    def __getattr__(self, name):
        return getattr(self.client, name)


def _env(name):
    return os.environ.get(name, "")


def _provider_for_model(model):
    if model.startswith("openai/"):
        return "openai"
    if model.startswith("anthropic/"):
        return "anthropic"
    if model.startswith("google/"):
        return "google"
    return "openrouter"


def _direct_model_override_name(model):
    normalized = re.sub(r"[^A-Z0-9]+", "_", model.upper()).strip("_")
    return f"LLM_DIRECT_MODEL_{normalized}"


def resolve_model_for_provider(client, model):
    """Return the model ID that should be sent to the selected provider."""
    plan = getattr(client, "request_plan", None)
    if plan is not None:
        if model != plan.as_dict()["model"]:
            raise LLMSettingsError("Model changed after request planning")
        return plan.provider_model
    provider, _ = _unwrap_client(client)
    if provider == "openrouter":
        return model

    override = _env(_direct_model_override_name(model))
    if override:
        return override

    if model in DIRECT_MODEL_ALIASES:
        return DIRECT_MODEL_ALIASES[model]

    prefix = f"{provider}/"
    if model.startswith(prefix):
        return model[len(prefix):]
    return model


def llm_runtime_metadata(client, model):
    """Return non-secret provider settings needed to reproduce a run."""
    plan = getattr(client, "request_plan", None)
    if plan is not None:
        return {
            "llm_provider": plan.provider,
            "provider_model": resolve_model_for_provider(client, model),
            "llm_provider_mode": plan.as_dict()["policy"]["provider"],
            "llm_request": plan.as_dict(),
        }
    provider, _ = _unwrap_client(client)
    metadata = {
        "llm_provider": provider,
        "provider_model": resolve_model_for_provider(client, model),
        "llm_provider_mode": (
            _env("LLM_PROVIDER") or LLM_PROVIDER or "auto"
        ).strip().lower(),
    }
    if provider == "anthropic":
        metadata.update(
            {
                "max_output_tokens": int(
                    _env("ANTHROPIC_MAX_TOKENS") or "1024"
                ),
                "max_output_tokens_source": "ANTHROPIC_MAX_TOKENS",
            }
        )
    elif provider == "openrouter":
        metadata.update(
            {
                "max_output_tokens": (
                    int(OPENROUTER_MAX_TOKENS)
                    if OPENROUTER_MAX_TOKENS
                    else None
                ),
                "max_output_tokens_source": (
                    "OPENROUTER_MAX_TOKENS"
                    if OPENROUTER_MAX_TOKENS
                    else "provider_default"
                ),
            }
        )
    elif provider == "google":
        thinking_level = _env("GEMINI_THINKING_LEVEL")
        metadata.update(
            {
                "max_output_tokens": None,
                "max_output_tokens_source": "provider_default",
                "thinking_level": thinking_level or "provider_default",
                "thinking_level_source": (
                    "GEMINI_THINKING_LEVEL"
                    if thinking_level
                    else "provider_default"
                ),
                "temperature_sent": _gemini_supports_temperature(
                    resolve_model_for_provider(client, model)
                ),
                "request_timeout_seconds": _gemini_request_timeout_seconds(),
                "request_timeout_source": (
                    "GEMINI_REQUEST_TIMEOUT_SECONDS"
                    if _env("GEMINI_REQUEST_TIMEOUT_SECONDS")
                    else "default_120"
                ),
            }
        )
    elif provider == "openai":
        configured_effort = _env("OPENAI_REASONING_EFFORT")
        metadata.update(
            {
                "max_output_tokens": None,
                "max_output_tokens_source": "provider_default",
                "reasoning_effort": _direct_openai_reasoning_effort(),
                "reasoning_effort_source": (
                    "OPENAI_REASONING_EFFORT"
                    if configured_effort
                    else "repository_default_minimal"
                ),
            }
        )
    else:
        metadata.update(
            {
                "max_output_tokens": None,
                "max_output_tokens_source": "provider_default",
            }
        )
    return metadata


def create_llm_client(model, provider=None, request_plan=None):
    """
    Create a provider client for the given repo model slug.

    LLM_PROVIDER modes:
      - auto: direct OpenAI/Anthropic when the matching key exists, else OpenRouter.
      - direct: require a direct provider for openai/*, anthropic/*, or google/* models.
      - openrouter/openai/anthropic/google/gemini: force that provider.
    """
    if request_plan is not None:
        if model != request_plan.as_dict()["model"]:
            raise LLMSettingsError("Model differs from the resolved request plan")
        if is_mixed_plan(request_plan):
            raise LLMSettingsError("Mixed request plans need one client per agent; split with agent_request_plans")
        factories = {
            "openai": lambda: _create_openai_client(pinned=True),
            "anthropic": lambda: _create_anthropic_client(pinned=True),
            "google": _create_gemini_client,
            "vertex": _create_vertex_client,
            "openrouter": _create_openrouter_client,
        }
        client = factories[request_plan.provider]()
        client.request_plan = request_plan
        return client
    selected = (provider or _env("LLM_PROVIDER") or LLM_PROVIDER or "auto").strip().lower()
    if selected not in VALID_PROVIDER_MODES:
        raise RuntimeError(
            f"Unsupported LLM_PROVIDER={selected!r}. Expected one of: "
            f"{', '.join(sorted(VALID_PROVIDER_MODES))}."
        )

    model_provider = _provider_for_model(model)

    if selected == "openrouter":
        return _create_openrouter_client()
    if selected == "openai":
        return _create_openai_client()
    if selected == "anthropic":
        return _create_anthropic_client()
    if selected in {"google", "gemini"}:
        return _create_gemini_client()

    if selected == "direct":
        if model_provider == "openai":
            return _create_openai_client()
        if model_provider == "anthropic":
            return _create_anthropic_client()
        if model_provider == "google":
            return _create_gemini_client()
        raise RuntimeError(
            f"LLM_PROVIDER=direct cannot run model {model!r}. Direct routing is "
            "implemented for openai/*, anthropic/*, and google/* models only."
        )

    if model_provider == "openai" and _env("OPENAI_API_KEY"):
        return _create_openai_client()
    if model_provider == "anthropic" and _env("ANTHROPIC_API_KEY"):
        return _create_anthropic_client()
    if model_provider == "google" and _gemini_api_key():
        return _create_gemini_client()
    if _env("OPENROUTER_API_KEY"):
        return _create_openrouter_client()

    raise RuntimeError(
        f"No usable API key found for model {model!r}. Set OPENAI_API_KEY for "
        "openai/* models, ANTHROPIC_API_KEY for anthropic/* models, "
        "GEMINI_API_KEY or GOOGLE_API_KEY for google/* models, or "
        "OPENROUTER_API_KEY for OpenRouter fallback."
    )


def _create_openrouter_client():
    api_key = _env("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    return LLMClient(
        "openrouter",
        OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL),
    )


def _create_openai_client(pinned=False):
    api_key = _env("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return LLMClient("openai", OpenAI(api_key=api_key, base_url=ENDPOINTS["openai"] if pinned else None))


def _create_anthropic_client(pinned=False):
    api_key = _env("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")
    if anthropic is None:
        raise RuntimeError(
            "The anthropic package is not installed. Run: pip install -r requirements.txt"
        )
    return LLMClient("anthropic", anthropic.Anthropic(api_key=api_key, base_url=ENDPOINTS["anthropic"] if pinned else None))


def _gemini_api_key():
    return _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY") or _env("GOOGLE_GENERATIVE_AI_API_KEY")


def _create_gemini_client():
    api_key = _gemini_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY is not set.")
    return LLMClient("google", {"api_key": api_key, "base_url": GEMINI_API_BASE_URL})


def _create_vertex_client():
    """Vertex AI express mode: the same generateContent API, authenticated with an API key."""
    from src.llm_settings import ENDPOINTS as _ENDPOINTS
    api_key = _env("VERTEX_API_KEY") or _gemini_api_key()
    if not api_key:
        raise RuntimeError("VERTEX_API_KEY (or GEMINI_API_KEY) is not set.")
    return LLMClient("vertex", {"api_key": api_key, "base_url": _ENDPOINTS["vertex"]})


# A dated or numbered snapshot suffix: -20250929, -2025-08-07, -001. Anything else
# after the requested id (gpt-5 -> gpt-5-nano, claude-opus-5 -> claude-opus-5-5,
# gemini-3.7-flash -> gemini-3.7-flash-lite) is a different model.
_SNAPSHOT_SUFFIX = re.compile(r"-(\d{8}|\d{4}-\d{2}-\d{2}|\d{3})$")


def model_matches(expected, got):
    """True when ``got`` is ``expected`` or a dated/numbered snapshot of it."""
    if not expected or not got:
        return False
    return got == expected or (got.startswith(expected) and bool(_SNAPSHOT_SUFFIX.fullmatch(got[len(expected):])))


def check_response_model(usage, request_plan):
    """Fail a pinned call when the provider answered with a different model than requested.

    Providers can silently redirect a retired model id to its successor (Google sent
    gemini-3.7-flash traffic to gemini-3.8-flash from 2026-10-10). Accept the exact id
    or a dated/numbered snapshot of it (see ``model_matches``).
    """
    if request_plan is None:
        return usage
    expected = request_plan.provider_model
    got = usage.get("response_model")
    upstream = request_plan.as_dict().get("policy", {}).get("upstream")
    if upstream is not None:
        # A pinned OpenRouter host must be the one that answered, and must name the
        # requested model. OpenRouter reports the host by display name ("Amazon Bedrock").
        host = usage.get("response_provider")
        if _provider_slug(host) != upstream:
            usage["outcome"] = "provider_mismatch"
            raise LLMRequestError(f"Pinned OpenRouter host {upstream!r} but {host!r} answered", usage)
        if got != expected:
            usage["outcome"] = "model_mismatch"
            raise LLMRequestError(f"Requested {expected!r} but the provider answered with {got!r}", usage)
        return usage
    if request_plan.provider == "openrouter" or not got:
        return usage
    if model_matches(expected, got):
        return usage
    usage["outcome"] = "model_mismatch"
    raise LLMRequestError(f"Requested {expected!r} but the provider answered with {got!r}", usage)


def _provider_slug(name):
    """'Amazon Bedrock' -> 'amazon-bedrock' (OpenRouter's display name to its routing slug)."""
    if not isinstance(name, str):
        return None
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _unwrap_client(client):
    if isinstance(client, LLMClient):
        return client.provider, client.client
    return getattr(client, "provider", "openrouter"), getattr(client, "client", client)


def _chat_messages(messages):
    sanitized = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role in {"system", "user", "assistant"} and content is not None:
            sanitized.append({"role": role, "content": content})
    return sanitized


def _anthropic_messages(messages):
    system_parts = []
    chat_messages = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if content is None:
            continue
        if role == "system":
            system_parts.append(content)
        elif role in {"user", "assistant"}:
            chat_messages.append({"role": role, "content": content})

    system = "\n\n".join(system_parts) if system_parts else None
    return system, chat_messages


def _gemini_messages(messages):
    system_parts = []
    contents = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if content is None:
            continue
        if role == "system":
            system_parts.append(content)
        elif role in {"user", "assistant"}:
            contents.append({
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": content}],
            })

    system_instruction = None
    if system_parts:
        system_instruction = {"parts": [{"text": "\n\n".join(system_parts)}]}
    return system_instruction, contents


def is_exhausted_quota(error):
    """Billing exhaustion cannot recover through throttling or retries."""
    text = str(error).lower()
    return any(code in text for code in (
        "credit_balance_exhausted", "insufficient_quota", "no credits remaining",
        # Anthropic's current wording (seen 2026-09-18): "Your credit balance is too low
        # to access the Anthropic API."
        "credit balance is too low",
        # Google's wording (429 RESOURCE_EXHAUSTED, seen 2026-09-18): "Your prepayment
        # credits are depleted."
        "prepayment credits are depleted",
    ))


def call_llm(client, model, temperature, messages, max_retries=3, reasoning_effort="medium"):
    """
    Call LLM with retry logic and provider-specific message adaptation.

    Args:
        client: LLMClient wrapper or OpenAI-compatible client instance
        model: Repo model slug
        temperature: Temperature setting
        messages: Conversation messages
        max_retries: Maximum number of retry attempts (default: 3)
        reasoning_effort: Reasoning effort level for OpenRouter models that support it

    Returns:
        dict: Structured response with content, reasoning, and usage data
    """
    plan = getattr(client, "request_plan", None)
    try:
        return _dispatch_llm(client, model, temperature, messages, max_retries, reasoning_effort, plan)
    except Exception as error:
        if plan is None or isinstance(error, LLMRequestError):
            raise
        usage = _request_usage({}, plan, None)
        usage.update(outcome="error", error_type=type(error).__name__, status_code=getattr(error, "status_code", getattr(error, "code", None)))
        message = _public_error(error, plan)
        raise LLMRequestError(message, usage) from None


def _dispatch_llm(client, model, temperature, messages, max_retries, reasoning_effort, request_plan):
    provider, api_client = _unwrap_client(client)
    if request_plan is not None and provider != request_plan.provider:
        raise LLMSettingsError("Provider changed after request planning")
    if request_plan is not None:
        endpoint = api_client["base_url"] if provider in ("google", "vertex") else str(api_client.base_url)
        if endpoint.rstrip("/") != request_plan.as_dict()["endpoint"].rstrip("/"):
            raise LLMSettingsError("Endpoint changed after request planning")
    extra = {"request_plan": request_plan} if request_plan is not None else {}
    if provider == "anthropic":
        return _call_anthropic(
            api_client,
            resolve_model_for_provider(client, model),
            temperature,
            messages,
            max_retries,
            **extra,
        )
    if provider in ("google", "vertex"):
        return _call_gemini(
            api_client,
            resolve_model_for_provider(client, model),
            temperature,
            messages,
            max_retries,
            **extra,
        )
    return _call_openai_compatible(
        provider,
        api_client,
        resolve_model_for_provider(client, model),
        temperature,
        messages,
        max_retries,
        reasoning_effort,
        **extra,
    )


def _call_openai_compatible(
    provider,
    client,
    provider_model,
    temperature,
    messages,
    max_retries,
    reasoning_effort,
    request_plan=None,
):
    # Pinned OpenRouter calls wait out capacity errors inside the call (rule B below).
    transport = _OpenRouterTransport(request_plan) if request_plan is not None and provider == "openrouter" else None
    for attempt in range(max_retries):
        try:
            request_params = {
                "model": provider_model,
                "messages": _chat_messages(messages),
            }
            if request_plan is None and _supports_custom_temperature(provider, provider_model):
                request_params["temperature"] = temperature
            if request_plan is None and _supports_reasoning_effort(provider, provider_model):
                request_params["reasoning_effort"] = _direct_openai_reasoning_effort()

            if request_plan is None and provider == "openrouter" and OPENROUTER_MAX_TOKENS:
                request_params["max_tokens"] = int(OPENROUTER_MAX_TOKENS)

            # OpenRouter-only extension. Direct OpenAI calls use standard OpenAI params.
            # OPENROUTER_REASONING_EFFORT=none disables the extra reasoning body
            # for low-budget runs where short direct answers are sufficient.
            active_reasoning_effort = (
                OPENROUTER_REASONING_EFFORT
                if OPENROUTER_REASONING_EFFORT
                else reasoning_effort
            )
            if isinstance(active_reasoning_effort, str) and active_reasoning_effort.lower() in {"", "none", "false", "0", "off"}:
                active_reasoning_effort = None

            models_without_reasoning = ["openai/", "meta-llama/"]
            if (
                provider == "openrouter"
                and active_reasoning_effort
                and not any(provider_model.startswith(prefix) for prefix in models_without_reasoning)
            ):
                request_params["extra_body"] = {
                    "reasoning": {
                        "effort": active_reasoning_effort
                    }
                }

            if request_plan is not None:
                request_params = {
                    "model": provider_model,
                    "messages": _chat_messages(messages),
                    "extra_body": request_plan.parameters,
                }

            if transport is not None:
                response = transport.create(client, request_params)
            else:
                response = client.chat.completions.create(**request_params)

            content = response.choices[0].message.content if response.choices else None
            # Anthropic models answered "" or whitespace on the old direct path too, which
            # stripped text and resent; Nano's old path accepted whitespace as is.
            resend_empty = transport is not None and request_plan.provider_model.startswith("anthropic/")
            if not content or (resend_empty and not content.strip()):
                if request_plan is not None:
                    usage = _openai_usage(provider, response, request_plan)
                    if transport is not None:
                        transport.record(usage)
                        check_response_model(usage, request_plan)
                    if resend_empty and attempt < max_retries - 1:
                        wait_time = (2 ** attempt) + random.uniform(0, 1)
                        print(f"⚠️  Empty response. Waiting {wait_time:.2f}s before retry {attempt + 1}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    raise LLMRequestError("Empty response from LLM", usage)
                raise ValueError("Empty response from LLM")

            reasoning = None
            msg = response.choices[0].message

            if hasattr(msg, "reasoning") and msg.reasoning:
                reasoning = msg.reasoning

            if reasoning is None and hasattr(msg, "reasoning_details") and msg.reasoning_details:
                reasoning_texts = []
                for detail in msg.reasoning_details:
                    if isinstance(detail, dict) and detail.get("type") == "reasoning.text":
                        text = detail.get("text", "")
                        if text:
                            reasoning_texts.append(text)
                if reasoning_texts:
                    reasoning = "\n".join(reasoning_texts)

            if reasoning is None and hasattr(msg, "model_extra") and msg.model_extra:
                extra = msg.model_extra
                if "reasoning" in extra and extra["reasoning"]:
                    reasoning = extra["reasoning"]
                elif "reasoning_details" in extra and extra["reasoning_details"]:
                    reasoning_texts = []
                    for detail in extra["reasoning_details"]:
                        if isinstance(detail, dict) and detail.get("type") == "reasoning.text":
                            text = detail.get("text", "")
                            if text:
                                reasoning_texts.append(text)
                    if reasoning_texts:
                        reasoning = "\n".join(reasoning_texts)

            if reasoning is None and hasattr(response, "usage"):
                reasoning_tokens = _reasoning_token_count(response.usage)

                if reasoning_tokens and reasoning_tokens > 0:
                    reasoning = f"[{reasoning_tokens} reasoning tokens used, but content encrypted by provider]"

            usage = _openai_usage(provider, response, request_plan)
            if request_plan is not None:
                if transport is not None:
                    transport.record(usage)
                check_response_model(usage, request_plan)
                _raise_if_incomplete(usage)
            return {
                # The old direct Anthropic path stripped text (_anthropic_text).
                "content": content.strip() if resend_empty else content,
                "reasoning": reasoning,
                "usage": usage
            }

        except RateLimitError as e:
            if is_exhausted_quota(e):
                raise
            wait_time = (2 ** attempt) + random.uniform(0, 1)
            if attempt < max_retries - 1:
                print(f"⚠️  Rate limit hit. Waiting {wait_time:.2f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
                continue
            print(f"❌ Rate limit error after {max_retries} attempts: {_public_error(e, request_plan)}")
            raise

        except APIConnectionError as e:
            wait_time = (2 ** attempt) + random.uniform(0, 1)
            if attempt < max_retries - 1:
                print(f"⚠️  Connection error. Waiting {wait_time:.2f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
                continue
            print(f"❌ Connection error after {max_retries} attempts: {_public_error(e, request_plan)}")
            raise

        except APIError as e:
            if e.status_code and e.status_code >= 500:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                if attempt < max_retries - 1:
                    print(f"⚠️  Server error ({e.status_code}). Waiting {wait_time:.2f}s before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                print(f"❌ Server error after {max_retries} attempts: {_public_error(e, request_plan)}")
                raise
            print(f"❌ Client error ({e.status_code}): {_public_error(e, request_plan)}")
            raise

        except Exception as e:
            print(f"❌ Unexpected error in LLM call: {_public_error(e, request_plan)}")
            raise

    raise Exception(f"Failed to get LLM response after {max_retries} attempts")


def _openai_usage(provider, response, request_plan):
    usage = None
    if hasattr(response, "usage"):
        usage = {
            "input_tokens": getattr(response.usage, "prompt_tokens", None),
            "output_tokens": getattr(response.usage, "completion_tokens", None),
            "reasoning_tokens": _reasoning_token_count(response.usage),
        }
    choice = response.choices[0] if response.choices else None
    usage = _request_usage(usage, request_plan, getattr(choice, "finish_reason", None))
    if request_plan is not None:
        if choice is not None and getattr(choice.message, "refusal", None):
            usage["outcome"] = "blocked"
        usage["response_model"] = getattr(response, "model", None)
        usage["response_id"] = getattr(response, "id", None)
        if provider == "openrouter":
            usage["response_provider"] = (getattr(response, "model_extra", None) or {}).get("provider")
    return usage


INCOMPLETE_OUTCOMES = frozenset({"truncated", "blocked"})


def _raise_if_incomplete(usage):
    """A pinned call fails on a cut-off or blocked answer instead of passing part of one on."""
    if usage["outcome"] in INCOMPLETE_OUTCOMES:
        raise LLMRequestError(f"Incomplete response from LLM: {usage['outcome']}", usage)


# Total time one pinned OpenRouter call may spend waiting out capacity errors.
OPENROUTER_TRANSIENT_WAIT_BUDGET_S = 1200
# Retry-After 0 (or a fraction of a second) never uses up the budget, so cap those retries.
OPENROUTER_MAX_SHORT_WAIT_RETRIES = 10


class _OpenRouterTransport:
    """Resend a pinned OpenRouter request through transient capacity errors.

    Transient: 402 in_flight_budget_exhausted (OpenRouter's hold on credit for requests
    still in flight), 429, 5xx, connection errors and timeouts, and an HTTP 200 body
    that carries a 429/5xx error instead of an answer. Waits follow Retry-After exactly,
    else min(60, 5 * 2**k) + jitter, until OPENROUTER_TRANSIENT_WAIT_BUDGET_S is spent.
    This transport owns every retry: the SDK's own retries are switched off.
    """

    def __init__(self, request_plan):
        self.request_plan = request_plan
        self.waited = 0.0
        self.retries = 0
        self.short_waits = 0
        self.errors = []

    def create(self, client, request_params):
        # The SDK would otherwise retry twice on its own, outside this budget and record.
        client = client.with_options(max_retries=0)
        while True:
            try:
                raw = client.chat.completions.with_raw_response.create(**request_params)
                response = raw.parse()
            except Exception as error:
                usage = _request_usage({}, self.request_plan, None)
                usage.update(outcome="error", error_type=type(error).__name__, status_code=getattr(error, "status_code", None))
                message = _public_error(error, self.request_plan)
                label = _transient_openrouter_error(error)
                if label is None:
                    if not self.errors:
                        raise
                    raise LLMRequestError(message, self.record(usage)) from None
                headers = getattr(getattr(error, "response", None), "headers", None) or {}
                self._wait_or_raise(label, _retry_after_seconds(headers.get("retry-after")), message, usage)
                continue
            error = _body_error(response)
            if error is None:
                return response
            usage = self.record(_openai_usage("openrouter", response, self.request_plan))
            if usage.get("response_provider") is not None or usage.get("response_model") is not None:
                _check_body_error_identity(usage, self.request_plan)
            code = _int_or_zero(error.get("code"))
            usage.update(outcome="error", status_code=code)
            message = f"OpenRouter returned error {code} in an HTTP 200 body"
            if is_exhausted_quota(error.get("message")) or not (code == 429 or code >= 500):
                raise LLMRequestError(message, usage)
            self._wait_or_raise(str(code), _retry_after_seconds(raw.headers.get("retry-after")), message, usage)

    def _wait_or_raise(self, label, retry_after, message, usage):
        self.errors.append(label)
        if retry_after is None:
            retry_after = min(60, 5 * 2 ** self.retries) + random.uniform(0, 1)
        short = retry_after < 1
        if (self.waited + retry_after > OPENROUTER_TRANSIENT_WAIT_BUDGET_S
                or (short and self.short_waits >= OPENROUTER_MAX_SHORT_WAIT_RETRIES)):
            raise LLMRequestError(message, self.record(usage))
        print(f"⚠️  OpenRouter transient error ({label}). Waiting {retry_after:.2f}s "
              f"(retry {self.retries + 1}, {self.waited:.0f}s of {OPENROUTER_TRANSIENT_WAIT_BUDGET_S}s used)...")
        time.sleep(retry_after)
        self.waited += retry_after
        self.retries += 1
        self.short_waits += short

    def record(self, usage):
        """Add transient-retry provenance to ``usage``; untouched when none happened."""
        if self.errors:
            usage["transport_retries"] = self.retries
            usage["transport_errors"] = list(self.errors)
        return usage


def _check_body_error_identity(usage, request_plan):
    """An error body that names a host or model other than the pinned one fails at once.

    Like ``check_response_model``, but checks only the fields the body carries.
    """
    upstream = request_plan.as_dict().get("policy", {}).get("upstream")
    if upstream is None:
        return
    host, got = usage.get("response_provider"), usage.get("response_model")
    if host is not None and _provider_slug(host) != upstream:
        usage["outcome"] = "provider_mismatch"
        raise LLMRequestError(f"Pinned OpenRouter host {upstream!r} but {host!r} answered", usage)
    if got is not None and got != request_plan.provider_model:
        usage["outcome"] = "model_mismatch"
        raise LLMRequestError(f"Requested {request_plan.provider_model!r} but the provider answered with {got!r}", usage)


def _transient_openrouter_error(error):
    """Short label for a transient OpenRouter failure, or None when it must fail at once."""
    if is_exhausted_quota(error):
        return None
    if isinstance(error, APIConnectionError):  # includes APITimeoutError
        return type(error).__name__
    status = getattr(error, "status_code", None)
    if status == 402:
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            body = body.get("error", body)
        metadata = body.get("metadata") if isinstance(body, dict) else None
        reason = metadata.get("reason") if isinstance(metadata, dict) else None
        return "402 in_flight_budget_exhausted" if reason == "in_flight_budget_exhausted" else None
    if status == 429 or (isinstance(status, int) and status >= 500):
        return str(status)
    return None


def _body_error(response):
    """The error object OpenRouter put in an HTTP 200 body (top level or first choice), if any."""
    choice = response.choices[0] if response.choices else None
    for holder in (response, choice):
        error = (getattr(holder, "model_extra", None) or {}).get("error")
        if isinstance(error, dict):
            return error
    return None


def _int_or_zero(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _retry_after_seconds(value):
    """Retry-After as seconds to wait: a number of seconds or an HTTP date."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            return None
        return max(0.0, when.timestamp() - time.time())
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _supports_custom_temperature(provider, provider_model):
    if provider != "openai":
        return True
    # Direct OpenAI GPT-5 family Chat Completions currently accepts only the
    # default temperature, so omit the parameter rather than sending 0.8.
    return not provider_model.startswith("gpt-5")


def _supports_reasoning_effort(provider, provider_model):
    return provider == "openai" and provider_model.startswith("gpt-5")


def _direct_openai_reasoning_effort():
    return _env("OPENAI_REASONING_EFFORT") or "minimal"


def _anthropic_supports_temperature(provider_model):
    # Opus 4.7 and later reject explicit temperature; omit when calling them.
    if provider_model.startswith("claude-opus-4-7") or provider_model.startswith("claude-opus-4-8"):
        return False
    return True


def _call_anthropic(client, provider_model, temperature, messages, max_retries, request_plan=None):
    if anthropic is None:
        raise RuntimeError(
            "The anthropic package is not installed. Run: pip install -r requirements.txt"
        )

    max_tokens = request_plan.parameters["max_tokens"] if request_plan is not None else int(_env("ANTHROPIC_MAX_TOKENS") or "1024")
    system, chat_messages = _anthropic_messages(messages)

    for attempt in range(max_retries):
        try:
            request_params = {
                "model": provider_model,
                "messages": chat_messages,
                "max_tokens": max_tokens,
            }
            if _anthropic_supports_temperature(provider_model):
                request_params["temperature"] = temperature
            if system:
                request_params["system"] = system

            if request_plan is not None:
                request_params.pop("temperature", None)
                parameters = request_plan.parameters
                parameters.pop("max_tokens")
                request_params["extra_body"] = parameters
                # A large output ceiling makes the Anthropic SDK estimate that
                # a non-streaming call may exceed ten minutes and reject it
                # locally unless a timeout is explicit. This matches the
                # transport timeout exercised by the September 8 pilot; it
                # does not alter the provider request body or model condition.
                request_params["timeout"] = 1200.0

            response = client.messages.create(**request_params)
            content = _anthropic_text(response)
            usage = None
            if hasattr(response, "usage") and response.usage:
                usage = {
                    "input_tokens": getattr(response.usage, "input_tokens", None),
                    "output_tokens": getattr(response.usage, "output_tokens", None),
                    "reasoning_tokens": _reasoning_token_count(response.usage),
                }

            usage = _request_usage(usage, request_plan, getattr(response, "stop_reason", None))
            if request_plan is not None:
                usage["response_model"] = getattr(response, "model", None)
                usage["response_id"] = getattr(response, "id", None)
                check_response_model(usage, request_plan)
                if content:
                    _raise_if_incomplete(usage)
            if not content:
                if request_plan is not None:
                    raise LLMRequestError("Empty response from LLM", usage)
                raise ValueError("Empty response from LLM")
            return {
                "content": content,
                "reasoning": None,
                "usage": usage,
            }

        except Exception as e:
            if _should_retry_anthropic(e) and attempt < max_retries - 1:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"⚠️  Anthropic API retryable error. Waiting {wait_time:.2f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
                continue
            print(f"❌ Anthropic API error: {_public_error(e, request_plan)}")
            raise

    raise Exception(f"Failed to get LLM response after {max_retries} attempts")


def _anthropic_text(response):
    texts = []
    for block in getattr(response, "content", []) or []:
        if isinstance(block, dict):
            if block.get("type") == "text" and block.get("text"):
                texts.append(block["text"])
        elif getattr(block, "type", None) == "text" and getattr(block, "text", None):
            texts.append(block.text)
    return "\n".join(texts).strip()


def _should_retry_anthropic(error):
    name = type(error).__name__
    status_code = getattr(error, "status_code", None)
    return (
        name in {"RateLimitError", "APIConnectionError", "APITimeoutError"}
        or (status_code is not None and status_code >= 500)
        # Stochastic refusals surface as empty content (no text blocks); at
        # nonzero temperature a retry usually succeeds, so don't kill the run.
        or (isinstance(error, ValueError) and "Empty response" in str(error))
    )


GEMINI_OVERLOAD_EXTRA_ATTEMPTS = 9


def _call_gemini(client, provider_model, temperature, messages, max_retries, request_plan=None):
    api_key = client["api_key"]
    base_url = client["base_url"].rstrip("/")
    system_instruction, contents = _gemini_messages(messages)
    if not contents:
        raise ValueError("No user/assistant messages available for Gemini call.")

    generation_config = {}
    if _gemini_supports_temperature(provider_model):
        generation_config["temperature"] = temperature
    payload = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_instruction:
        payload["system_instruction"] = system_instruction

    thinking_level = _env("GEMINI_THINKING_LEVEL")
    if thinking_level:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking_level}

    if request_plan is not None:
        payload["generationConfig"] = request_plan.parameters

    url = f"{base_url}/models/{provider_model}:generateContent"

    # A 503 means the model is overloaded, not that the request is wrong: wait it
    # out (up to GEMINI_OVERLOAD_EXTRA_ATTEMPTS more tries, waits capped at 60 s)
    # rather than record a failed call.
    total_attempts = max_retries + GEMINI_OVERLOAD_EXTRA_ATTEMPTS
    for attempt in range(total_attempts):
        try:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            with urllib.request.urlopen(
                request,
                timeout=_gemini_request_timeout_seconds(),
            ) as response:
                response_data = json.loads(response.read().decode("utf-8"))

            content = _gemini_text(response_data)
            candidates = response_data.get("candidates") or [{}]
            usage = _request_usage(_gemini_usage(response_data), request_plan, candidates[0].get("finishReason"))
            if request_plan is not None:
                block_reason = (response_data.get("promptFeedback") or {}).get("blockReason")
                usage["prompt_block_reason"] = block_reason
                if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
                    usage["outcome"] = "blocked"
            if not content:
                if request_plan is not None:
                    raise LLMRequestError("Empty response from Gemini", usage)
                raise ValueError(f"Empty response from Gemini: {_gemini_finish_reason(response_data)}")

            if request_plan is not None:
                usage["response_model"] = response_data.get("modelVersion")
                usage["response_id"] = response_data.get("responseId")
                check_response_model(usage, request_plan)
                _raise_if_incomplete(usage)
            return {
                "content": content,
                "reasoning": None,
                "usage": usage,
            }

        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            attempt_limit = total_attempts if e.code == 503 else max_retries
            if _should_retry_gemini_http(e.code) and attempt < attempt_limit - 1:
                wait_time = min(60, 2 ** attempt) + random.uniform(0, 1)
                print(f"⚠️  Gemini API retryable error ({e.code}). Waiting {wait_time:.2f}s before retry {attempt + 1}/{attempt_limit}...")
                time.sleep(wait_time)
                continue
            public_body = _redact_error_message(body) if request_plan is not None else _redact_gemini_error(body)
            print(f"❌ Gemini API error ({e.code}): {public_body}")
            if request_plan is not None:
                usage = _request_usage({}, request_plan, None)
                usage.update(outcome="error", error_type=type(e).__name__, status_code=e.code)
                raise LLMRequestError(f"Gemini API error ({e.code}): {public_body}", usage) from None
            raise

        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"⚠️  Gemini connection error. Waiting {wait_time:.2f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
                continue
            print(f"❌ Gemini connection error after {max_retries} attempts: {_public_error(e, request_plan)}")
            raise

    raise Exception(f"Failed to get Gemini response after {max_retries} attempts")


def _gemini_supports_temperature(provider_model):
    """Return whether the direct GenerateContent endpoint accepts temperature.

    The 3.6+ Flash line accepts temperature but ignores it (probe 2026-09-04:
    gemini-3.6-flash returned 5/5 distinct outputs at temperature 0), so we
    omit it there and record temperature_sent=false. Keep the historical
    parameter for earlier models so existing experiments remain unchanged.
    """
    return provider_model not in _GEMINI_TEMPERATURE_IGNORED


_GEMINI_TEMPERATURE_IGNORED = frozenset({"gemini-3.6-flash", "gemini-3.7-flash"})


def _gemini_request_timeout_seconds():
    raw_value = _env("GEMINI_REQUEST_TIMEOUT_SECONDS")
    if not raw_value:
        return 120.0
    try:
        timeout = float(raw_value)
    except ValueError as error:
        raise RuntimeError(
            "GEMINI_REQUEST_TIMEOUT_SECONDS must be a positive number"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError(
            "GEMINI_REQUEST_TIMEOUT_SECONDS must be a positive number"
        )
    return timeout


def _gemini_text(response_data):
    texts = []
    for candidate in response_data.get("candidates", []) or []:
        for part in (candidate.get("content") or {}).get("parts", []) or []:
            text = part.get("text")
            if text:
                texts.append(text)
    return "\n".join(texts).strip()


def _gemini_finish_reason(response_data):
    reasons = []
    for candidate in response_data.get("candidates", []) or []:
        reason = candidate.get("finishReason")
        if reason:
            reasons.append(reason)
    prompt_feedback = response_data.get("promptFeedback")
    if prompt_feedback:
        reasons.append(f"promptFeedback={prompt_feedback}")
    return ", ".join(reasons) or "unknown finish reason"


def _gemini_usage(response_data):
    usage = response_data.get("usageMetadata")
    if not usage:
        return None
    return {
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "reasoning_tokens": usage.get("thoughtsTokenCount"),
    }


class LLMRequestError(ValueError):
    """A provider failure with a non-secret request/outcome record."""

    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage


def _public_error(error, request_plan):
    if request_plan is None:
        return str(error)
    return f"{type(error).__name__}: {_redact_error_message(str(error))}"


def _redact_error_message(message):
    # Preserve rejected parameter names and vendor explanations, never credentials.
    secrets = {
        value for name, value in os.environ.items()
        if value and name.upper().endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD"))
    }
    secrets.update(filter(None, (
        OPENROUTER_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY,
        GEMINI_API_KEY, TOGETHER_API_KEY,
    )))
    for secret in sorted(secrets, key=len, reverse=True):
        message = message.replace(secret, "[REDACTED]")
    message = re.sub(
        r"(?i)(\b(?:authorization|x-api-key|x-goog-api-key|api[_-]?key|access[_-]?token|key)"
        r"[\"']?\s*[:=]\s*[\"']?)(?:Bearer\s+)?[^\s\"',;&}\]]+",
        r"\1[REDACTED]", message,
    )
    message = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED]", message)
    message = re.sub(r"\b(?:sk-[A-Za-z0-9_-]+|hf_[A-Za-z0-9]+|AIza[A-Za-z0-9_-]+)\b", "[REDACTED]", message)
    return message


def _reasoning_token_count(usage):
    def value(record, key):
        return record.get(key) if isinstance(record, dict) else getattr(record, key, None)

    for key in ("reasoning_tokens", "thinking_tokens"):
        count = value(usage, key)
        if count is not None:
            return count
    for key in ("completion_tokens_details", "output_tokens_details"):
        for token_key in ("reasoning_tokens", "thinking_tokens"):
            count = value(value(usage, key), token_key)
            if count is not None:
                return count
    return None


def _request_usage(usage, request_plan, finish_reason):
    if request_plan is None:
        return usage
    outcome = "unknown"
    if finish_reason in {"stop", "end_turn", "stop_sequence", "STOP"}:
        outcome = "complete"
    elif finish_reason in {"length", "max_tokens", "MAX_TOKENS"}:
        outcome = "truncated"
    elif finish_reason in {"content_filter", "refusal", "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"}:
        outcome = "blocked"
    result = {"input_tokens": None, "output_tokens": None, "reasoning_tokens": None, **(usage or {})}
    result.update(request_settings=request_plan.as_dict(), finish_reason=finish_reason, outcome=outcome)
    return result


def _should_retry_gemini_http(status_code):
    return status_code in {408, 409, 429} or status_code >= 500


def _redact_gemini_error(body):
    return re.sub(r"(AIza|AIzaSy)[A-Za-z0-9_\\-]+", "[redacted-google-api-key]", body)


def print_simulation_header(game, num_turns, num_agents, memory_capacity, agent_biases):
    """Print simulation configuration header"""
    print("=" * 80)
    print(f"SIMULATION: {game.__class__.__name__}")
    print("=" * 80)
    print(f"Number of rounds: {num_turns}")
    print(f"Number of agents: {num_agents}")
    print(f"Memory capacity: {memory_capacity}")
    if agent_biases:
        print(f"Agent biases: {agent_biases}")
    if num_agents == 2:
        print("Role swapping: ENABLED (agents alternate roles each round)")
    else:
        print("Pairing mode: FULL-POOL RANDOM DYADS (role repeats allowed)")
    print("-" * 80)
