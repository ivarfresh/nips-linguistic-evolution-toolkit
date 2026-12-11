"""Frozen-myth ablation launcher: plan and audit on fake finals (no network, no paid calls)."""

from __future__ import annotations

import copy
import json

import pytest

from scripts.run_frozen_myth_ablation import (
    EXPECTED_POLICIES,
    GAME_PARAMS,
    GEMINI,
    NANO,
    OUTPUT,
    PARTNER_HEADER,
    SET_SPECS,
    SONNET,
    AuditError,
    ErroredCall,
    audit_final,
    check_profiles_match_replay,
    frozen_cost_from_full,
    full_final_path,
    plan,
)

LATER = (
    PARTNER_HEADER + "\n{other_agent_myth}\n\nWrite your own myth. Use the myth you wrote in the previous "
    "round as inspiration, but adapt it in your own way.\n\nWrite 200 words. Format exactly:\nMyth: [your story here].\n"
)
ROUND1 = "Write a 200-word myth about anything."
PROVIDER_MODEL = {SONNET: SONNET, NANO: NANO, GEMINI: "gemini-3.7-flash"}
HOST = {SONNET: "Amazon Bedrock", NANO: "Azure", GEMINI: None}


def _plan(model):
    return {"model": model, "provider": EXPECTED_POLICIES[model]["provider"], "provider_model": PROVIDER_MODEL[model],
            "policy": EXPECTED_POLICIES[model], "parameters": {}}


def _usage(plan, response_model=None, host="default"):
    model = plan["model"]
    return {"input_tokens": 1000, "output_tokens": 500, "reasoning_tokens": 100, "request_settings": plan,
            "finish_reason": "stop", "outcome": "complete",
            "response_model": response_model or PROVIDER_MODEL[model],
            "response_provider": HOST[model] if host == "default" else host}


def make_final(order=("myth", "game"), models=(SONNET, NANO)):
    aids = ["Agent_1", "Agent_2"]
    plans = {aid: _plan(m) for aid, m in zip(aids, models)}
    first = {aid: f"Myth: first story by {aid}.\n\nIt stays the same." for aid in aids}
    frozen_prompt = {aid: LATER.format(other_agent_myth=first[aids[1 - i]]).lstrip() for i, aid in enumerate(aids)}
    history = []
    for r in range(1, 11):
        entry = {"round": r, "balances": {"Agent_1": 30, "Agent_2": 40}, "myths": dict(first), "myth_responses": {}}
        for aid in aids:
            if r == 1:
                entry["myth_responses"][aid] = {"content": first[aid], "usage": {}, "response_source": "llm"}
            else:
                entry["myth_responses"][aid] = {"content": first[aid], "usage": None,
                                                "response_source": "frozen_no_call", "frozen_from_round": 1}
        history.append(entry)

    agents = {}
    for aid in aids:
        p = plans[aid]
        events = []

        def myth_event(r):
            if r == 1:
                return {"metadata": {"round": 1, "task": "myth"}, "prompt": ROUND1,
                        "messages_sent": [{"role": "system", "content": "s"}, {"role": "user", "content": ROUND1}],
                        "response": {"content": first[aid], "usage": _usage(p), "response_source": "llm"}}
            return {"metadata": {"round": r, "task": "myth", "frozen_from_round": 1}, "prompt": frozen_prompt[aid],
                    "messages_sent": [{"role": "system", "content": "s"}, {"role": "user", "content": frozen_prompt[aid]}],
                    "response": {"content": first[aid], "usage": None, "response_source": "frozen_no_call"}}

        def game_event(r):
            memory = [{"role": "system", "content": "s"}]
            if r >= 2:
                memory += [{"role": "user", "content": frozen_prompt[aid]}, {"role": "assistant", "content": first[aid]}]
            memory.append({"role": "user", "content": f"Round {r}: How much do you send?"})
            return {"metadata": {"round": r, "task": "game"}, "prompt": memory[-1]["content"], "messages_sent": memory,
                    "response": {"content": '{"send": 3}', "usage": _usage(p), "response_source": "llm"}}

        for r in range(1, 11):
            for task in order:
                events.append(myth_event(r) if task == "myth" else game_event(r))
        for i, ev in enumerate(events, 1):
            ev["interaction_index"] = i
        agents[aid] = {"model": p["model"], "interaction_history": events}

    d = {
        "run_metadata": {"myth_freeze_after_first": True,
                         "experiment_condition": {"protocol": {"myth": {"freeze_after_first": True}}}},
        "conversation_history": history,
        "agents": agents,
    }
    return d, plans


def _myth_events(d, aid):
    return [e for e in d["agents"][aid]["interaction_history"] if e["metadata"]["task"] == "myth"]


def _game_events(d, aid):
    return [e for e in d["agents"][aid]["interaction_history"] if e["metadata"]["task"] == "game"]


# ---------------------------------------------------------------- plan


def test_plan_validates_44_runs_against_write_only_and_full():
    jobs = plan()
    assert len(jobs) == 44
    per_set = {}
    for set_name, _, combo, out_path, _, _, _ in jobs:
        per_set.setdefault(set_name, []).append(combo["replicate_id"])
        assert f"/noise_experiments/{OUTPUT}/{set_name}/" in str(out_path)
        assert combo["myth_freeze_after_first"] is True
        assert combo["game_params_name"] == GAME_PARAMS
    assert {s: sorted(r) for s, r in per_set.items()} == {s[0]: s[5] for s in SET_SPECS}


def test_config_profiles_match_replay_profiles():
    check_profiles_match_replay()


# ---------------------------------------------------------------- audit: accepts


@pytest.mark.parametrize("order", [("myth", "game"), ("game", "myth")])
@pytest.mark.parametrize("models", [(SONNET, NANO), (GEMINI, NANO), (SONNET, SONNET)])
def test_audit_accepts_valid_frozen_final(order, models):
    d, plans = make_final(order, models)
    stats = audit_final(d, plans, LATER)
    assert stats["calls"] == 2 * 11  # 10 game + 1 myth per agent
    assert stats["format_retries"] == 0


def test_audit_allows_a_round1_myth_format_retry():
    d, plans = make_final()
    hist = d["agents"]["Agent_1"]["interaction_history"]
    retry = copy.deepcopy(hist[0])
    retry["error"] = {"type": "InvalidMythResponseError", "message": "bad"}
    retry["response"]["content"] = "Round 1 send 3"
    hist.insert(0, retry)
    stats = audit_final(d, plans, LATER)
    assert stats["format_retries"] == 1


# ---------------------------------------------------------------- audit: rejects


def test_audit_rejects_second_real_myth_call():
    d, plans = make_final()
    ev = _myth_events(d, "Agent_1")[3]
    ev["response"] = {"content": "Myth: first story by Agent_1.\n\nIt stays the same.",
                      "usage": _usage(plans["Agent_1"]), "response_source": "llm"}
    ev["metadata"].pop("frozen_from_round")
    with pytest.raises(AuditError, match="real myth calls|frozen rounds"):
        audit_final(d, plans, LATER)


def test_audit_rejects_frozen_text_that_differs_from_first_myth():
    d, plans = make_final()
    _myth_events(d, "Agent_2")[5]["response"]["content"] = "Myth: a rewritten story."
    with pytest.raises(AuditError, match="frozen myth differs"):
        audit_final(d, plans, LATER)


def test_audit_rejects_conversation_history_myth_that_drifts():
    d, plans = make_final()
    d["conversation_history"][6]["myths"]["Agent_1"] = "Myth: drifted."
    with pytest.raises(AuditError, match="conversation_history myth differs"):
        audit_final(d, plans, LATER)


def test_audit_rejects_frozen_prompt_showing_a_later_partner_myth():
    d, plans = make_final()
    ev = _myth_events(d, "Agent_1")[4]
    ev["prompt"] = LATER.format(other_agent_myth="Myth: partner's newer story.")
    with pytest.raises(AuditError, match="frozen prompt differs"):
        audit_final(d, plans, LATER)


def test_audit_rejects_usage_record_on_frozen_entry():
    d, plans = make_final()
    _myth_events(d, "Agent_1")[2]["response"]["usage"] = _usage(plans["Agent_1"])
    with pytest.raises(AuditError, match="usage record"):
        audit_final(d, plans, LATER)


def test_audit_rejects_missing_frozen_round():
    d, plans = make_final()
    hist = d["agents"]["Agent_2"]["interaction_history"]
    hist.remove(_myth_events(d, "Agent_2")[9])
    with pytest.raises(AuditError, match="frozen rounds"):
        audit_final(d, plans, LATER)


@pytest.mark.parametrize("aid,host", [("Agent_1", "Azure"), ("Agent_2", "Amazon Bedrock"), ("Agent_2", None)])
def test_audit_rejects_wrong_openrouter_host(aid, host):
    d, plans = make_final(models=(SONNET, NANO))
    _game_events(d, aid)[4]["response"]["usage"]["response_provider"] = host
    with pytest.raises(AuditError, match="response_provider"):
        audit_final(d, plans, LATER)


def test_audit_rejects_openrouter_model_substitution():
    d, plans = make_final(models=(SONNET, NANO))
    _game_events(d, "Agent_1")[0]["response"]["usage"]["response_model"] = "anthropic/claude-sonnet-4.6"
    with pytest.raises(AuditError, match="response_model"):
        audit_final(d, plans, LATER)


def test_audit_rejects_gemini_redirected_to_38():
    d, plans = make_final(models=(GEMINI, NANO))
    _game_events(d, "Agent_1")[2]["response"]["usage"]["response_model"] = "gemini-3.8-flash"
    with pytest.raises(AuditError, match="response_model"):
        audit_final(d, plans, LATER)


def test_audit_rejects_request_settings_that_differ_from_plan():
    d, plans = make_final()
    usage = _game_events(d, "Agent_2")[1]["response"]["usage"]
    usage["request_settings"] = {**usage["request_settings"], "policy": {**EXPECTED_POLICIES[NANO], "upstream": "openai"}}
    with pytest.raises(AuditError, match="request_settings"):
        audit_final(d, plans, LATER)


def test_audit_rejects_missing_freeze_metadata():
    d, plans = make_final()
    d["run_metadata"]["experiment_condition"]["protocol"]["myth"].pop("freeze_after_first")
    with pytest.raises(AuditError, match="freeze_after_first"):
        audit_final(d, plans, LATER)


def test_audit_rejects_memory_without_frozen_exchange():
    d, plans = make_final()
    for ev in _game_events(d, "Agent_1"):
        ev["messages_sent"] = [ev["messages_sent"][0], ev["messages_sent"][-1]]
    with pytest.raises(AuditError, match="frozen exchange"):
        audit_final(d, plans, LATER)


def test_audit_raises_errored_call_for_provider_failure():
    d, plans = make_final()
    _game_events(d, "Agent_1")[3]["error"] = {"type": "LLMRequestError", "message": "Azure overloaded"}
    with pytest.raises(ErroredCall):
        audit_final(d, plans, LATER)


# ---------------------------------------------------------------- estimate


def test_frozen_cost_counts_game_calls_and_first_myth_only():
    # A Full final: every round has a real myth call.
    d, plans = make_final(models=(SONNET, GEMINI))
    for aid in d["agents"]:
        for ev in _myth_events(d, aid):
            ev["response"] = {"content": "Myth: x", "usage": _usage(plans[aid]), "response_source": "llm"}
    frozen, full = frozen_cost_from_full(d)
    sonnet_call = (1000 * 3.0 + 500 * 15.0) / 1e6
    gemini_call = (1000 * 0.30 + (500 + 100) * 2.50) / 1e6  # Gemini thinking billed separately
    assert frozen[SONNET] == pytest.approx(11 * sonnet_call)
    assert full[SONNET] == pytest.approx(20 * sonnet_call)
    assert frozen[GEMINI] == pytest.approx(11 * gemini_call)


def test_full_final_path_requires_exactly_one_match(tmp_path):
    base = tmp_path / "mixed_model_dyads_20260917" / "mixed_dyad_myth_game_sonnet_gpt_n3" / "m" / "myth_game" / GAME_PARAMS
    base.mkdir(parents=True)
    final = base / "mixed_dyad_myth_game_sonnet_gpt_n3_000_neutral_rep00_memtest_memory_primary_anything.json"
    final.write_text(json.dumps({}))
    (base / (final.stem + ".results.json")).write_text("{}")
    assert full_final_path("mixed_dyad_myth_game_sonnet_gpt_n3", "mixed", 0, tmp_path) == final
    with pytest.raises(AssertionError):
        full_final_path("mixed_dyad_myth_game_sonnet_gpt_n3", "mixed", 2, tmp_path)


# ---------------------------------------------------------------- end to end (real frozen code path, mocked LLM)


def _fake_call_llm_for(plans):
    plan_by_model = {p["model"]: p for p in plans.values()}
    counter = {"myth": 0}

    def fake(client, model, temperature, messages):
        plan = plan_by_model[model]
        usage = {"input_tokens": 100, "output_tokens": 50, "reasoning_tokens": 10, "request_settings": plan,
                 "finish_reason": "stop", "outcome": "complete", "response_model": PROVIDER_MODEL[model],
                 "response_provider": HOST[model]}
        last = messages[-1]["content"]
        if "How much do you send" in last:
            content = '{"send": 3}'
        elif "How much do you return" in last:
            content = '{"return": 4}'
        else:
            counter["myth"] += 1
            content = (f"Myth: Story number {counter['myth']} of two rivers that shared their water.\n\n"
                       "Each season the villages honoured the covenant.")
        return {"content": content, "reasoning": None, "usage": usage}

    return fake


@pytest.mark.parametrize("set_name", ["frozen_dyad_myth_game_sonnet_gpt_n3", "frozen_dyad_game_myth_gemini_gpt_n3",
                                      "frozen_dyad_myth_game_sonnet_n5"])
def test_audit_accepts_output_of_real_frozen_run(set_name, tmp_path, monkeypatch):
    from unittest.mock import patch

    from experiments.run_noisy_batch import run_single_experiment
    from scripts.run_frozen_myth_ablation import _agent_plans
    from scripts.run_noisy_missing import check_existing_final

    job = next(j for j in plan() if j[0] == set_name)
    _, idx, combo, _, _, _, _ = job
    plans = _agent_plans(combo)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_DATASET_AUTO_UPLOAD", "0")
    monkeypatch.setenv("TRUST_BATCH_QUIET", "1")
    from types import SimpleNamespace

    def fake_client(model, request_plan=None):
        return SimpleNamespace(request_plan=request_plan, provider=request_plan.provider, client=None)

    with patch("src.simulation.create_llm_client", side_effect=fake_client), \
         patch("src.agents.call_llm", side_effect=_fake_call_llm_for(plans)):
        result = run_single_experiment(combo, set_name, idx, "frozen_test")
    assert result.get("success"), result.get("error")
    path = tmp_path / result["file_path"] if not str(result["file_path"]).startswith("/") else result["file_path"]
    d = json.loads(open(path, encoding="utf-8").read())
    check_existing_final(path, combo)
    stats = audit_final(d, plans, combo["myth_writing_later_rounds"])
    assert stats["calls"] == 2 * 11
    # The two partners wrote different first myths, and each frozen prompt shows the partner's.
    first = d["conversation_history"][0]["myths"]
    assert first["Agent_1"] != first["Agent_2"]
