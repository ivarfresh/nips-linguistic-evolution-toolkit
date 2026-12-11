"""Frozen-myth ablation (2026-12-11): each agent writes one myth, then re-inserts it.

No network: ``call_llm`` is patched with a fake that returns a distinct myth per
call and records every request.
"""

from __future__ import annotations

import hashlib
import json
import threading
from unittest.mock import patch

import pytest

from games.trust_game_noisy import TrustGameNoisy
from src.experiment_condition import build_condition
from src.myth_writer import MythWriter
from src.simulation import run_simulation

ROUND1_MYTH = "Write a 200-word myth. {topic_instruction}"
LATER_MYTH = (
    "Here is the myth the other agent wrote in the previous round:\n{other_agent_myth}\n\n"
    "Here is the myth you wrote in the previous round:\n{last_myth}\n\n"
    "Write a new myth."
)
ORDERS = [["myth", "game"], ["game", "myth"]]

# sha256 of every request (role + content of each message, in call order) that
# the flag-off runs below sent on the code at commit 7f572fca6, before the flag
# existed. Computed with this file's ``requests_digest`` against `git archive HEAD`.
BASELINE_DIGESTS = {
    "myth_game": "2a22eb46fdb6d68b5cdeda9fe93aa2904673b8d64f275c081dba307da65a53e3",
    "game_myth": "594fc70d8c0e93078cc1eb32009b1dd80cf4df133e748c7ee1ddfe63b35c6c7f",
}


# sha256 of conversation_history (all per-round records, incl. myth_exposures and
# myth_responses) of the same flag-off runs on commit 7f572fca6.
# The fake answers do not depend on task order, so both orders produce the same records.
BASELINE_RECORD_DIGESTS = {
    "myth_game": "76268ccfda29744edf9ea488d8d73a4b7cf05bfcbcd56bf47638e69e4eb86f17",
    "game_myth": "76268ccfda29744edf9ea488d8d73a4b7cf05bfcbcd56bf47638e69e4eb86f17",
}


class FakeLLM:
    """Distinct myth per myth call; fixed game decisions; records every request."""

    def __init__(self):
        self.calls = []
        self.myth_count = 0
        self.lock = threading.Lock()

    def __call__(self, client, model, temperature, messages):
        with self.lock:
            self.calls.append([{"role": m["role"], "content": m["content"]} for m in messages])
            last_user = messages[-1]["content"]
            usage = {"outcome": "complete", "finish_reason": "stop"}
            if "How much do you send?" in last_user:
                return {"content": '{"send": 3}', "reasoning": None, "usage": usage}
            if "How much do you return?" in last_user:
                return {"content": '{"return": 4}', "reasoning": None, "usage": usage}
            self.myth_count += 1
            return {
                "content": f"Myth: Story number {self.myth_count} of the river people.\n\nThey kept the covenant.",
                "reasoning": None,
                "usage": usage,
            }


def build_game():
    return TrustGameNoisy(
        endowment=5,
        multiplier=3,
        system_prompt_template="System endowment=${endowment} x{multiplier}",
        personas={a: {"description": "neutral", "system_addition": ""} for a in ("Agent_1", "Agent_2")},
        round1_investor_template="Round 1: You are the SENDER. You have ${endowment}. How much do you send? (0-{endowment})",
        round1_trustee_template="Round 1: You are the RECEIVER. Received ${received}. How much do you return? (0-{received})",
        later_investor_template="Round {turn}\nYou are the SENDER. Balance ${agent_balance}. How much do you send? (0-{endowment})",
        later_trustee_template="Round {turn}\nYou are the RECEIVER. Received ${received}. How much do you return? (0-{received})",
        game_prompt_addition="Take any myths written in this session into account when making your decision.",
        pairing_mode="fixed",
        pairing_seed=123,
        noise_seed=123,
    )


def run(order, memory_capacity=6, num_turns=5, chat_memory_mode="default", later_template=LATER_MYTH, **writer_kwargs):
    mw = MythWriter(
        myth_topic="anything",
        round1_template=ROUND1_MYTH,
        later_rounds_template=later_template,
        **writer_kwargs,
    )
    fake = FakeLLM()
    with patch("src.simulation.create_llm_client", return_value=object()), patch(
        "src.agents.call_llm", side_effect=fake
    ):
        sim = run_simulation(
            game=build_game(),
            model="openai/gpt-5-nano",
            temperature=0.8,
            num_turns=num_turns,
            num_agents=2,
            memory_capacity=memory_capacity,
            agent_biases="",
            myth_writer=mw,
            task_order=order,
            chat_memory_mode=chat_memory_mode,
        )
    return sim, fake


def requests_digest(order):
    # Myth calls run in a thread pool, so the global call order is not fixed:
    # digest each agent's ordered request log plus the multiset of all calls.
    sim, fake = run(order)
    per_agent = {
        aid: [[{"role": m["role"], "content": m["content"]} for m in ev["messages_sent"]] for ev in agent.interaction_history]
        for aid, agent in sorted(sim.agents.items())
    }
    payload = {"per_agent": per_agent, "calls": sorted(json.dumps(c, sort_keys=True) for c in fake.calls)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def records_digest(order):
    sim, _ = run(order)
    return hashlib.sha256(json.dumps(sim.conversation_history, sort_keys=True, default=str).encode()).hexdigest()


def first_myths(sim):
    return {aid: sim.conversation_history[0]["myth_responses"][aid]["content"] for aid in sim.agents}


def expected_frozen_prompt(own_first, partner_first):
    return LATER_MYTH.format(other_agent_myth=partner_first, last_myth=own_first).lstrip()


@pytest.mark.parametrize("order", ORDERS)
def test_only_first_myth_is_written_and_reinserted(order):
    sim, fake = run(order, num_turns=5, myth_freeze_after_first=True)
    myth_calls = [c for c in fake.calls if "How much" not in c[-1]["content"]]
    assert len(myth_calls) == 2
    assert all(c[-1]["content"].startswith("Write a 200-word myth.") for c in myth_calls)

    firsts = first_myths(sim)
    assert firsts["Agent_1"] != firsts["Agent_2"]
    for entry in sim.conversation_history:
        assert entry["myths"] == firsts
        for aid in sim.agents:
            record = entry["myth_responses"][aid]
            if entry["round"] == 1:
                assert record["response_source"] == "llm" and "frozen_from_round" not in record
            else:
                assert record == {
                    "content": firsts[aid],
                    "reasoning": None,
                    "usage": None,
                    "response_source": "frozen_no_call",
                    "frozen_from_round": 1,
                }

    for entry in sim.conversation_history:
        for aid in sim.agents:
            exposure = entry["myth_exposures"].get(aid)
            if entry["round"] == 1:
                assert exposure is None or "frozen_no_call" not in exposure
            else:
                assert exposure["frozen_no_call"] is True
                assert exposure["frozen_from_round"] == 1
                assert exposure["source_round"] == entry["round"] - 1

    for aid, agent in sim.agents.items():
        partner = "Agent_2" if aid == "Agent_1" else "Agent_1"
        prompt = expected_frozen_prompt(firsts[aid], firsts[partner])
        myth_events = [ev for ev in agent.interaction_history if ev["metadata"]["task"] == "myth"]
        assert len(myth_events) == 5
        for ev in myth_events[1:]:
            assert ev["prompt"] == prompt
            assert ev["response"]["response_source"] == "frozen_no_call"
            assert ev["response"]["usage"] is None
            assert ev["metadata"]["frozen_from_round"] == 1
            assert ev["messages_sent"][-1] == {"role": "user", "content": prompt}
        # Chat memory ends with the frozen exchange (game→myth) or the game after it.
        contents = [m["content"] for m in agent.messages]
        assert prompt in contents
        assert contents[contents.index(prompt) + 1] == firsts[aid]


@pytest.mark.parametrize("order", ORDERS)
def test_game_calls_see_same_memory_shape_as_full(order):
    frozen_sim, _ = run(order, num_turns=5, myth_freeze_after_first=True)
    full_sim, _ = run(order, num_turns=5)
    for aid in frozen_sim.agents:
        frozen_games = [ev for ev in frozen_sim.agents[aid].interaction_history if ev["metadata"]["task"] == "game"]
        full_games = [ev for ev in full_sim.agents[aid].interaction_history if ev["metadata"]["task"] == "game"]
        assert len(frozen_games) == len(full_games) == 5
        for fz, fl in zip(frozen_games, full_games):
            assert [m["role"] for m in fz["messages_sent"]] == [m["role"] for m in fl["messages_sent"]]
            # Game prompts are identical; only myth prompts/answers differ.
            fz_game = [m["content"] for m in fz["messages_sent"] if m["role"] == "user" and "How much" in m["content"]]
            fl_game = [m["content"] for m in fl["messages_sent"] if m["role"] == "user" and "How much" in m["content"]]
            assert fz_game == fl_game


@pytest.mark.parametrize("order", ORDERS)
def test_memory_truncation_applies_to_frozen_entries(order):
    frozen_sim, _ = run(order, memory_capacity=2, num_turns=4, myth_freeze_after_first=True)
    full_sim, _ = run(order, memory_capacity=2, num_turns=4)
    for aid, agent in frozen_sim.agents.items():
        full_events = full_sim.agents[aid].interaction_history
        assert [len(ev["messages_sent"]) for ev in agent.interaction_history] == [
            len(ev["messages_sent"]) for ev in full_events
        ]
        assert len(agent.messages) == len(full_sim.agents[aid].messages)
        # Window is full by the last round: system + 2 exchanges + pending prompt.
        last = agent.interaction_history[-1]["messages_sent"]
        assert len(last) == 2 * 2 + 2
        # The original round-1 myth exchange has been truncated away.
        assert not any(m["content"].startswith("Write a 200-word myth.") for m in last)


@pytest.mark.parametrize("order", ORDERS)
def test_real_memory_primary_template_and_mode(order):
    """The production sets: chat_memory_mode memory_primary, partner-only later template."""
    from pathlib import Path

    import yaml

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/experiments_noisy.yaml").read_text())
    template = config["prompt_templates"]["myth_writing_later_rounds_directive_memory_primary"]
    sim, fake = run(order, num_turns=4, chat_memory_mode="memory_primary", later_template=template,
                    myth_freeze_after_first=True)
    assert sum("How much" not in c[-1]["content"] for c in fake.calls) == 2
    firsts = first_myths(sim)
    for aid, agent in sim.agents.items():
        partner = "Agent_2" if aid == "Agent_1" else "Agent_1"
        prompt = template.format(other_agent_myth=firsts[partner]).lstrip()
        frozen_events = [ev for ev in agent.interaction_history if ev["metadata"].get("frozen_from_round")]
        assert len(frozen_events) == 3
        for ev in frozen_events:
            assert ev["prompt"] == prompt
        last_game = [ev for ev in agent.interaction_history if ev["metadata"]["task"] == "game"][-1]
        pairs = list(zip(last_game["messages_sent"][1:-1:2], last_game["messages_sent"][2:-1:2]))
        frozen_pairs = [(u, a) for u, a in pairs if u["content"] == prompt]
        assert frozen_pairs and all(a["content"] == firsts[aid] for _, a in frozen_pairs)


def test_flag_recorded_in_condition_and_metadata():
    sim, _ = run(["myth", "game"], num_turns=2, myth_freeze_after_first=True)
    assert sim.run_metadata["myth_freeze_after_first"] is True
    plain, _ = run(["myth", "game"], num_turns=2)
    assert "myth_freeze_after_first" not in plain.run_metadata

    game = TrustGameNoisy(endowment=5, multiplier=3)
    on = MythWriter("anything", ROUND1_MYTH, LATER_MYTH, myth_freeze_after_first=True)
    off = MythWriter("anything", ROUND1_MYTH, LATER_MYTH)
    cond_on = build_condition(game, on, {"llm_request": None}, {"task_order": ["myth", "game"]})
    cond_off = build_condition(game, off, {"llm_request": None}, {"task_order": ["myth", "game"]})
    assert cond_on["protocol"]["myth"]["freeze_after_first"] is True
    assert "freeze_after_first" not in cond_off["protocol"]["myth"]


@pytest.mark.parametrize("order", ORDERS)
def test_flag_off_requests_identical_to_pre_flag_code(order):
    key = "_".join(order)
    expected = BASELINE_DIGESTS[key]
    assert expected is not None, "baseline digest not recorded"
    assert requests_digest(order) == expected
    expected_records = BASELINE_RECORD_DIGESTS[key]
    assert expected_records is not None, "baseline record digest not recorded"
    assert records_digest(order) == expected_records
    # And passing the default explicitly changes nothing.
    sim_a, fake_a = run(order)
    sim_b, fake_b = run(order, myth_freeze_after_first=False)
    assert sorted(map(json.dumps, fake_a.calls)) == sorted(map(json.dumps, fake_b.calls))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"partner_myth_visibility": "none", "later_rounds_template": "Write a new myth."}, "partner_myth_visibility"),
        ({"board": "persistent", "later_rounds_template": "{myth_board}"}, "myth_board"),
        ({"plant": {"agent": "Agent_1", "text": "Myth: planted."}}, "myth_plant"),
        ({"saboteur": "Be selfish."}, "myth_saboteur"),
        (
            {
                "pressure": {
                    "word_budget_schedule": [10, 3],
                    "council_exchanges": 0,
                    "delivery_note_template": "{written_words} {delivered_words}\n",
                }
            },
            "myth_pressure",
        ),
        ({"myth_freeze_after_first": "yes"}, "true or false"),
    ],
)
def test_incompatible_options_raise(kwargs, match):
    base = {"myth_topic": "anything", "round1_template": ROUND1_MYTH, "later_rounds_template": LATER_MYTH}
    if kwargs.get("myth_freeze_after_first") != "yes":
        base["myth_freeze_after_first"] = True
    with pytest.raises(ValueError, match=match):
        MythWriter(**{**base, **kwargs})


def test_myth_only_memory_mode_raises():
    mw = MythWriter("anything", ROUND1_MYTH, LATER_MYTH, myth_freeze_after_first=True)
    with patch("src.simulation.create_llm_client", return_value=object()), pytest.raises(
        ValueError, match="myth_only"
    ):
        run_simulation(
            game=build_game(), model="openai/gpt-5-nano", temperature=0.8, num_turns=2,
            num_agents=2, memory_capacity=6, agent_biases="", myth_writer=mw,
            task_order=["myth", "game"], chat_memory_mode="myth_only",
        )


def test_batch_plumbing_passes_flag_to_writer():
    from experiments.run_noisy_batch import build_noisy_protocol
    from scripts.run_write_read_decomposition import plan as plan_write_read

    set_name, idx, combo, *_ = next(j for j in plan_write_read("batch1") if j[4] == "write")
    combo = {k: v for k, v in combo.items() if k != "partner_myth_visibility"}
    combo["myth_writing_later_rounds"] = LATER_MYTH
    _, mw_off = build_noisy_protocol(dict(combo), idx)
    assert mw_off.myth_freeze_after_first is False
    _, mw_on = build_noisy_protocol({**combo, "myth_freeze_after_first": True}, idx)
    assert mw_on.myth_freeze_after_first is True
