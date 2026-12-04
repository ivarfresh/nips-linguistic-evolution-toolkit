"""Unit tests for write-without-reading and read-without-writing controls (D015)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.run_noisy_batch import build_noisy_protocol
from games.trust_game_noisy import TrustGameNoisy
from scripts.run_write_read_decomposition import plan as plan_write_read
from src.experiment_condition import build_condition
from src.myth_writer import MythWriter
from src.simulation import run_simulation
from src.yoked_myths import (
    YOKED_MYTH_HEADER,
    count_yoked_myths_in_messages,
    format_yoked_myth_prompt,
    load_yoked_myth_schedule,
    prune_yoked_myths_in_messages,
    strip_yoked_myth_prefix,
)


def _mock_call_llm(client, model, temperature, messages):
    last_user = messages[-1]["content"]
    if "How much do you send?" in last_user:
        return {"content": '{"send": 3}', "reasoning": None, "usage": {"outcome": "complete", "finish_reason": "stop"}}
    if "How much do you return?" in last_user:
        return {"content": '{"return": 4}', "reasoning": None, "usage": {"outcome": "complete", "finish_reason": "stop"}}
    return {
        "content": "Myth: Two villages shared a river and prospered through steady gifts.\n\nEach season they honored the covenant.",
        "reasoning": None,
        "usage": {"outcome": "complete", "finish_reason": "stop"},
    }


def _make_schedule_file(tmp_path: Path, source_task_order: str, num_agents: int = 2) -> tuple[Path, str]:
    start_round = 1 if source_task_order == "myth_game" else 2
    rounds = {}
    for r in range(1, 11):
        if r < start_round:
            rounds[str(r)] = {f"Agent_{i+1}": None for i in range(num_agents)}
        else:
            src_r = r if source_task_order == "myth_game" else r - 1
            per_agent = {}
            for i in range(num_agents):
                aid = f"Agent_{i+1}"
                opp = f"Agent_{((i + 1) % num_agents) + 1}"
                per_agent[aid] = {
                    "myth": (
                        f"Myth: Donor story R{src_r} by {opp} for {aid}.\n\n"
                        f"Second paragraph with blank line and Round {src_r} mention."
                    ),
                    "source_round": src_r,
                    "source_author_id": opp,
                    "source_author_model": "anthropic/claude-sonnet-4.5" if opp == "Agent_1" else "openai/gpt-5-nano",
                }
            rounds[str(r)] = per_agent

    key = f"test_{source_task_order}_{num_agents}"
    payload = {
        "version": 1,
        "schedules": {
            key: {
                "source_donor_path": "fake/donor.json",
                "source_donor_sha256": "0" * 64,
                "source_task_order": source_task_order,
                "start_round": start_round,
                "max_myths_in_context": 3,
                "agent_models": {f"Agent_{i+1}": "openai/gpt-5-nano" for i in range(num_agents)},
                "rounds": rounds,
            }
        },
    }
    path = tmp_path / "yoked_schedule.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, key


def test_myth_writer_rejects_partner_placeholder_when_visibility_none():
    with pytest.raises(ValueError, match="without \\{other_agent_myth\\}"):
        MythWriter(
            myth_topic="anything",
            round1_template="Write a myth. {topic_instruction}",
            later_rounds_template="Partner:\n{other_agent_myth}\nWrite your own myth.",
            partner_myth_visibility="none",
        )


def test_strip_and_prune_multiparagraph_yoked_myths():
    m1 = "Myth: Line 1.\n\nLine 2 mentioning Round 2."
    m2 = "Myth: Second story.\n\nSecond paragraph."
    m3 = "Myth: Third story."
    m4 = "Myth: Fourth story."
    known = sorted([m1, m2, m3, m4], key=len, reverse=True)

    bare1 = "Round 1: You are the SENDER."
    bare2 = "Round 2\nYou are the RECEIVER."
    bare3 = "Round 3\nYou are the SENDER."
    p1 = format_yoked_myth_prompt(bare1, m1)
    stripped, ok = strip_yoked_myth_prefix(p1, known)
    assert ok and stripped == bare1

    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": p1},
        {"role": "assistant", "content": '{"send": 3}'},
        {"role": "user", "content": format_yoked_myth_prompt(bare2, m2)},
        {"role": "assistant", "content": '{"return": 4}'},
        {"role": "user", "content": format_yoked_myth_prompt(bare3, m3)},
        {"role": "assistant", "content": '{"send": 3}'},
    ]
    assert count_yoked_myths_in_messages(msgs, known) == 3

    # Incoming 4th myth triggers pruning of oldest only (m1 -> bare1)
    assert prune_yoked_myths_in_messages(msgs, 3, current_has_yoked=True, known_myths=known) == 1
    assert msgs[1]["content"] == bare1
    assert count_yoked_myths_in_messages(msgs, known) == 2

    # Idempotent on retry: calling again does NOT strip m2
    assert prune_yoked_myths_in_messages(msgs, 3, current_has_yoked=True, known_myths=known) == 0
    assert count_yoked_myths_in_messages(msgs, known) == 2


@pytest.mark.parametrize("order", ["myth_game", "game_myth"])
def test_read_only_10_rounds_strict_3_myth_counts_dyad_and_pop(tmp_path, order):
    for num_agents in (2, 8):
        sched_path, sched_key = _make_schedule_file(tmp_path, order, num_agents=num_agents)
        _, _, known = load_yoked_myth_schedule(sched_path, sched_key)
        game = TrustGameNoisy(
            endowment=5,
            multiplier=3,
            system_prompt_template="System endowment=${endowment} x{multiplier}",
            personas={f"Agent_{i+1}": {"description": "neutral", "system_addition": ""} for i in range(num_agents)},
            round1_investor_template="Round 1: You are the SENDER. You have ${endowment}. How much do you send? (0-{endowment})",
            round1_trustee_template="Round 1: You are the RECEIVER. Received ${received}. How much do you return? (0-{received})",
            later_investor_template="Round {turn}\nYou are the SENDER. Balance ${agent_balance}. How much do you send? (0-{endowment})",
            later_trustee_template="Round {turn}\nYou are the RECEIVER. Received ${received}. How much do you return? (0-{received})",
            game_prompt_addition="Take any myths shown in this session into account when making your decision.",
            pairing_mode="fixed" if num_agents == 2 else "balanced",
            pairing_seed=123,
            noise_seed=123,
            yoked_myth_schedule_path=str(sched_path),
            yoked_myth_schedule_key=sched_key,
            yoked_myth_max_in_context=3,
        )
        with patch("src.simulation.create_llm_client", return_value=object()), patch("src.agents.call_llm", side_effect=_mock_call_llm):
            sim = run_simulation(
                game=game,
                model="openai/gpt-5-nano",
                temperature=0.8,
                num_turns=10,
                num_agents=num_agents,
                memory_capacity=3,
                agent_biases="",
                myth_writer=None,
                task_order=["game"],
            )

        expected_yoked = [1, 2, 3, 3, 3, 3, 3, 3, 3, 3] if order == "myth_game" else [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
        expected_prior_games = [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
        for aid, agent in sim.agents.items():
            assert len(agent.interaction_history) == 10
            counts = []
            priors = []
            for ev in agent.interaction_history:
                msgs = ev["messages_sent"]
                priors.append(sum(1 for m in msgs[1:-1] if m["role"] == "user"))
                counts.append(
                    sum(1 for m in msgs[1:] if m["role"] == "user" and strip_yoked_myth_prefix(m["content"], known)[1])
                )
            assert counts == expected_yoked, (order, num_agents, aid, counts)
            assert priors == expected_prior_games, (order, num_agents, aid, priors)

        # Verify Round 1 myth exposure audit
        r1_exp = sim.conversation_history[0]["myth_exposures"]["Agent_1"]
        assert r1_exp["policy"] == "read_without_writing_yoked"
        assert r1_exp["shown"] is (order == "myth_game")
        assert r1_exp["max_myths_in_context"] == 3
        if order == "myth_game":
            assert r1_exp["presented_author_id"] == "Agent_2"


@pytest.mark.parametrize("order", [["myth", "game"], ["game", "myth"]])
def test_write_only_10_rounds_no_partner_myth_and_exact_own_counts(order):
    game = TrustGameNoisy(
        endowment=5,
        multiplier=3,
        system_prompt_template="System endowment=${endowment} x{multiplier}",
        personas={"Agent_1": {"description": "neutral", "system_addition": ""}, "Agent_2": {"description": "neutral", "system_addition": ""}},
        round1_investor_template="Round 1: You are the SENDER. You have ${endowment}. How much do you send? (0-{endowment})",
        round1_trustee_template="Round 1: You are the RECEIVER. Received ${received}. How much do you return? (0-{received})",
        later_investor_template="Round {turn}\nYou are the SENDER. Balance ${agent_balance}. How much do you send? (0-{endowment})",
        later_trustee_template="Round {turn}\nYou are the RECEIVER. Received ${received}. How much do you return? (0-{received})",
        game_prompt_addition="Take any myths written in this session into account when making your decision.",
        pairing_mode="fixed",
        pairing_seed=123,
        noise_seed=123,
    )
    mw = MythWriter(
        myth_topic="anything",
        round1_template="Write a 200-word myth. {topic_instruction}",
        later_rounds_template="Write your own myth. Use the myth you wrote in the previous round as inspiration.",
        partner_myth_visibility="none",
    )
    with patch("src.simulation.create_llm_client", return_value=object()), patch("src.agents.call_llm", side_effect=_mock_call_llm):
        sim = run_simulation(
            game=game,
            model="openai/gpt-5-nano",
            temperature=0.8,
            num_turns=10,
            num_agents=2,
            memory_capacity=6,
            agent_biases="",
            myth_writer=mw,
            task_order=order,
        )

    expected_own_at_game = [1, 2, 3, 3, 3, 3, 3, 3, 3, 3] if order == ["myth", "game"] else [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
    for aid, agent in sim.agents.items():
        game_own_counts = []
        for ev in agent.interaction_history:
            for m in ev["messages_sent"]:
                assert "other agent wrote" not in m["content"].lower()
            if ev["metadata"]["task"] == "game":
                own_myths = sum(
                    1 for m in ev["messages_sent"][1:]
                    if m["role"] == "assistant" and m["content"].startswith("Myth:")
                )
                game_own_counts.append(own_myths)
        assert game_own_counts == expected_own_at_game, (order, aid, game_own_counts)

    assert sim.conversation_history[1]["myth_exposures"]["Agent_1"]["policy"] == "write_without_reading"
    assert sim.conversation_history[1]["myth_exposures"]["Agent_1"]["presented_author_id"] is None


def test_experiment_condition_omits_new_keys_on_legacy_defaults():
    game = TrustGameNoisy(endowment=5, multiplier=3)
    mw = MythWriter(myth_topic="anything", round1_template="r1", later_rounds_template="{other_agent_myth}")
    cond = build_condition(game, mw, {"llm_request": None}, {"task_order": ["myth", "game"]})
    assert "partner_myth_visibility" not in cond["protocol"]["myth"]
    assert "yoked_myth_schedule_sha256" not in cond["protocol"]["game"]


def test_write_read_launcher_plan_validates_all_148_runs():
    jobs_all = plan_write_read("all")
    jobs_b1 = plan_write_read("batch1")
    jobs_b2 = plan_write_read("batch2")
    assert len(jobs_b1) == 64
    assert len(jobs_b2) == 84
    assert len(jobs_all) == 148
    # Every read-only schedule resolves cleanly via build_noisy_protocol
    for set_name, idx, combo, out_path, arm, matched_order, batch in jobs_all:
        game, mw = build_noisy_protocol(combo, idx)
        if arm == "read":
            assert game._yoked_myth_schedule_sha256 is not None
            assert game.yoked_myth_max_in_context == 3
        else:
            assert mw.partner_myth_visibility == "none"
