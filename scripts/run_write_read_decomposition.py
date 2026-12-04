#!/usr/bin/env python3
"""Write-without-reading & Read-without-writing decomposition (2026-11-28, D015); dry-run by default.

148 runs across 7 compositions (Option C + Sonnet+Sonnet dyad), 2 arms (write_only, read_only),
and 2 matched task orders (myth_game, game_myth):

  Batch 1 — Sonnet 4.5 (64 runs, urgent before Mon 30 Nov retirement):
    - Sonnet + GPT dyad (n=6: 3 Sonnet-first reps 0/2/4, 3 GPT-first reps 1/3/5) -> 24 runs
    - Sonnet + Sonnet dyad (n=5: reps 0..4) -> 20 runs
    - 4 GPT + 4 Sonnet 8-agent pop (n=5: reps 0..4) -> 20 runs

  Batch 2 — Gemini 3.7 Flash (Vertex AI) + GPT-5 Nano (84 runs):
    - Gemini + GPT dyad (n=6: 3 Gemini-first reps 0/2/4, 3 GPT-first reps 1/3/5) -> 24 runs
    - GPT + GPT dyad (n=5: reps 0..4) -> 20 runs
    - 1 Gemini + 7 GPT 8-agent pop (n=5: reps 0..4) -> 20 runs
    - 8 GPT 8-agent pop (n=5: reps 0..4) -> 20 runs

Every Read-only run uses matched-onset yoked partner myths (Round 1 start for myth_game,
Round 2 start for game_myth) from the frozen Table 1 baseline schedule with a strict 3-myth
context cap (matching Write-only's exact 3-game, 3-myth steady-state window).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_noisy_batch import build_noisy_protocol, resolve_protocol_seeds  # noqa: E402
from scripts.rerun_negative_only_crossmodel import EXPECTED_POLICIES, TRUNCATION_REASONS  # noqa: E402
from scripts.run_noisy_missing import (  # noqa: E402
    check_existing_final,
    expected_output_path,
    load_combinations,
    run_missing_job,
)
from src.llm_settings import is_mixed_plan  # noqa: E402
from src.utils import is_exhausted_quota, model_matches  # noqa: E402
from src.yoked_myths import YOKED_MYTH_HEADER, load_yoked_myth_schedule, strip_yoked_myth_prefix  # noqa: E402

CONFIG = ROOT / "config/experiments_noisy.yaml"
OUTPUT = "write_read_decomposition_20261128"
PARTNER_HEADER = "Here is the myth the other agent wrote in the previous round:"
PARTNER_BLOCK_PREFIX = (
    "Here is the myth the other agent wrote in the previous round:\n"
    "{other_agent_myth}\n\n"
)

RATES = {
    "anthropic": (3.0, 15.0),
    "openai": (0.05, 0.40),
    "vertex": (0.30, 2.50),
    "google": (0.30, 2.50),
}
# Conservative per-agent estimates grounded in Table 1 / September receipts.
PER_AGENT_USD = {
    "anthropic": {"write": 0.41, "read": 0.19},
    "openai": {"write": 0.06, "read": 0.027},
    "vertex": {"write": 0.13, "read": 0.059},
}

# (set_name, batch, arm, matched_order, baseline_set, expected_replicates)
SET_SPECS = [
    # ---- Batch 1: Sonnet 4.5 (64 runs) ----
    # Sonnet + GPT dyad (n=6)
    ("wr_write_dyad_myth_game_sonnet_gpt_n3", "batch1", "write", "myth_game", "mixed_dyad_myth_game_sonnet_gpt_n3", [0, 2, 4]),
    ("wr_write_dyad_myth_game_gpt_sonnet_n3", "batch1", "write", "myth_game", "mixed_dyad_myth_game_gpt_sonnet_n3", [1, 3, 5]),
    ("wr_write_dyad_game_myth_sonnet_gpt_n3", "batch1", "write", "game_myth", "mixed_dyad_game_myth_sonnet_gpt_n3", [0, 2, 4]),
    ("wr_write_dyad_game_myth_gpt_sonnet_n3", "batch1", "write", "game_myth", "mixed_dyad_game_myth_gpt_sonnet_n3", [1, 3, 5]),
    ("wr_read_dyad_myth_game_sonnet_gpt_n3", "batch1", "read", "myth_game", "mixed_dyad_game_sonnet_gpt_n3", [0, 2, 4]),
    ("wr_read_dyad_myth_game_gpt_sonnet_n3", "batch1", "read", "myth_game", "mixed_dyad_game_gpt_sonnet_n3", [1, 3, 5]),
    ("wr_read_dyad_game_myth_sonnet_gpt_n3", "batch1", "read", "game_myth", "mixed_dyad_game_sonnet_gpt_n3", [0, 2, 4]),
    ("wr_read_dyad_game_myth_gpt_sonnet_n3", "batch1", "read", "game_myth", "mixed_dyad_game_gpt_sonnet_n3", [1, 3, 5]),
    # Sonnet + Sonnet dyad (n=5)
    ("wr_write_dyad_myth_game_sonnet_n5", "batch1", "write", "myth_game", "negative_only_reasoning_rerun_dyad_myth_game_claude_n5", [0, 1, 2, 3, 4]),
    ("wr_write_dyad_game_myth_sonnet_n5", "batch1", "write", "game_myth", "negative_only_reasoning_rerun_dyad_game_myth_claude_n5", [0, 1, 2, 3, 4]),
    ("wr_read_dyad_myth_game_sonnet_n5", "batch1", "read", "myth_game", "negative_only_reasoning_rerun_dyad_game_claude_n5", [0, 1, 2, 3, 4]),
    ("wr_read_dyad_game_myth_sonnet_n5", "batch1", "read", "game_myth", "negative_only_reasoning_rerun_dyad_game_claude_n5", [0, 1, 2, 3, 4]),
    # 4 GPT + 4 Sonnet 8-agent pop (n=5)
    ("wr_write_pop_myth_game_gpt4_sonnet4_n5", "batch1", "write", "myth_game", "mixed_pop_myth_game_gpt4_sonnet4_n5", [0, 1, 2, 3, 4]),
    ("wr_write_pop_game_myth_gpt4_sonnet4_n5", "batch1", "write", "game_myth", "mixed_pop_game_myth_gpt4_sonnet4_n5", [0, 1, 2, 3, 4]),
    ("wr_read_pop_myth_game_gpt4_sonnet4_n5", "batch1", "read", "myth_game", "mixed_pop_game_gpt4_sonnet4_n5", [0, 1, 2, 3, 4]),
    ("wr_read_pop_game_myth_gpt4_sonnet4_n5", "batch1", "read", "game_myth", "mixed_pop_game_gpt4_sonnet4_n5", [0, 1, 2, 3, 4]),

    # ---- Batch 2: Gemini 3.7 Flash (Vertex AI) + GPT-5 Nano (84 runs) ----
    # Gemini + GPT dyad (n=6)
    ("wr_write_dyad_myth_game_gemini_gpt_vertex_n3", "batch2", "write", "myth_game", "mixed_dyad_myth_game_gemini_gpt_n3", [0, 2, 4]),
    ("wr_write_dyad_myth_game_gpt_gemini_vertex_n3", "batch2", "write", "myth_game", "mixed_dyad_myth_game_gpt_gemini_n3", [1, 3, 5]),
    ("wr_write_dyad_game_myth_gemini_gpt_vertex_n3", "batch2", "write", "game_myth", "mixed_dyad_game_myth_gemini_gpt_n3", [0, 2, 4]),
    ("wr_write_dyad_game_myth_gpt_gemini_vertex_n3", "batch2", "write", "game_myth", "mixed_dyad_game_myth_gpt_gemini_n3", [1, 3, 5]),
    ("wr_read_dyad_myth_game_gemini_gpt_vertex_n3", "batch2", "read", "myth_game", "mixed_dyad_game_gemini_gpt_n3", [0, 2, 4]),
    ("wr_read_dyad_myth_game_gpt_gemini_vertex_n3", "batch2", "read", "myth_game", "mixed_dyad_game_gpt_gemini_n3", [1, 3, 5]),
    ("wr_read_dyad_game_myth_gemini_gpt_vertex_n3", "batch2", "read", "game_myth", "mixed_dyad_game_gemini_gpt_n3", [0, 2, 4]),
    ("wr_read_dyad_game_myth_gpt_gemini_vertex_n3", "batch2", "read", "game_myth", "mixed_dyad_game_gpt_gemini_n3", [1, 3, 5]),
    # GPT + GPT dyad (n=5)
    ("wr_write_dyad_myth_game_gpt_n5", "batch2", "write", "myth_game", "negative_only_reasoning_rerun_dyad_myth_game_gpt_n5", [0, 1, 2, 3, 4]),
    ("wr_write_dyad_game_myth_gpt_n5", "batch2", "write", "game_myth", "negative_only_reasoning_rerun_dyad_game_myth_gpt_n5", [0, 1, 2, 3, 4]),
    ("wr_read_dyad_myth_game_gpt_n5", "batch2", "read", "myth_game", "negative_only_reasoning_rerun_dyad_game_gpt_n5", [0, 1, 2, 3, 4]),
    ("wr_read_dyad_game_myth_gpt_n5", "batch2", "read", "game_myth", "negative_only_reasoning_rerun_dyad_game_gpt_n5", [0, 1, 2, 3, 4]),
    # 1 Gemini + 7 GPT 8-agent pop (n=5)
    ("wr_write_pop_myth_game_gemini1_gpt7_vertex_n5", "batch2", "write", "myth_game", "mixed_pop_myth_game_gemini1_gpt7_n5", [0, 1, 2, 3, 4]),
    ("wr_write_pop_game_myth_gemini1_gpt7_vertex_n5", "batch2", "write", "game_myth", "mixed_pop_game_myth_gemini1_gpt7_n5", [0, 1, 2, 3, 4]),
    ("wr_read_pop_myth_game_gemini1_gpt7_vertex_n5", "batch2", "read", "myth_game", "mixed_pop_game_gemini1_gpt7_n5", [0, 1, 2, 3, 4]),
    ("wr_read_pop_game_myth_gemini1_gpt7_vertex_n5", "batch2", "read", "game_myth", "mixed_pop_game_gemini1_gpt7_n5", [0, 1, 2, 3, 4]),
    # 8 GPT 8-agent pop (n=5)
    ("wr_write_pop_myth_game_gpt_n5", "batch2", "write", "myth_game", "negative_only_reasoning_rerun_population_myth_game_gpt_n5", [0, 1, 2, 3, 4]),
    ("wr_write_pop_game_myth_gpt_n5", "batch2", "write", "game_myth", "negative_only_reasoning_rerun_population_game_myth_gpt_n5", [0, 1, 2, 3, 4]),
    ("wr_read_pop_myth_game_gpt_n5", "batch2", "read", "myth_game", "negative_only_reasoning_rerun_population_game_gpt_n5", [0, 1, 2, 3, 4]),
    ("wr_read_pop_game_myth_gpt_n5", "batch2", "read", "game_myth", "negative_only_reasoning_rerun_population_game_gpt_n5", [0, 1, 2, 3, 4]),
]

R2START_SPECS = [
    ("wr_read_r2start_dyad_myth_game_sonnet_gpt_n3", "r2start", "read", "myth_game", "mixed_dyad_game_sonnet_gpt_n3", [0, 2, 4]),
    ("wr_read_r2start_dyad_myth_game_gpt_sonnet_n3", "r2start", "read", "myth_game", "mixed_dyad_game_gpt_sonnet_n3", [1, 3, 5]),
]


class ErroredCall(Exception):
    """A provider call failed and was retried inside the run."""


def _quiet(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return load_combinations(name, str(CONFIG))


def _agent_plans(combo):
    request = combo["request_plan"].as_dict()
    if is_mixed_plan(request):
        return request["agents"]
    n = combo["game_params"]["num_agents"]
    return {f"Agent_{i + 1}": request for i in range(n)}


def _expected_policy_vertex(model):
    pol = dict(EXPECTED_POLICIES[model])
    if model == "google/gemini-3.7-flash":
        pol["provider"] = "vertex"
    return pol


def plan(batch: str = "all"):
    assert batch in ("batch1", "batch2", "all", "r2start"), batch
    specs = R2START_SPECS if batch == "r2start" else [s for s in SET_SPECS if batch == "all" or s[1] == batch]
    baseline_cache = {}
    jobs = []

    for set_name, set_batch, arm, matched_order, baseline_name, expected_reps in specs:
        combos = _quiet(set_name)
        assert [c["replicate_id"] for c in combos] == expected_reps, (set_name, [c["replicate_id"] for c in combos])

        if baseline_name not in baseline_cache:
            baseline_cache[baseline_name] = {
                o["replicate_id"]: o
                for o in _quiet(baseline_name)
                if o["game_params"].get("defector_ratio", 0) == 0
                and o["game_params"].get("random_defection_probability", 0) == 0
            }
        baselines = baseline_cache[baseline_name]
        assert set(expected_reps).issubset(baselines), (set_name, baseline_name)

        for idx, c in enumerate(combos):
            rep = c["replicate_id"]
            base = baselines[rep]
            a, b = c["comparison_inputs"], base["comparison_inputs"]
            diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

            # Verify request plans (Vertex AI for all Gemini agents; September policies for all)
            plans = _agent_plans(c)
            for aid, ap in plans.items():
                assert ap["policy"] == _expected_policy_vertex(ap["model"]), (set_name, aid, ap["policy"])

            # Verify seeds & no-defector / no-punishment protocol
            assert c["game_params"] == base["game_params"], (set_name, "game_params mismatch")
            assert resolve_protocol_seeds(c["game_params"], c) == resolve_protocol_seeds(base["game_params"], base)
            game, myth_writer = build_noisy_protocol(c, idx)
            assert len(game.defector_agent_ids) == 0 and game.random_defection_probability == 0
            assert not game.punishment_enabled

            if arm == "write":
                allowed = {"myth_writing_later_rounds", "partner_myth_visibility"}
                if any(ap["model"] == "google/gemini-3.7-flash" for ap in plans.values()):
                    allowed.add("llm_request")
                assert set(diff) <= allowed and {"myth_writing_later_rounds", "partner_myth_visibility"} <= set(diff), (
                    set_name, diff
                )
                assert b["myth_writing_later_rounds"].startswith(PARTNER_BLOCK_PREFIX), set_name
                assert a["myth_writing_later_rounds"] == b["myth_writing_later_rounds"][len(PARTNER_BLOCK_PREFIX):], set_name
                assert myth_writer.partner_myth_visibility == "none"
                assert "{other_agent_myth}" not in myth_writer.later_rounds_template
                assert c["task_order"] == (["myth", "game"] if matched_order == "myth_game" else ["game", "myth"])
            else:
                allowed = {
                    "game_prompt_addition",
                    "yoked_myth_schedule_path",
                    "yoked_myth_schedule_key",
                    "yoked_myth_max_in_context",
                }
                if any(ap["model"] == "google/gemini-3.7-flash" for ap in plans.values()):
                    allowed.add("llm_request")
                assert set(diff) <= allowed and {
                    "game_prompt_addition",
                    "yoked_myth_schedule_path",
                    "yoked_myth_schedule_key",
                    "yoked_myth_max_in_context",
                } <= set(diff), (set_name, diff)
                assert c["task_order"] == ["game"]
                assert c["game_params"]["memory_capacity"] == 3
                assert game.yoked_myth_max_in_context == 3
                expected_start = 2 if set_batch == "r2start" else (1 if matched_order == "myth_game" else 2)
                assert game.yoked_myth_start_round == expected_start, (set_name, game.yoked_myth_start_round)
                assert game._yoked_myth_schedule["source_task_order"] == matched_order
                expected_models = {aid: ap["model"] for aid, ap in plans.items()}
                assert game._yoked_myth_schedule["agent_models"] == expected_models, (set_name, rep)

            out_path = expected_output_path(c, set_name, idx, OUTPUT)
            jobs.append((set_name, idx, c, out_path, arm, matched_order, set_batch))

    expected_n = {"batch1": 64, "batch2": 84, "all": 148, "r2start": 6}[batch]
    assert len(jobs) == expected_n, (batch, len(jobs), expected_n)
    assert len({str(j[3]) for j in jobs}) == expected_n, "Duplicate output paths!"

    # Start slowest / most expensive runs first (8-agent Write-only -> dyad Write-only -> 8-agent Read-only -> dyad Read-only)
    jobs.sort(
        key=lambda j: (
            0 if j[6] == "batch1" else 1,
            0 if j[4] == "write" else 1,
            -j[2]["game_params"]["num_agents"],
            -sum(ap["provider"] == "anthropic" for ap in _agent_plans(j[2]).values()),
            j[2]["replicate_id"],
            j[0],
        )
    )
    return jobs


def estimate(jobs):
    by_provider = {"anthropic": 0.0, "openai": 0.0, "vertex": 0.0}
    for _, _, c, _, arm, _, _ in jobs:
        for ap in _agent_plans(c).values():
            by_provider[ap["provider"]] += PER_AGENT_USD[ap["provider"]][arm]
    return by_provider


def quarantine(job, reason):
    _, _, _, path, _, _, _ = job
    stem = path.with_suffix("")
    target = ROOT / "data/json/noise_experiments" / OUTPUT / "quarantine" / f"{stem.name}_{time.strftime('%Y%m%dT%H%M%S')}"
    target.mkdir(parents=True, exist_ok=True)
    for f in path.parent.glob(stem.name + ".*"):
        f.rename(target / f.name)
    (target / "QUARANTINE_REASON.txt").write_text(reason + "\n", encoding="utf-8")
    print(f"QUARANTINED {path.name}: {reason}", flush=True)


def audit(job):
    set_name, idx, c, path, arm, matched_order, set_batch = job
    check_existing_final(path, c)
    d = json.loads(path.read_text(encoding="utf-8"))
    m = d["run_metadata"]
    plans = _agent_plans(c)
    assert m["defector_count"] == 0 and m["random_defection_probability"] == 0
    assert not m["code_dirty"], (set_name, "code_dirty=True")
    assert m["llm_request"] == c["request_plan"].as_dict()
    assert m["noise_config"] == c["game_params"]["noise_config"]
    assert len(d["conversation_history"]) == 10, (set_name, len(d["conversation_history"]))
    assert set(d["agents"]) == set(plans)

    known_yoked = ()
    if arm == "read":
        sched_entry, _, known_yoked = load_yoked_myth_schedule(
            c["yoked_myth_schedule_path"], c["yoked_myth_schedule_key"]
        )
        start_r = int(sched_entry.get("start_round", 1))
        expected_yoked_counts = (
            [1, 2, 3, 3, 3, 3, 3, 3, 3, 3]
            if start_r == 1
            else [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
        )

    calls = 0
    accepted_myth_calls = 0
    accepted_game_calls = 0
    format_retries = 0
    cost = {"anthropic": 0.0, "openai": 0.0, "vertex": 0.0}
    allowed_format_errors = {"InvalidGameResponseError", "InvalidMythResponseError"}

    for aid, agent in d["agents"].items():
        expected = plans[aid]
        assert agent["model"] == expected["model"], (set_name, aid, agent["model"])
        provider = expected["provider"]
        ir, orr = RATES[provider]
        history = agent.get("interaction_history", [])
        observed_read_counts = []

        for ev in history:
            err = ev.get("error")
            if err and err.get("type") not in allowed_format_errors:
                raise ErroredCall(f"{aid} interaction {ev.get('interaction_index')}: {err}")
            resp = ev.get("response") or {}
            if resp.get("response_source", "llm") != "llm":
                continue
            u = resp.get("usage") or {}
            assert u.get("request_settings") == expected, (set_name, aid)
            if u.get("outcome") == "error":
                raise ErroredCall(f"{aid} interaction {ev.get('interaction_index')}: outcome=error")
            assert u.get("outcome") == "complete" and u.get("finish_reason") not in TRUNCATION_REASONS, (
                set_name, aid, u.get("outcome"), u.get("finish_reason")
            )
            assert model_matches(expected["provider_model"], u.get("response_model")), (
                set_name, aid, expected["provider_model"], u.get("response_model")
            )
            calls += 1
            task = (ev.get("metadata") or {}).get("task")
            is_retry_rollback = bool(err)
            if is_retry_rollback:
                format_retries += 1
            else:
                if task == "myth":
                    accepted_myth_calls += 1
                elif task == "game":
                    accepted_game_calls += 1

            msgs = ev.get("messages_sent") or []
            if arm == "write":
                for msg in msgs:
                    assert PARTNER_HEADER not in str(msg.get("content", "")), (
                        set_name, aid, "partner myth leaked into Write-only prompt!"
                    )
            else:
                assert task == "game", (set_name, aid, task)
                yoked_in_ctx = sum(
                    1
                    for msg in msgs[1:]
                    if msg.get("role") == "user" and strip_yoked_myth_prefix(msg.get("content", ""), known_yoked)[1]
                )
                prior_games = sum(1 for msg in msgs[1:-1] if msg.get("role") == "user")
                assert prior_games <= 3, (set_name, aid, prior_games)
                if not is_retry_rollback:
                    observed_read_counts.append(yoked_in_ctx)

            out_tokens = (u.get("output_tokens") or 0) + (
                (u.get("reasoning_tokens") or 0) if provider in ("google", "vertex") else 0
            )
            cost[provider] += ((u.get("input_tokens") or 0) * ir + out_tokens * orr) / 1e6

        if arm == "read":
            assert observed_read_counts == expected_yoked_counts, (
                set_name, aid, observed_read_counts, expected_yoked_counts
            )

    n_agents = c["game_params"]["num_agents"]
    if arm == "write":
        assert accepted_myth_calls == n_agents * 10 and accepted_game_calls == n_agents * 10, (
            set_name, accepted_myth_calls, accepted_game_calls
        )
    else:
        assert accepted_myth_calls == 0 and accepted_game_calls == n_agents * 10, (
            set_name, accepted_myth_calls, accepted_game_calls
        )

    final_balances = d["conversation_history"][-1].get("balances") or {}
    mean_final = sum(final_balances.values()) / len(final_balances)

    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "set": set_name,
        "batch": set_batch,
        "arm": arm,
        "matched_order": matched_order,
        "model": c["model"],
        "num_agents": n_agents,
        "replicate_id": c["replicate_id"],
        "calls": calls,
        "mean_final_resources": round(mean_final, 4),
        "standard_rate_usd_by_provider": cost,
        "standard_rate_usd": sum(cost.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", choices=["batch1", "batch2", "all", "r2start"], default="all")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.workers <= 32

    jobs = plan(args.batch)
    pending, receipts = [], []
    for j in jobs:
        if j[3].exists():
            try:
                receipts.append(audit(j))
            except ErroredCall as exc:
                quarantine(j, str(exc))
                pending.append(j)
        else:
            pending.append(j)

    est = estimate(pending)
    total_est = sum(est.values())
    models_label = {
        "batch1": "anthropic/claude-sonnet-4-5-20250929 + openai/gpt-5-nano",
        "batch2": "vertex/gemini-3.7-flash + openai/gpt-5-nano",
        "all": "anthropic/claude-sonnet-4-5-20250929 + vertex/gemini-3.7-flash + openai/gpt-5-nano",
        "r2start": "anthropic/claude-sonnet-4-5-20250929 + openai/gpt-5-nano",
    }[args.batch]
    cmd = f"python3 scripts/run_write_read_decomposition.py --batch {args.batch} --workers {args.workers} --execute"
    print(
        f"VALIDATED BATCH={args.batch} TOTAL={len(jobs)} EXISTING={len(receipts)} PENDING={len(pending)} "
        f"STRICT_3_MYTHS=1 VERTEX_GEMINI_37=1 NO_DEFECTORS=1",
        flush=True,
    )
    print(
        f"PREFLIGHT: MODEL={models_label} N={len(pending)} WORKERS={args.workers} "
        f"EST_COST=${total_est:.2f} (anthropic=${est['anthropic']:.2f}, openai=${est['openai']:.2f}, vertex=${est['vertex']:.2f}) "
        f"CMD={cmd}",
        flush=True,
    )

    if args.audit_only:
        assert not pending, f"{len(pending)} pending runs remain"
    elif not args.execute:
        return

    if args.execute and pending:
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        if status:
            raise SystemExit(f"Clean checkout required before paid execution; dirty:\n{status}")
        os.environ["HF_DATASET_AUTO_UPLOAD"] = "0"
        os.environ["TRUST_BATCH_QUIET"] = "1"
        logdir = str(ROOT / "data/json/noise_experiments" / OUTPUT / "worker_logs")
        workers = args.workers

        for attempt in range(1, 11):
            if not pending:
                break
            failed = []
            quota_exhausted = False
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(run_missing_job, j[2], j[0], j[1], OUTPUT, logdir): j
                    for j in pending
                }
                for fut in as_completed(futures):
                    j = futures[fut]
                    if fut.cancelled():
                        failed.append(j)
                        continue
                    try:
                        res = fut.result()
                        if not res.get("success"):
                            err_text = res.get("error", "")
                            if is_exhausted_quota(err_text):
                                quota_exhausted = True
                                for qf in futures:
                                    qf.cancel()
                                print("BILLING EXHAUSTED: canceling queued jobs", flush=True)
                            raise RuntimeError(f"Worker failed ({res.get('worker_log')}): {err_text.splitlines()[-1] if err_text else 'unknown'}")
                        rec = audit(j)
                        receipts.append(rec)
                        print(
                            f"COMPLETE {len(receipts)}/{len(jobs)} [{j[6]}:{j[4]}:{j[5]}] {j[0]} rep={j[2]['replicate_id']} "
                            f"mean={rec['mean_final_resources']:.1f} cost=${rec['standard_rate_usd']:.3f}",
                            flush=True,
                        )
                    except ErroredCall as exc:
                        quarantine(j, str(exc))
                        failed.append(j)
                    except Exception as exc:
                        print(f"FAILED {j[0]} rep={j[2]['replicate_id']} {type(exc).__name__}: {exc}", flush=True)
                        if j[3].exists():
                            raise
                        failed.append(j)
            if quota_exhausted:
                raise RuntimeError("Provider credits exhausted; completed finals preserved.")
            pending = failed
            if pending:
                if attempt == 10:
                    raise RuntimeError(f"{len(pending)} runs failed after 10 attempts")
                workers = max(1, min(workers // 2, len(pending)))
                print(
                    f"CONTINUATION: MODEL={models_label} PENDING={len(pending)} WORKERS={workers} "
                    f"ADDED_EST_COST=${sum(estimate(pending).values()):.2f} REASON=retry_attempt_{attempt + 1}",
                    flush=True,
                )
                time.sleep(min(60, 2 ** attempt))

    by_provider = {k: sum(r["standard_rate_usd_by_provider"][k] for r in receipts) for k in ("anthropic", "openai", "vertex")}
    receipt_name = f"completion_receipt_{args.batch}.json"
    target = ROOT / "data/json/noise_experiments" / OUTPUT / receipt_name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "batch": args.batch,
                "runs": len(receipts),
                "standard_rate_usd": sum(by_provider.values()),
                "standard_rate_usd_by_provider": by_provider,
                "finals": receipts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"AUDIT PASSED {len(receipts)}/{len(jobs)} ({args.batch}); cost=${sum(by_provider.values()):.2f} "
        f"{by_provider}; receipt={target}",
        flush=True,
    )


if __name__ == "__main__":
    main()
