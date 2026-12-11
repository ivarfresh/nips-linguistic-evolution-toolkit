#!/usr/bin/env python3
"""Frozen-myth ablation (2026-12-11); dry-run by default.

Question: does rewriting myths from experience sustain cooperation, or does one early
myth anchor behaviour on its own? Each agent writes ONE myth (round 1). In rounds 2-10
the myth step makes no model call: the agent's memory gets the normal later-round
prompt (showing the partner's FIRST myth) and its own first myth as the answer.

44 dyad runs, the write-only arm's compositions, replicate ids and paired seeds
(scripts/run_write_read_decomposition.py, 2026-11-28), in both task orders:

  - Sonnet + GPT   (n=6: Sonnet-first reps 0/2/4, GPT-first reps 1/3/5) -> 12 runs
  - Sonnet + Sonnet (n=5: reps 0..4)                                     -> 10 runs
  - GPT + GPT       (n=5: reps 0..4)                                     -> 10 runs
  - Gemini + GPT    (n=6: Gemini-first reps 0/2/4, GPT-first reps 1/3/5) -> 12 runs

Each set equals its matched Full (Table 1) set except myth_freeze_after_first and the
request route: Sonnet 4.5 and GPT-5 Nano through OpenRouter pinned to Amazon Bedrock /
Azure (the vendor APIs retired them), Gemini 3.7 Flash through Vertex AI as in the
write/read runs.

  python3 scripts/run_frozen_myth_ablation.py --dry-run          # plan + preflight
  python3 scripts/run_frozen_myth_ablation.py --execute          # paid, resumable
  python3 scripts/run_frozen_myth_ablation.py --audit-only       # re-audit finals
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
import string
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_noisy_batch import build_noisy_protocol, resolve_protocol_seeds  # noqa: E402
from scripts.rerun_negative_only_crossmodel import TRUNCATION_REASONS  # noqa: E402
from scripts.run_noisy_missing import (  # noqa: E402
    check_existing_final,
    expected_output_path,
    load_combinations,
    run_missing_job,
)
from src.llm_settings import is_mixed_plan  # noqa: E402
from src.utils import _provider_slug, is_exhausted_quota, model_matches  # noqa: E402

CONFIG = ROOT / "config/experiments_noisy.yaml"
OUTPUT = "frozen_myth_ablation_20261211"
DATA = ROOT / "data/json/noise_experiments"
PARTNER_HEADER = "Here is the myth the other agent wrote in the previous round:"
GAME_PARAMS = "noisy2_crossmodel_negative_twotask_r3"
FIRST_MYTH_ROUND = 1
NUM_TURNS = 10
COST_CEILING_USD = 20.0  # own/grant-funded project ceiling (CONVENTIONS.md)

SONNET = "anthropic/claude-sonnet-4.5"
NANO = "openai/gpt-5-nano"
GEMINI = "google/gemini-3.7-flash"

# Must equal scripts/retired_model_route_replay.py PROFILES (checked in plan()).
EXPECTED_POLICIES = {
    SONNET: {
        "provider": "openrouter", "upstream": "amazon-bedrock",
        "reasoning": {"reasoning": {"max_tokens": 8192}}, "temperature": "default",
        "top_p": 0.99, "max_output_tokens": 64000,
    },
    NANO: {
        "provider": "openrouter", "upstream": "azure",
        "reasoning": {"reasoning": {"effort": "high"}}, "temperature": "default",
        "max_output_tokens": 128000,
    },
    GEMINI: {
        "provider": "vertex", "reasoning": {"thinkingConfig": {"thinkingLevel": "high"}},
        "temperature": 0.8, "max_output_tokens": 65536,
    },
}

# $ per million tokens (input, output). Output includes thinking: Anthropic and
# OpenAI-style usage already count it in output_tokens; Gemini reports it separately.
RATES = {SONNET: (3.0, 15.0), NANO: (0.05, 0.40), GEMINI: (0.30, 2.50)}
SEPARATE_REASONING = {GEMINI}

FULL_OUTPUTS = {
    "mixed": "mixed_model_dyads_20260917",
    "rerun": "negative_only_crossmodel_reasoning_rerun_20260909",
}

# (set_name, matched_order, write_only_set, full_set, full_output_key, expected_replicates)
SET_SPECS = [
    ("frozen_dyad_myth_game_sonnet_gpt_n3", "myth_game", "wr_write_dyad_myth_game_sonnet_gpt_n3", "mixed_dyad_myth_game_sonnet_gpt_n3", "mixed", [0, 2, 4]),
    ("frozen_dyad_myth_game_gpt_sonnet_n3", "myth_game", "wr_write_dyad_myth_game_gpt_sonnet_n3", "mixed_dyad_myth_game_gpt_sonnet_n3", "mixed", [1, 3, 5]),
    ("frozen_dyad_game_myth_sonnet_gpt_n3", "game_myth", "wr_write_dyad_game_myth_sonnet_gpt_n3", "mixed_dyad_game_myth_sonnet_gpt_n3", "mixed", [0, 2, 4]),
    ("frozen_dyad_game_myth_gpt_sonnet_n3", "game_myth", "wr_write_dyad_game_myth_gpt_sonnet_n3", "mixed_dyad_game_myth_gpt_sonnet_n3", "mixed", [1, 3, 5]),
    ("frozen_dyad_myth_game_sonnet_n5", "myth_game", "wr_write_dyad_myth_game_sonnet_n5", "negative_only_reasoning_rerun_dyad_myth_game_claude_n5", "rerun", [0, 1, 2, 3, 4]),
    ("frozen_dyad_game_myth_sonnet_n5", "game_myth", "wr_write_dyad_game_myth_sonnet_n5", "negative_only_reasoning_rerun_dyad_game_myth_claude_n5", "rerun", [0, 1, 2, 3, 4]),
    ("frozen_dyad_myth_game_gpt_n5", "myth_game", "wr_write_dyad_myth_game_gpt_n5", "negative_only_reasoning_rerun_dyad_myth_game_gpt_n5", "rerun", [0, 1, 2, 3, 4]),
    ("frozen_dyad_game_myth_gpt_n5", "game_myth", "wr_write_dyad_game_myth_gpt_n5", "negative_only_reasoning_rerun_dyad_game_myth_gpt_n5", "rerun", [0, 1, 2, 3, 4]),
    ("frozen_dyad_myth_game_gemini_gpt_n3", "myth_game", "wr_write_dyad_myth_game_gemini_gpt_vertex_n3", "mixed_dyad_myth_game_gemini_gpt_n3", "mixed", [0, 2, 4]),
    ("frozen_dyad_myth_game_gpt_gemini_n3", "myth_game", "wr_write_dyad_myth_game_gpt_gemini_vertex_n3", "mixed_dyad_myth_game_gpt_gemini_n3", "mixed", [1, 3, 5]),
    ("frozen_dyad_game_myth_gemini_gpt_n3", "game_myth", "wr_write_dyad_game_myth_gemini_gpt_vertex_n3", "mixed_dyad_game_myth_gemini_gpt_n3", "mixed", [0, 2, 4]),
    ("frozen_dyad_game_myth_gpt_gemini_n3", "game_myth", "wr_write_dyad_game_myth_gpt_gemini_vertex_n3", "mixed_dyad_game_myth_gpt_gemini_n3", "mixed", [1, 3, 5]),
]
EXPECTED_RUNS = 44

# comparison_inputs keys allowed to differ from each matched set.
DIFF_VS_FULL = {"myth_freeze_after_first", "llm_request"}
DIFF_VS_WRITE_ONLY = {"myth_freeze_after_first", "llm_request", "myth_writing_later_rounds", "partner_myth_visibility"}


class ErroredCall(Exception):
    """A provider call failed and was retried inside the run."""


class AuditError(AssertionError):
    """A final does not satisfy the frozen-myth protocol."""


def _check(condition, *detail):
    if not condition:
        raise AuditError(" | ".join(str(d) for d in detail))


def _quiet(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return load_combinations(name, str(CONFIG))


def _agent_plans(combo):
    request = combo["request_plan"].as_dict()
    if is_mixed_plan(request):
        return request["agents"]
    n = combo["game_params"]["num_agents"]
    return {f"Agent_{i + 1}": request for i in range(n)}


def _by_replicate(name):
    return {
        c["replicate_id"]: c
        for c in _quiet(name)
        if c.get("game_params_name") == GAME_PARAMS
        and c["game_params"].get("defector_ratio", 0) == 0
        and c["game_params"].get("random_defection_probability", 0) == 0
    }


def _diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def check_profiles_match_replay():
    """The config's OpenRouter profiles must be the ones the 2026-12-11 replay checked."""
    from scripts.retired_model_route_replay import PROFILES

    for key, model in (("sonnet45", SONNET), ("gpt5nano", NANO)):
        assert PROFILES[key]["model"] == model, key
        assert PROFILES[key]["settings"] == EXPECTED_POLICIES[model], (key, PROFILES[key]["settings"])


def plan():
    check_profiles_match_replay()
    cache = {}
    jobs = []
    for set_name, matched_order, wo_name, full_name, full_key, expected_reps in SET_SPECS:
        combos = _quiet(set_name)
        reps = [c["replicate_id"] for c in combos]
        assert reps == expected_reps, (set_name, reps)
        for name in (wo_name, full_name):
            if name not in cache:
                cache[name] = _by_replicate(name)
        wo_reps = sorted(_quiet(wo_name), key=lambda c: c["replicate_id"])
        assert [c["replicate_id"] for c in wo_reps] == expected_reps, (wo_name, "write-only replicate ids differ")
        assert set(expected_reps) <= set(cache[full_name]), (full_name, "Full set lacks replicates")

        for idx, c in enumerate(combos):
            rep = c["replicate_id"]
            wo, full = cache[wo_name][rep], cache[full_name][rep]
            a = c["comparison_inputs"]

            d_full = _diff(a, full["comparison_inputs"])
            assert set(d_full) == DIFF_VS_FULL, (set_name, rep, "vs Full", d_full)
            d_wo = _diff(a, wo["comparison_inputs"])
            assert set(d_wo) == DIFF_VS_WRITE_ONLY, (set_name, rep, "vs write-only", d_wo)
            assert a["myth_freeze_after_first"] is True
            assert "partner_myth_visibility" not in a
            assert a["myth_writing_later_rounds"] == full["comparison_inputs"]["myth_writing_later_rounds"]
            assert a["myth_writing_later_rounds"].startswith(PARTNER_HEADER + "\n{other_agent_myth}"), set_name

            for other in (wo, full):
                assert c["game_params"] == other["game_params"], (set_name, rep, "game_params")
                assert c["task_order"] == other["task_order"], (set_name, rep, "task_order")
                assert c.get("agent_models") == other.get("agent_models"), (set_name, rep, "agent order")
                assert resolve_protocol_seeds(c["game_params"], c) == resolve_protocol_seeds(other["game_params"], other)
            assert c["task_order"] == (["myth", "game"] if matched_order == "myth_game" else ["game", "myth"])
            assert c["game_params"]["memory_capacity"] == 6
            assert c["game_params"]["chat_memory_mode"] == "memory_primary"
            assert c["game_params"]["num_agents"] == 2 and c["game_params"]["num_turns"] == NUM_TURNS

            plans, wo_plans = _agent_plans(c), _agent_plans(wo)
            for aid, ap in plans.items():
                assert ap["policy"] == EXPECTED_POLICIES[ap["model"]], (set_name, aid, ap["policy"])
                assert ap["model"] == wo_plans[aid]["model"], (set_name, aid)
                if ap["model"] == GEMINI:
                    assert ap == wo_plans[aid], (set_name, aid, "Gemini request differs from write/read")

            game, myth_writer = build_noisy_protocol(c, idx)
            assert myth_writer.myth_freeze_after_first is True
            assert myth_writer.partner_myth_visibility == "partner"
            assert "{other_agent_myth}" in myth_writer.later_rounds_template
            assert len(game.defector_agent_ids) == 0 and game.random_defection_probability == 0
            assert not game.punishment_enabled

            out_path = expected_output_path(c, set_name, idx, OUTPUT)
            jobs.append((set_name, idx, c, out_path, matched_order, full_name, full_key))

    assert len(jobs) == EXPECTED_RUNS, len(jobs)
    assert len({str(j[3]) for j in jobs}) == EXPECTED_RUNS, "Duplicate output paths!"
    # Most expensive (Sonnet-heavy) first.
    jobs.sort(key=lambda j: (-sum(ap["model"] == SONNET for ap in _agent_plans(j[2]).values()), j[2]["replicate_id"], j[0]))
    return jobs


def _call_cost(model, usage):
    ir, orr = RATES[model]
    out = (usage.get("output_tokens") or 0) + ((usage.get("reasoning_tokens") or 0) if model in SEPARATE_REASONING else 0)
    return ((usage.get("input_tokens") or 0) * ir + out * orr) / 1e6


def full_final_path(full_name, full_key, rep, data_root=DATA):
    base = Path(data_root) / FULL_OUTPUTS[full_key] / full_name
    hits = [
        p for p in base.glob(f"**/{GAME_PARAMS}/*_rep{rep:02d}_*.json")
        if not any(s in p.name for s in (".results.", ".checkpoint", "receipt"))
    ]
    assert len(hits) == 1, (full_name, rep, [str(h) for h in hits])
    return hits[0]


def frozen_cost_from_full(d):
    """Frozen-condition cost of a Full final: every game call plus the first myth call per agent.

    Uses the receipt path (agents[*].interaction_history[*].response.usage, LLM-sourced);
    format retries are included because they are billed.
    """
    by_model, full_by_model = {}, {}
    for agent in d["agents"].values():
        model = agent["model"]
        for ev in agent.get("interaction_history", []):
            resp = ev.get("response") or {}
            if resp.get("response_source", "llm") != "llm" or not resp.get("usage"):
                continue
            cost = _call_cost(model, resp["usage"])
            full_by_model[model] = full_by_model.get(model, 0.0) + cost
            md = ev.get("metadata") or {}
            if md.get("task") == "game" or (md.get("task") == "myth" and md.get("round") == FIRST_MYTH_ROUND):
                by_model[model] = by_model.get(model, 0.0) + cost
    return by_model, full_by_model


def estimate(jobs, data_root=DATA):
    frozen, full = {m: 0.0 for m in RATES}, {m: 0.0 for m in RATES}
    for job in jobs:
        _, _, c, _, _, full_name, full_key = job
        d = json.loads(full_final_path(full_name, full_key, c["replicate_id"], data_root).read_text(encoding="utf-8"))
        fz, fl = frozen_cost_from_full(d)
        for m, v in fz.items():
            frozen[m] += v
        for m, v in fl.items():
            full[m] += v
    return frozen, full


def _template_prompt(template, partner_first, own_first):
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    _check(fields <= {"other_agent_myth", "last_myth"}, "unsupported later-round template fields", fields)
    return template.format(other_agent_myth=partner_first, last_myth=own_first).lstrip()


def audit_final(d, plans, later_template, num_turns=NUM_TURNS):
    """Protocol checks on a loaded final; raises AuditError / ErroredCall. Pure (no disk, no network)."""
    m = d["run_metadata"]
    _check(m.get("myth_freeze_after_first") is True, "run_metadata.myth_freeze_after_first not set")
    proto = ((m.get("experiment_condition") or {}).get("protocol") or {}).get("myth") or {}
    _check(proto.get("freeze_after_first") is True, "experiment_condition protocol.myth.freeze_after_first not set")
    _check("partner_myth_visibility" not in proto, "partner myths hidden", proto.get("partner_myth_visibility"))
    history = d["conversation_history"]
    _check(len(history) == num_turns, "rounds", len(history))
    _check(set(d["agents"]) == set(plans), "agents", sorted(d["agents"]))

    first_myths = history[0].get("myths") or {}
    _check(set(first_myths) == set(plans), "round-1 myths missing", sorted(first_myths))
    allowed_format_errors = {"InvalidGameResponseError", "InvalidMythResponseError"}
    calls, format_retries = 0, 0
    cost = {}

    for aid, agent in d["agents"].items():
        expected = plans[aid]
        model = expected["model"]
        _check(agent["model"] == model, aid, "model", agent["model"])
        partner = next(p for p in plans if p != aid)
        own_first, partner_first = first_myths[aid], first_myths[partner]
        frozen_prompt = _template_prompt(later_template, partner_first, own_first)
        _check(PARTNER_HEADER + "\n" + partner_first in frozen_prompt, aid, "frozen prompt lacks the partner's first myth")

        accepted_myth_rounds, frozen_rounds, game_rounds = [], [], []
        frozen_pairs_seen = 0
        for ev in agent.get("interaction_history", []):
            md = ev.get("metadata") or {}
            task, rnd = md.get("task"), md.get("round")
            resp = ev.get("response") or {}
            source = resp.get("response_source", "llm")
            err = ev.get("error")
            if err and err.get("type") not in allowed_format_errors:
                raise ErroredCall(f"{aid} interaction {ev.get('interaction_index')}: {err}")

            if source == "frozen_no_call":
                _check(task == "myth" and not err, aid, rnd, "frozen entry is not a clean myth entry")
                _check(resp.get("usage") is None, aid, rnd, "frozen entry carries a usage record")
                _check(md.get("frozen_from_round") == FIRST_MYTH_ROUND, aid, rnd, "frozen_from_round", md.get("frozen_from_round"))
                _check(resp.get("content") == own_first, aid, rnd, "frozen myth differs from the first myth")
                _check(ev.get("prompt") == frozen_prompt, aid, rnd, "frozen prompt differs from the Full later-round prompt")
                _check((ev.get("messages_sent") or [{}])[-1] == {"role": "user", "content": frozen_prompt}, aid, rnd, "frozen messages_sent")
                frozen_rounds.append(rnd)
                continue
            _check(source == "llm", aid, rnd, "unexpected response_source", source)

            u = resp.get("usage") or {}
            _check(u.get("request_settings") == expected, aid, rnd, "request_settings differ from plan")
            if u.get("outcome") == "error":
                raise ErroredCall(f"{aid} interaction {ev.get('interaction_index')}: outcome=error")
            _check(u.get("outcome") == "complete" and u.get("finish_reason") not in TRUNCATION_REASONS,
                   aid, rnd, u.get("outcome"), u.get("finish_reason"))
            upstream = expected["policy"].get("upstream")
            if upstream is not None:
                _check(_provider_slug(u.get("response_provider")) == upstream, aid, rnd,
                       "response_provider", u.get("response_provider"), "pinned", upstream)
                _check(u.get("response_model") == expected["provider_model"], aid, rnd,
                       "response_model", u.get("response_model"))
            else:
                _check(model_matches(expected["provider_model"], u.get("response_model")), aid, rnd,
                       "response_model", u.get("response_model"))
            calls += 1
            cost[model] = cost.get(model, 0.0) + _call_cost(model, u)
            if err:
                format_retries += 1
                continue
            if task == "myth":
                accepted_myth_rounds.append(rnd)
                _check(resp.get("content") == own_first, aid, rnd, "accepted myth differs from round-1 stored myth")
            elif task == "game":
                game_rounds.append(rnd)
                msgs = ev.get("messages_sent") or []
                for i, msg in enumerate(msgs[:-1]):
                    if msg.get("role") == "user" and msg.get("content") == frozen_prompt:
                        _check(msgs[i + 1].get("role") == "assistant" and msgs[i + 1].get("content") == own_first,
                               aid, rnd, "memory holds a frozen prompt without the frozen myth")
                        frozen_pairs_seen += 1

        _check(accepted_myth_rounds == [FIRST_MYTH_ROUND], aid, "real myth calls", accepted_myth_rounds)
        _check(sorted(frozen_rounds) == list(range(FIRST_MYTH_ROUND + 1, num_turns + 1)), aid, "frozen rounds", frozen_rounds)
        _check(sorted(game_rounds) == list(range(1, num_turns + 1)), aid, "game calls", game_rounds)
        _check(frozen_pairs_seen > 0, aid, "no game call saw a frozen exchange in memory")

        for r in range(FIRST_MYTH_ROUND + 1, num_turns + 1):
            entry = history[r - 1]
            _check((entry.get("myths") or {}).get(aid) == own_first, aid, r, "conversation_history myth differs from first myth")
            rec = (entry.get("myth_responses") or {}).get(aid) or {}
            _check(rec.get("frozen_from_round") == FIRST_MYTH_ROUND and rec.get("response_source") == "frozen_no_call"
                   and rec.get("usage") is None, aid, r, "myth_responses record not marked frozen", rec.get("response_source"))
        rec1 = (history[0].get("myth_responses") or {}).get(aid) or {}
        _check(rec1.get("response_source", "llm") == "llm" and "frozen_from_round" not in rec1, aid, "round-1 myth not a real call")

    return {"calls": calls, "format_retries": format_retries, "cost_by_model": cost}


def quarantine(job, reason):
    path = job[3]
    stem = path.with_suffix("")
    target = DATA / OUTPUT / "quarantine" / f"{stem.name}_{time.strftime('%Y%m%dT%H%M%S')}"
    target.mkdir(parents=True, exist_ok=True)
    for f in path.parent.glob(stem.name + ".*"):
        f.rename(target / f.name)
    (target / "QUARANTINE_REASON.txt").write_text(reason + "\n", encoding="utf-8")
    print(f"QUARANTINED {path.name}: {reason}", flush=True)


def audit(job):
    set_name, idx, c, path, matched_order, _, _ = job
    check_existing_final(path, c)
    d = json.loads(path.read_text(encoding="utf-8"))
    m = d["run_metadata"]
    assert m["defector_count"] == 0 and m["random_defection_probability"] == 0
    assert not m["code_dirty"], (set_name, "code_dirty=True")
    assert m["llm_request"] == c["request_plan"].as_dict()
    assert m["noise_config"] == c["game_params"]["noise_config"]
    try:
        stats = audit_final(d, _agent_plans(c), c["myth_writing_later_rounds"])
    except AuditError as exc:
        raise AuditError(f"{set_name} rep={c['replicate_id']}: {exc}") from None
    balances = d["conversation_history"][-1].get("balances") or {}
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "set": set_name,
        "matched_order": matched_order,
        "model": c["model"],
        "replicate_id": c["replicate_id"],
        "calls": stats["calls"],
        "format_retries": stats["format_retries"],
        "mean_final_resources": round(sum(balances.values()) / len(balances), 4),
        "standard_rate_usd_by_model": stats["cost_by_model"],
        "standard_rate_usd": sum(stats["cost_by_model"].values()),
    }


def _models_label(jobs):
    models = sorted({ap["model"] for j in jobs for ap in _agent_plans(j[2]).values()})
    names = {SONNET: "openrouter[amazon-bedrock]/claude-sonnet-4.5", NANO: "openrouter[azure]/gpt-5-nano",
             GEMINI: "vertex/gemini-3.7-flash"}
    return " + ".join(names[m] for m in models) or "none"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="plan, audit existing finals, print preflight (default)")
    mode.add_argument("--execute", action="store_true", help="run pending finals (paid)")
    mode.add_argument("--audit-only", action="store_true", help="audit finals; fail if any are pending")
    parser.add_argument("--workers", type=int, default=4, help="parallel runs (Azure is often overloaded; keep low)")
    args = parser.parse_args()
    assert 1 <= args.workers <= 16

    jobs = plan()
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

    est, full_equiv = estimate(pending)
    total = sum(est.values())
    short = {SONNET: "sonnet45", NANO: "gpt5nano", GEMINI: "gemini37"}
    per_model = ", ".join(f"{short[k]}=${v:.2f}" for k, v in est.items())
    cmd = f"python3 scripts/run_frozen_myth_ablation.py --execute --workers {args.workers}"
    print(f"VALIDATED TOTAL={len(jobs)} EXISTING={len(receipts)} PENDING={len(pending)} "
          f"FROZEN_AFTER_ROUND={FIRST_MYTH_ROUND} OPENROUTER_PINNED=1 VERTEX_GEMINI_37=1 NO_DEFECTORS=1", flush=True)
    print(f"MODEL={_models_label(pending)} N={len(pending)} WORKERS={args.workers} EST_COST=${total:.2f} "
          f"({per_model}; matched Full runs would cost ${sum(full_equiv.values()):.2f}) "
          f"CEILING=${COST_CEILING_USD:.0f} {'ABOVE_CEILING' if total >= COST_CEILING_USD else 'BELOW_CEILING'} CMD={cmd}",
          flush=True)

    if args.audit_only:
        assert not pending, f"{len(pending)} pending runs remain"
    elif not args.execute:
        return

    if args.execute and pending:
        # Same test as run_metadata.code_dirty (experiments/run_noisy_batch.py), untracked files included;
        # a dirty final would fail audit after it was paid for.
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        if status:
            raise SystemExit(f"Clean checkout required before paid execution; dirty:\n{status}")
        os.environ["HF_DATASET_AUTO_UPLOAD"] = "0"
        os.environ["TRUST_BATCH_QUIET"] = "1"
        logdir = str(DATA / OUTPUT / "worker_logs")
        workers = args.workers
        for attempt in range(1, 11):
            if not pending:
                break
            failed, quota_exhausted = [], False
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_missing_job, j[2], j[0], j[1], OUTPUT, logdir): j for j in pending}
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
                            raise RuntimeError(f"Worker failed ({res.get('worker_log')}): "
                                               f"{err_text.splitlines()[-1] if err_text else 'unknown'}")
                        rec = audit(j)
                        receipts.append(rec)
                        print(f"COMPLETE {len(receipts)}/{len(jobs)} [{j[4]}] {j[0]} rep={j[2]['replicate_id']} "
                              f"mean={rec['mean_final_resources']:.1f} cost=${rec['standard_rate_usd']:.3f}", flush=True)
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
                print(f"CONTINUATION: PENDING={len(pending)} WORKERS={workers} "
                      f"ADDED_EST_COST=${sum(estimate(pending)[0].values()):.2f} REASON=retry_attempt_{attempt + 1}",
                      flush=True)
                time.sleep(min(120, 2 ** (attempt + 2)))

    by_model = {}
    for r in receipts:
        for k, v in r["standard_rate_usd_by_model"].items():
            by_model[k] = by_model.get(k, 0.0) + v
    target = DATA / OUTPUT / "completion_receipt.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"runs": len(receipts), "standard_rate_usd": sum(by_model.values()),
                                  "standard_rate_usd_by_model": by_model, "finals": receipts}, indent=2) + "\n",
                      encoding="utf-8")
    print(f"AUDIT PASSED {len(receipts)}/{len(jobs)}; cost=${sum(by_model.values()):.2f} {by_model}; receipt={target}",
          flush=True)


if __name__ == "__main__":
    main()
