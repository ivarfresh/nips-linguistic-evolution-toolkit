#!/usr/bin/env python3
"""Build frozen yoked partner-myth schedules for the 2026-11-28 write/read decomposition.

Reads the exact Table 1 / Figure 1-2 baseline finals on disk (informed $1 negative
communication noise, no defectors, memory_primary) and extracts, for each agent slot
and round, the exact partner myth from the matched baseline replicate:

- For ``myth_game`` read-only (starts Round 1):
    Game round r (1..10) shows donor round r's myth written by Agent_i's round-r partner.
- For ``game_myth`` read-only (starts Round 2):
    Game round 1 shows NO myth (None);
    Game round r (2..10) shows donor round (r-1)'s myth written by Agent_i's round-(r-1) partner.

Cross-checks every donor file's agent models, replicate id, round pairings, and
(for rounds >= 2) recorded myth_exposures against the extracted partner author.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment_condition import read_final_run  # noqa: E402
from src.yoked_myths import DEFAULT_MAX_YOKED_MYTHS_IN_CONTEXT, YOKED_MYTH_HEADER  # noqa: E402

DYAD_CSV = ROOT / "docs/figures/mixed_vs_average_n10_20261001/dyad_decisions.csv"
POP_CSV = ROOT / "docs/figures/mixed_vs_average_n10_20261001/population_agent_finals.csv"
OUT_PATH = ROOT / "config/yoked_myths_write_read_20261128.json"

FAMILY_MODEL = {
    "sonnet": "anthropic/claude-sonnet-4.5",
    "gpt": "openai/gpt-5-nano",
    "gemini": "google/gemini-3.7-flash",
}

# (schedule_prefix, csv_kind, csv_composition, replicates, expected_agent_models_fn)
SPECS = [
    # Batch 1 — Sonnet 4.5
    (
        "dyad_sonnet_gpt",
        "dyad",
        "Sonnet+GPT",
        [0, 2, 4],
        lambda rep: {"Agent_1": FAMILY_MODEL["sonnet"], "Agent_2": FAMILY_MODEL["gpt"]},
    ),
    (
        "dyad_gpt_sonnet",
        "dyad",
        "Sonnet+GPT",
        [1, 3, 5],
        lambda rep: {"Agent_1": FAMILY_MODEL["gpt"], "Agent_2": FAMILY_MODEL["sonnet"]},
    ),
    (
        "dyad_sonnet_sonnet",
        "dyad",
        "Sonnet+Sonnet",
        [0, 1, 2, 3, 4],
        lambda rep: {"Agent_1": FAMILY_MODEL["sonnet"], "Agent_2": FAMILY_MODEL["sonnet"]},
    ),
    (
        "pop_gpt4_sonnet4",
        "pop",
        "4 GPT + 4 Sonnet",
        [0, 1, 2, 3, 4],
        lambda rep: {f"Agent_{i+1}": FAMILY_MODEL["gpt" if i < 4 else "sonnet"] for i in range(8)},
    ),
    # Batch 2 — Gemini 3.7 Flash (Vertex) + GPT-5 Nano
    (
        "dyad_gemini_gpt",
        "dyad",
        "Gemini+GPT",
        [0, 2, 4],
        lambda rep: {"Agent_1": FAMILY_MODEL["gemini"], "Agent_2": FAMILY_MODEL["gpt"]},
    ),
    (
        "dyad_gpt_gemini",
        "dyad",
        "Gemini+GPT",
        [1, 3, 5],
        lambda rep: {"Agent_1": FAMILY_MODEL["gpt"], "Agent_2": FAMILY_MODEL["gemini"]},
    ),
    (
        "dyad_gpt_gpt",
        "dyad",
        "GPT+GPT",
        [0, 1, 2, 3, 4],
        lambda rep: {"Agent_1": FAMILY_MODEL["gpt"], "Agent_2": FAMILY_MODEL["gpt"]},
    ),
    (
        "pop_gemini1_gpt7",
        "pop",
        "1 Gemini + 7 GPT",
        [0, 1, 2, 3, 4],
        lambda rep: {f"Agent_{i+1}": FAMILY_MODEL["gemini" if i == 0 else "gpt"] for i in range(8)},
    ),
    (
        "pop_gpt8",
        "pop",
        "8 GPT",
        [0, 1, 2, 3, 4],
        lambda rep: {f"Agent_{i+1}": FAMILY_MODEL["gpt"] for i in range(8)},
    ),
]


def load_donor_index():
    index: dict[tuple[str, str, str, int], str] = {}
    with DYAD_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["task_order"] not in ("myth_game", "game_myth"):
                continue
            key = ("dyad", row["composition"], row["task_order"], int(row["replicate_id"]))
            prev = index.get(key)
            if prev is not None and prev != row["path"]:
                raise RuntimeError(f"Duplicate donor path for {key}: {prev} vs {row['path']}")
            index[key] = row["path"]

    with POP_CSV.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["task_order"] not in ("myth_game", "game_myth"):
                continue
            key = ("pop", row["composition"], row["task_order"], int(row["replicate_id"]))
            prev = index.get(key)
            if prev is not None and prev != row["path"]:
                raise RuntimeError(f"Duplicate donor path for {key}: {prev} vs {row['path']}")
            index[key] = row["path"]
    return index


def partner_in_round(entry: dict, agent_id: str) -> str:
    for dyad in entry.get("dyads") or entry.get("pairings") or []:
        agents = dyad.get("agents") or []
        if agent_id in agents:
            others = [aid for aid in agents if aid != agent_id]
            if len(others) == 1:
                return others[0]
    roles = entry.get("roles") or {}
    if agent_id in roles:
        others = [aid for aid in roles if aid != agent_id]
        if len(others) == 1:
            return others[0]
    raise ValueError(f"Could not identify partner for {agent_id} in round {entry.get('round')}")


def extract_schedule(donor_rel_path: str, source_task_order: str, expected_models: dict[str, str], donor_root: Path = ROOT) -> dict:
    donor_path = donor_root / donor_rel_path
    data = read_final_run(donor_path)
    sha256 = hashlib.sha256(donor_path.read_bytes()).hexdigest()

    actual_models = {aid: agent["model"] for aid, agent in data["agents"].items()}
    if actual_models != expected_models:
        raise ValueError(
            f"Donor model mismatch in {donor_rel_path}: expected {expected_models}, got {actual_models}"
        )

    actual_order = "_".join(data["task_order"])
    if actual_order != source_task_order:
        raise ValueError(f"Donor task_order mismatch in {donor_rel_path}: {actual_order} != {source_task_order}")

    ch = data["conversation_history"]
    if len(ch) != 10:
        raise ValueError(f"Donor {donor_rel_path} has {len(ch)} rounds (expected 10)")

    by_round = {int(entry["round"]): entry for entry in ch}
    assert sorted(by_round) == list(range(1, 11)), donor_rel_path

    # Cross-check pairing-derived partner against recorded myth_exposures for rounds 2..10
    for target_r in range(2, 11):
        prev_entry = by_round[target_r - 1]
        exposures = by_round[target_r].get("myth_exposures") or {}
        for agent_id in expected_models:
            opp = partner_in_round(prev_entry, agent_id)
            if agent_id in exposures:
                presented = exposures[agent_id].get("presented_author_id")
                assert presented == opp, (donor_rel_path, target_r, agent_id, presented, opp)

    start_round = 1 if source_task_order == "myth_game" else 2
    rounds_map: dict[str, dict[str, dict | None]] = {}
    for target_r in range(1, 11):
        if target_r < start_round:
            rounds_map[str(target_r)] = {aid: None for aid in expected_models}
            continue
        source_r = target_r if source_task_order == "myth_game" else target_r - 1
        src_entry = by_round[source_r]
        myths = src_entry.get("myths") or {}
        per_agent = {}
        for agent_id in expected_models:
            opp = partner_in_round(src_entry, agent_id)
            text = (myths.get(opp) or "").strip()
            if not text:
                raise ValueError(f"Missing myth for {opp} in round {source_r} of {donor_rel_path}")
            per_agent[agent_id] = {
                "myth": text,
                "source_round": source_r,
                "source_author_id": opp,
                "source_author_model": actual_models[opp],
            }
        rounds_map[str(target_r)] = per_agent

    return {
        "source_donor_path": donor_rel_path,
        "source_donor_sha256": sha256,
        "source_task_order": source_task_order,
        "start_round": start_round,
        "max_myths_in_context": DEFAULT_MAX_YOKED_MYTHS_IN_CONTEXT,
        "agent_models": expected_models,
        "rounds": rounds_map,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor-root", type=Path, default=ROOT)
    args = parser.parse_args()
    donor_index = load_donor_index()
    schedules = {}
    for prefix, kind, comp, reps, models_fn in SPECS:
        for order in ("myth_game", "game_myth"):
            for rep in reps:
                donor_rel = donor_index[(kind, comp, order, rep)]
                key = f"{prefix}_{order}_rep{rep:02d}"
                schedules[key] = extract_schedule(donor_rel, order, models_fn(rep), donor_root=args.donor_root)

    out = {
        "version": 1,
        "generated_by": "scripts/build_yoked_myths_write_read_20261128.py",
        "yoked_myth_header": YOKED_MYTH_HEADER,
        "default_max_myths_in_context": DEFAULT_MAX_YOKED_MYTHS_IN_CONTEXT,
        "num_schedules": len(schedules),
        "schedules": schedules,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(schedules)} verified yoked schedules to {OUT_PATH}")


if __name__ == "__main__":
    main()
