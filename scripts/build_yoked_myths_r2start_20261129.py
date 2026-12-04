#!/usr/bin/env python3
"""Build frozen R2-start (Option-1 exact baseline partner-myth clock) schedules for Sonnet+GPT myth_game."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_yoked_myths_write_read_20261128 import FAMILY_MODEL, load_donor_index, partner_in_round  # noqa: E402
from src.experiment_condition import read_final_run  # noqa: E402
from src.yoked_myths import DEFAULT_MAX_YOKED_MYTHS_IN_CONTEXT, YOKED_MYTH_HEADER  # noqa: E402

OUT_PATH = ROOT / "config/yoked_myths_write_read_r2start_20261129.json"

SPECS = [
    ("dyad_sonnet_gpt", [0, 2, 4], {"Agent_1": FAMILY_MODEL["sonnet"], "Agent_2": FAMILY_MODEL["gpt"]}),
    ("dyad_gpt_sonnet", [1, 3, 5], {"Agent_1": FAMILY_MODEL["gpt"], "Agent_2": FAMILY_MODEL["sonnet"]}),
]


def extract_r2start_schedule(donor_rel_path: str, expected_models: dict[str, str], donor_root: Path) -> dict:
    donor_path = donor_root / donor_rel_path
    data = read_final_run(donor_path)
    sha256 = hashlib.sha256(donor_path.read_bytes()).hexdigest()
    actual_models = {aid: agent["model"] for aid, agent in data["agents"].items()}
    assert actual_models == expected_models, (donor_rel_path, actual_models, expected_models)
    assert "_".join(data["task_order"]) == "myth_game", donor_rel_path

    by_round = {int(entry["round"]): entry for entry in data["conversation_history"]}
    assert sorted(by_round) == list(range(1, 11)), donor_rel_path

    # Option 1 (exact baseline partner-myth arrival clock for myth_game):
    # Round 1 game: None (0 partner myths);
    # Round r game (r=2..10): donor round (r-1)'s partner myth -> 0,1,2,3,3,3,3,3,3,3!
    rounds_map = {"1": {aid: None for aid in expected_models}}
    for target_r in range(2, 11):
        source_r = target_r - 1
        src_entry = by_round[source_r]
        myths = src_entry.get("myths") or {}
        per_agent = {}
        for aid in expected_models:
            opp = partner_in_round(src_entry, aid)
            text = (myths.get(opp) or "").strip()
            assert text, (donor_rel_path, source_r, opp)
            per_agent[aid] = {
                "myth": text,
                "source_round": source_r,
                "source_author_id": opp,
                "source_author_model": actual_models[opp],
            }
        rounds_map[str(target_r)] = per_agent

    return {
        "source_donor_path": donor_rel_path,
        "source_donor_sha256": sha256,
        "source_task_order": "myth_game",
        "start_round": 2,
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
    for prefix, reps, expected_models in SPECS:
        for rep in reps:
            donor_rel = donor_index[("dyad", "Sonnet+GPT", "myth_game", rep)]
            key = f"{prefix}_myth_game_r2start_rep{rep:02d}"
            schedules[key] = extract_r2start_schedule(donor_rel, expected_models, args.donor_root)
    payload = {
        "version": 1,
        "generated_by": "scripts/build_yoked_myths_r2start_20261129.py",
        "yoked_myth_header": YOKED_MYTH_HEADER,
        "default_max_myths_in_context": DEFAULT_MAX_YOKED_MYTHS_IN_CONTEXT,
        "num_schedules": len(schedules),
        "schedules": schedules,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(schedules)} verified R2-start schedules to {OUT_PATH}")


if __name__ == "__main__":
    main()
