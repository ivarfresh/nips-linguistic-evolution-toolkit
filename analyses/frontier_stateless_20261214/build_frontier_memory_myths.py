#!/usr/bin/env python3
"""Build the moral-judge-v2 input CSVs for the frontier memory contrast (no model calls).

DRAFT (2026-12-14), kept outside git in reports/agents/. Copy to
analyses/moral_judge_v2/build_frontier_memory_myths.py on the analysis branch before use.

Two dyad sets, Claude Opus 5 + GPT-5.6 Sol, myth orders only (game_myth, myth_game):
  memory     data/json/noise_experiments/frontier_mixed_main_20260928/
             frontier_main_mixed_dyad_{game_myth,myth_game}_{opus5_sol,sol_opus5}_n3   (12 runs)
  stateless  data/json/noise_experiments/frontier_stateless_dyads_20261214/
             frontier_stateless_dyad_{game_myth,myth_game}_{opus5_sol,sol_opus5}_n3    (12 runs)

One row per myth (run x round x agent), 12 runs x 10 rounds x 2 agents = 240 per set. Each
row carries a twin key (order, pair, rep) so a stateless dyad can be matched to its
with-memory twin (same replicate ids and paired seeds, see
scripts/build_frontier_stateless_dyads_config.py on branch frontier-stateless-dyads).

Finals come from the union of the set dir's *_receipt.json "finals" lists when any exist; otherwise from a glob
that skips quarantine/, worker_logs/, *.results.json and *.checkpoint.json.

  python3 build_frontier_memory_myths.py --which memory
  python3 build_frontier_memory_myths.py --which stateless --runs-root <dir holding data/json>
  python3 build_frontier_memory_myths.py --which both --out-dir /tmp/x   # dry check
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # repo root once copied into analyses/moral_judge_v2/
SETS = {
    "memory": ("frontier_mixed_main_20260928", "frontier_main_mixed_dyad_{order}_{pair}_n3"),
    "stateless": ("frontier_stateless_dyads_20261214", "frontier_stateless_dyad_{order}_{pair}_n3"),
}
ORDERS = ("game_myth", "myth_game")
PAIRS = ("opus5_sol", "sol_opus5")
FAMILY = {"claude-opus-5": "Opus", "gpt-5.6-sol": "Sol"}


def finals(runs_root: Path, which: str) -> list[Path]:
    out_dir, pattern = SETS[which]
    base = runs_root / "data/json/noise_experiments" / out_dir
    wanted = {pattern.format(order=o, pair=p) for o in ORDERS for p in PAIRS}
    paths: list[Path] = []
    for rec in sorted(base.glob("*_receipt.json")):
        data = json.loads(rec.read_text())
        for f in data.get("finals", []):
            if f.get("set") in wanted:
                p = Path(f["path"])
                paths.append(p if p.is_absolute() else runs_root / p)
    # union over all receipts (smoke_receipt.json + all_receipt.json ...); duplicates removed below
    if not paths:
        for s in sorted(wanted):
            for p in (base / s).rglob("*.json"):
                if p.name.endswith((".results.json", ".checkpoint.json")) or {"quarantine", "worker_logs"} & set(p.parts):
                    continue
                paths.append(p)
    return sorted(set(paths))


def build(runs_root: Path, which: str) -> pd.DataFrame:
    rows = []
    for path in finals(runs_root, which):
        run = json.loads(path.read_text())
        rm = run["run_metadata"]
        set_name = next(p for p in path.parts if p.startswith(("frontier_main_mixed_dyad_", "frontier_stateless_dyad_")))
        order = next(o for o in ORDERS if f"_{o}_" in set_name)
        pair = next(p for p in PAIRS if f"_{p}_n3" in set_name)
        rep = int(re.search(r"_rep(\d+)_", path.stem).group(1))
        models = rm["agent_models"]
        for e in run["conversation_history"]:
            for agent, text in (e.get("myths") or {}).items():
                fam = next(f for k, f in FAMILY.items() if k in models[agent])
                partner = next(a for a in models if a != agent)
                rows.append(dict(
                    myth_id=f"{path.stem}|r{e['round']}|{agent}", run_id=path.stem, set=set_name,
                    memory=which, chat_memory_mode=rm.get("chat_memory_mode"), order=order, pair=pair, rep=rep,
                    twin_key=f"{order}|{pair}|rep{rep:02d}", round=e["round"], agent=agent, family=fam,
                    partner_family=next(f for k, f in FAMILY.items() if k in models[partner]),
                    n_words=len(str(text).split()), text=text))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--which", choices=["memory", "stateless", "both"], required=True)
    ap.add_argument("--runs-root", default=str(ROOT), help="directory that holds data/json (default: repo root)")
    ap.add_argument("--out-dir", default=str(ROOT / "data/analysis/moral_judge_v2_20261211"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for which in (["memory", "stateless"] if args.which == "both" else [args.which]):
        df = build(Path(args.runs_root), which)
        if df.empty:
            print(f"{which}: no finals found under {args.runs_root}/data/json/noise_experiments/{SETS[which][0]}")
            continue
        path = out / f"frontier_{which}_dyad_myths.csv"
        df.to_csv(path, index=False)
        expected = 240
        flag = "" if len(df) == expected else f"  WARNING: expected {expected}"
        print(f"{which}: {df.run_id.nunique()} runs, {len(df)} myths{flag}, "
              f"{(df.n_words < 20).sum()} under 20 words (judge_fields skips these), "
              f"mean {df.n_words.mean():.0f} words -> {path}")
        print(df.groupby(["order", "pair"]).run_id.nunique().to_string())


if __name__ == "__main__":
    main()
