#!/usr/bin/env python3
"""No-memory Opus 5 + GPT-5.6 Sol dyads (2026-12-14); dry-run by default.

18 runs: 3 task orders x 6 replicates, each the stateless twin of a main-frontier mixed dyad
from 2026-09-28 (see scripts/build_frontier_stateless_dyads_config.py for what changes).
The plan step proves, before any paid call, that each new combination differs from its
with-memory twin (same set shape, pair order and replicate id) only in the memory mode, the
later-round game prompts and the later-round myth prompt, with an identical request plan.
Finals are audited and priced with scripts/run_frontier_main_mixed.audit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_noisy_missing import expected_output_path, run_missing_job  # noqa: E402
from scripts.run_frontier_main_mixed import RATES, _quiet_combinations, audit, require  # noqa: E402
from src.utils import is_exhausted_quota  # noqa: E402

CONFIG = ROOT / "config/frontier_stateless_dyads_20261214.yaml"
OUTPUT = "frontier_stateless_dyads_20261214"
SHAPES = ("game", "game_myth", "myth_game")
PAIRS = {"opus5_sol": [0, 2, 4], "sol_opus5": [1, 3, 5]}
ALLOWED_DIFF = {"game_params", "trust_game_later_investor", "trust_game_later_trustee", "myth_writing_later_rounds"}
# Recorded with-memory cost per dyad, Opus 5 + Sol, 2026-09-28 receipt (all_receipt.json);
# a ceiling, since stateless prompts carry no replayed history.
EST_PER_DYAD = {"game": 0.088, "game_myth": 0.817, "myth_game": 0.850}


EXT_PAIRS = {"opus5_sol": list(range(6, 20, 2)), "sol_opus5": list(range(7, 20, 2))}


def cells():
    """(stateless set, with-memory twin set, shape, replicate ids, twin is a new run)."""
    out = [(f"frontier_stateless_dyad_{shape}_{pair}_n3", f"frontier_main_mixed_dyad_{shape}_{pair}_n3", shape, ids, False)
           for shape in SHAPES for pair, ids in PAIRS.items()]
    out += [(f"frontier_stateless_dyad_game_{pair}_ext", f"frontier_memory_dyad_game_{pair}_ext", "game", ids, True)
            for pair, ids in EXT_PAIRS.items()]
    return out


def plan():
    jobs = []
    for name, twin_name, shape, replicate_ids, twin_is_new in cells():
        if twin_is_new:
            # The with-memory extension must equal the recorded main set except for replicate ids.
            main = _quiet_combinations(twin_name.replace("frontier_memory_dyad_game_", "frontier_main_mixed_dyad_game_").replace("_ext", "_n3"), CONFIG)[0]
            for i, c in enumerate(_quiet_combinations(twin_name, CONFIG)):
                a, b = c["comparison_inputs"], main["comparison_inputs"]
                diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
                require(diff <= {"replicate_id"}, twin_name, i, sorted(diff))
                require(c["request_plan"].as_dict() == main["request_plan"].as_dict(), twin_name, "request plan")
                jobs.append({"name": twin_name, "index": i, "combo": c, "size": 2, "shape": shape,
                             "path": expected_output_path(c, twin_name, i, OUTPUT)})
        if True:
            new = _quiet_combinations(name, CONFIG)
            old = _quiet_combinations(twin_name, CONFIG)
            require([c["replicate_id"] for c in new] == replicate_ids == [c["replicate_id"] for c in old], name, "replicate ids")
            for i, (c, twin) in enumerate(zip(new, old)):
                a, b = c["comparison_inputs"], twin["comparison_inputs"]
                diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
                require(diff <= ALLOWED_DIFF, name, i, "unexpected input differences", sorted(diff - ALLOWED_DIFF))
                gp = {k for k in set(a["game_params"]) | set(b["game_params"]) if a["game_params"].get(k) != b["game_params"].get(k)}
                require(gp == {"chat_memory_mode"} and a["game_params"]["chat_memory_mode"] == "stateless", name, i, sorted(gp))
                require(c["request_plan"].as_dict() == twin["request_plan"].as_dict(), name, i, "request plan differs from twin")
                require(shape == "game" or "{last_myth}" not in a["myth_writing_later_rounds"], name, "own myth in myth prompt")
                require("{last_round_sent}" in a["trust_game_later_investor"] and "{last_round_sent}" in a["trust_game_later_trustee"],
                        name, "game prompts lack the last-round recap")
                jobs.append({"name": name, "index": i, "combo": c, "size": 2, "shape": shape,
                             "path": expected_output_path(c, name, i, OUTPUT)})
    require(len(jobs) == 46 and len({str(j["path"]) for j in jobs}) == 46, f"expected 46 unique jobs, found {len(jobs)}")
    jobs.sort(key=lambda j: (0 if "myth" in j["shape"] else 1, j["combo"]["replicate_id"], j["name"]))
    return jobs


STAGES = {
    "smoke": lambda j: j["name"] == "frontier_stateless_dyad_myth_game_opus5_sol_n3" and j["combo"]["replicate_id"] == 0,
    "all": lambda j: not j["name"].endswith("_ext"),
    "ext": lambda j: j["name"].endswith("_ext"),
}


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=sorted(STAGES), required=True)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    require(1 <= args.workers <= 20, "--workers must be 1-20")
    selected = [j for j in plan() if STAGES[args.stage](j)]
    receipts, pending = [], []
    for j in selected:
        (receipts if j["path"].exists() else pending).append(j)
    receipts = [audit(j) for j in receipts]
    est = sum(EST_PER_DYAD[j["shape"]] for j in pending)
    print(f"VALIDATED STAGE={args.stage} N={len(selected)} EXISTING={len(receipts)} PENDING={len(pending)}", flush=True)
    print(f"MODEL=mixed(claude-opus-5,gpt-5.6-sol) N={len(pending)} WORKERS={min(args.workers, max(1, len(pending)))} "
          f"EST_COST=${est:.2f} (ceiling from with-memory receipts)", flush=True)
    if not args.execute:
        print("DRY RUN: pass --execute to launch", flush=True)
        return
    if pending:
        require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip(), "Clean checkout required")
        os.environ["HF_DATASET_AUTO_UPLOAD"] = "0"
        os.environ["TRUST_BATCH_QUIET"] = "1"
        logdir = str(ROOT / "data/json/noise_experiments" / OUTPUT / "worker_logs")
        workers = min(args.workers, len(pending))
        for attempt in range(1, 11):
            if not pending:
                break
            failed, quota_exhausted = [], False
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_missing_job, j["combo"], j["name"], j["index"], OUTPUT, logdir): j for j in pending}
                for f in as_completed(futures):
                    j = futures[f]
                    if f.cancelled():
                        failed.append(j)
                        continue
                    try:
                        result = f.result()
                        if not result.get("success") and is_exhausted_quota(result.get("error", "")):
                            quota_exhausted = True
                            for queued in futures:
                                queued.cancel()
                        if not result.get("success"):
                            raise RuntimeError(f"Worker failed; inspect {result.get('worker_log')}: {str(result.get('error'))[:300]}")
                        receipt = audit(j)
                        receipts.append(receipt)
                        print(f"COMPLETE {len(receipts)}/{len(selected)} {j['name']} index={j['index']} calls={receipt['calls']} "
                              f"cost=${receipt['standard_rate_usd']:.3f}", flush=True)
                    except Exception as e:
                        print(f"FAILED {j['name']} index={j['index']} {type(e).__name__}: {e}", flush=True)
                        if j["path"].exists():
                            raise
                        failed.append(j)
            if quota_exhausted:
                raise RuntimeError("Provider credits exhausted; top up before resuming. Completed finals preserved.")
            pending = failed
            if pending:
                if attempt == 10:
                    raise RuntimeError(f"{len(pending)} runs failed after ten attempts")
                workers = max(1, min(workers, len(pending)) // 2)
                print(f"CONTINUATION PENDING={len(pending)} WORKERS={workers} ATTEMPT={attempt + 1}", flush=True)
                time.sleep(min(60, 2 ** attempt))
    by_model = {k: sum(r["standard_rate_usd_by_model"][k] for r in receipts) for k in RATES}
    target = ROOT / "data/json/noise_experiments" / OUTPUT / f"{args.stage}_receipt.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"stage": args.stage, "runs": len(receipts), "standard_rate_usd": sum(r["standard_rate_usd"] for r in receipts),
                                  "standard_rate_usd_by_model": by_model, "finals": receipts}, indent=2) + "\n")
    print(f"AUDIT PASSED {len(receipts)}/{len(selected)}; cost=${sum(by_model.values()):.2f}; receipt={target}", flush=True)


if __name__ == "__main__":
    main()
