#!/usr/bin/env python3
"""Round-by-round send and return trajectories for the frozen-myth ablation (dyads).

Question: does rewriting myths every round sustain cooperation, or does one early myth
anchor behaviour on its own? In the Frozen arm each agent writes one myth and that myth
(plus the partner's first myth) is reinserted unchanged in every later myth step.

Arms per dyad composition x task order:
  - Game only, Write + read ("Full"), Write only, Read only: existing finals listed in
    docs/research/write_read_decomposition_20261128/per_run.csv (the read_r2 arm is left out).
  - Frozen: final JSONs found under data/json/noise_experiments/frozen_myth_ablation_20261211/
    (run_metadata.myth_freeze_after_first true, 10 rounds). Skipped cleanly when none exist.

Metrics match analyses/mixed_model_cooperation_per_round.py and Ivar's write/read per-round
script: decision-level amounts (``sent``/``received``/``returned``, not ``*_communicated``).
  - send fraction (round r, run) = mean(sent / $5) over the round's senders
  - return ratio  (round r, run) = sum(returned) / sum(received) over receivers with received > 0
  - line = mean over runs; band = 95% t-interval over runs (clipped to [0, 1]).
    Frozen and Full get bands; the other arms are thin reference lines without bands.

Outputs (default --out-dir docs/research/frozen_myth_ablation_20261211/):
  fig_frozen_dyads_send_per_round.{png,pdf,svg}
  fig_frozen_dyads_return_per_round.{png,pdf,svg}
  per_agent_round.csv   one row per run x round x acting agent (model, role, amounts)
  per_run_round.csv     one row per run x round (metrics, route and provenance columns)
  per_round_stats.csv   mean, sd, 95% CI per composition x order x arm x round x metric
  runs.csv              one row per run (routes, first sender, frozen-marker check)

Route columns: ``routes`` lists, per model, the pinned OpenRouter upstream read from
agents[*].interaction_history[*].response.usage.request_settings.policy.upstream (``-`` when
the model's calls carry none, e.g. direct providers or Vertex). ``any_upstream`` is true when
any call in the run used a pinned upstream (the new routes).

No model calls. Usage: python analyses/plot_frozen_myth_round_by_round.py
       [--frozen-dir DIR] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyses._shared import configure_matplotlib  # noqa: E402
from analyses.plot_write_read_decomposition import DYAD_COLS  # noqa: E402

PER_RUN_CSV = ROOT / "docs/research/write_read_decomposition_20261128/per_run.csv"
FROZEN_DIR = ROOT / "data/json/noise_experiments/frozen_myth_ablation_20261211"
OUT_DIR = ROOT / "docs/research/frozen_myth_ablation_20261211"
ENDOWMENT = 5.0
NUM_ROUNDS = 10
ARMS = ["game", "write", "read", "full", "frozen"]

# Composition keys of per_run.csv, keyed by the sorted pair of model families.
FAMILY = {
    "anthropic/claude-sonnet-4.5": "Sonnet",
    "openai/gpt-5-nano": "GPT",
    "google/gemini-3.7-flash": "Gemini",
}
COMPOSITION_BY_FAMILIES = {
    ("Sonnet", "Sonnet"): "Sonnet + Sonnet (dyad)",
    ("GPT", "GPT"): "GPT + GPT (dyad)",
    ("GPT", "Sonnet"): "Sonnet + GPT (dyad)",
    ("GPT", "Gemini"): "Gemini + GPT (dyad)",
}

# Thin reference lines (no band): palette of the write/read figures.
REF_STYLE = {
    "game":  dict(color="#777777", ls="-", marker="o", ms=2.6, lw=1.2, alpha=0.8, zorder=2),
    "write": dict(color="#5b74b0", ls="-", marker="s", ms=2.6, lw=1.2, alpha=0.8, zorder=2),
    "read":  dict(color="#d96fae", ls="-", marker="^", ms=2.8, lw=1.2, alpha=0.8, zorder=2),
}
# Highlighted arms (thick, with 95% CI band). Frozen uses a colour outside the old palette.
FULL_STYLE = {
    "myth_game": dict(color="#4ea88a", ls="-", marker="D", ms=3.6, lw=2.4, alpha=1.0, zorder=4),
    "game_myth": dict(color="#ec7d50", ls="-", marker="D", ms=3.6, lw=2.4, alpha=1.0, zorder=4),
}
FROZEN_STYLE = dict(color="#1f2a44", ls="--", marker="P", ms=4.6, lw=2.6, alpha=1.0, zorder=5)
ARM_LABEL = {"game": "Game only", "write": "Write only", "read": "Read only",
             "full": "Write + read", "frozen": "Frozen myth"}

METRICS = {
    "send": ("send_fraction", "Send fraction (sent / $5)"),
    "return": ("return_ratio", "Return ratio (returned / received)"),
}


# --------------------------------------------------------------------------- extraction

def round_dyads(entry: dict) -> list[dict]:
    dyads = entry.get("dyads") or []
    if not dyads and entry.get("sent") is not None:
        dyads = [entry]
    return dyads


def route_info(data: dict) -> tuple[str, bool, str]:
    """Per-model pinned upstream and provider endpoints, from recorded request settings."""
    upstreams: dict[str, set] = {}
    endpoints: dict[str, set] = {}
    for agent in (data.get("agents") or {}).values():
        for inter in agent.get("interaction_history") or []:
            usage = (inter.get("response") or {}).get("usage") or {}
            rs = usage.get("request_settings")
            if not isinstance(rs, dict):
                continue  # e.g. frozen myth steps (no call) or old records
            model = rs.get("model") or inter.get("model") or agent.get("model") or "?"
            up = (rs.get("policy") or {}).get("upstream")
            upstreams.setdefault(model, set())
            if up:
                upstreams[model].add(up)
            if rs.get("endpoint"):
                endpoints.setdefault(model, set()).add(rs["endpoint"])
    routes = "|".join(
        f"{m}={'+'.join(sorted(u)) or '-'}" for m, u in sorted(upstreams.items())
    )
    eps = "|".join(f"{m}={'+'.join(sorted(e))}" for m, e in sorted(endpoints.items()))
    return routes, any(upstreams.values()), eps


def _is_frozen_response(resp) -> bool:
    return isinstance(resp, dict) and (
        resp.get("response_source") == "frozen_no_call" or "frozen_from_round" in resp)


def frozen_marker_rounds(data: dict) -> int:
    """Number of rounds in which EVERY agent's myth response is a frozen re-insertion.

    Frozen runs mark later myth steps as conversation_history[r]["myth_responses"][agent] =
    {..., "usage": None, "response_source": "frozen_no_call", "frozen_from_round": <r0>}
    (src/simulation.py). ``myths`` holds the same text without a marker, and ``myth_exposures``
    is written normally, so only ``myth_responses`` is read here.
    """
    n = 0
    for entry in data.get("conversation_history") or []:
        responses = entry.get("myth_responses") or {}
        if responses and all(_is_frozen_response(r) for r in responses.values()):
            n += 1
    return n


def extract_run(path: Path, rel: str) -> tuple[list[dict], list[dict], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rm = data.get("run_metadata") or {}
    agent_models = rm.get("agent_models") or {}
    default_model = rm.get("model")

    def model_of(aid):
        return agent_models.get(aid) or (data.get("agents", {}).get(aid) or {}).get("model") or default_model

    agent_rows, round_rows = [], []
    first_sender = None
    for entry in data.get("conversation_history") or []:
        r = int(entry["round"])
        dyads = round_dyads(entry)
        sends, recv_pairs = [], []
        for dy in dyads:
            inv, tru = dy.get("investor"), dy.get("trustee")
            if r == 1 and first_sender is None and inv:
                first_sender = model_of(inv)
            if dy.get("sent") is not None:
                sent = float(dy["sent"])
                sends.append(sent)
                agent_rows.append({"round": r, "agent_id": inv, "model": model_of(inv),
                                   "role": "investor", "sent": sent, "received": np.nan,
                                   "returned": np.nan})
            if dy.get("received") is not None and dy.get("returned") is not None:
                rec, ret = float(dy["received"]), float(dy["returned"])
                agent_rows.append({"round": r, "agent_id": tru, "model": model_of(tru),
                                   "role": "trustee", "sent": np.nan, "received": rec,
                                   "returned": ret})
                if rec > 0:
                    recv_pairs.append((rec, ret))
        round_rows.append({
            "round": r,
            "send_fraction": float(np.mean(sends) / ENDOWMENT) if sends else np.nan,
            "return_ratio": (float(sum(b for _, b in recv_pairs) / sum(a for a, _ in recv_pairs))
                             if recv_pairs else np.nan),
        })

    routes, any_up, eps = route_info(data)
    families = tuple(sorted(FAMILY.get(m, m) for m in agent_models.values()))
    run = {
        "path": rel,
        "source_dir": rel.split("/")[3] if rel.count("/") >= 3 else "",
        "replicate_id": rm.get("replicate_id"),
        "task_order": "_".join(data.get("task_order") or []),
        "n_rounds": len(round_rows),
        "first_sender_model": first_sender,
        "routes": routes,
        "any_upstream": bool(any_up),
        "endpoints": eps,
        "myth_freeze_after_first": bool(rm.get("myth_freeze_after_first", False)),
        "frozen_marker_rounds": frozen_marker_rounds(data),
        "inferred_composition": COMPOSITION_BY_FAMILIES.get(families),
        "num_agents": rm.get("num_agents"),
    }
    return agent_rows, round_rows, run


def existing_runs() -> pd.DataFrame:
    per_run = pd.read_csv(PER_RUN_CSV)
    per_run = per_run[(per_run["kind"] == "dyad") & per_run["arm"].isin(ARMS)]
    return per_run[["composition", "order", "arm", "replicate_id", "path"]].copy()


def frozen_runs(frozen_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Final frozen JSONs as rows of (composition, order, arm, replicate_id, path)."""
    issues: list[str] = []
    if not frozen_dir.exists():
        return pd.DataFrame(columns=["composition", "order", "arm", "replicate_id", "path"]), [
            f"frozen dir missing: {frozen_dir} (Frozen arm skipped)"]
    rows = []
    for p in sorted(frozen_dir.rglob("*.json")):
        name = p.name
        if name.endswith((".results.json", ".checkpoint.json")) or "receipt" in name or "manifest" in name:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append(f"unreadable {p}: {exc}")
            continue
        if not isinstance(data, dict) or "conversation_history" not in data:
            continue
        rm = data.get("run_metadata") or {}
        rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        if not rm.get("myth_freeze_after_first"):
            issues.append(f"skip (no myth_freeze_after_first flag): {rel}")
            continue
        if len(data["conversation_history"]) != NUM_ROUNDS:
            issues.append(f"skip (incomplete, {len(data['conversation_history'])} rounds): {rel}")
            continue
        fams = tuple(sorted(FAMILY.get(m, m) for m in (rm.get("agent_models") or {}).values()))
        comp = COMPOSITION_BY_FAMILIES.get(fams)
        if comp is None:
            issues.append(f"skip (unknown composition {fams}): {rel}")
            continue
        order = "_".join(data.get("task_order") or [])
        if order not in ("myth_game", "game_myth"):
            issues.append(f"skip (task order {order}): {rel}")
            continue
        rows.append({"composition": comp, "order": order, "arm": "frozen",
                     "replicate_id": rm.get("replicate_id"), "path": rel})
    df = pd.DataFrame(rows, columns=["composition", "order", "arm", "replicate_id", "path"])
    if df.empty:
        issues.append(f"no complete frozen runs under {frozen_dir} (Frozen arm skipped)")
    return df, issues


def collect(frozen_dir: Path):
    runs = existing_runs()
    fz, issues = frozen_runs(frozen_dir)
    runs = pd.concat([runs, fz], ignore_index=True)

    cache = {}
    for rel in runs["path"].unique():
        p = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        cache[rel] = extract_run(p, rel)

    agent_rows, round_rows, run_rows = [], [], []
    for _, row in runs.iterrows():
        a_rows, r_rows, info = cache[row["path"]]
        key = {"composition": row["composition"], "order": row["order"], "arm": row["arm"],
               "replicate_id": int(row["replicate_id"]) if pd.notna(row["replicate_id"]) else -1}
        prov = {k: info[k] for k in ("first_sender_model", "routes", "any_upstream",
                                     "myth_freeze_after_first", "source_dir")}
        for ar in a_rows:
            agent_rows.append({**key, **ar, "any_upstream": info["any_upstream"], "path": row["path"]})
        for rr in r_rows:
            round_rows.append({**key, **rr, **prov, "path": row["path"]})
        run_rows.append({**key, **info})

        # Data checks.
        if info["n_rounds"] != NUM_ROUNDS:
            issues.append(f"{row['arm']} run has {info['n_rounds']} rounds: {row['path']}")
        if info["inferred_composition"] and info["inferred_composition"] != row["composition"]:
            issues.append(f"composition mismatch ({info['inferred_composition']} vs "
                          f"{row['composition']}): {row['path']}")
        if row["arm"] == "frozen":
            # A frozen run should carry markers on every myth step after the first (9 rounds).
            if info["frozen_marker_rounds"] < NUM_ROUNDS - 1:
                issues.append(f"frozen run has frozen markers in only {info['frozen_marker_rounds']} "
                              f"rounds (expected {NUM_ROUNDS - 1}): {row['path']}")
        elif info["frozen_marker_rounds"]:
            issues.append(f"non-frozen run carries frozen markers: {row['path']}")
    return (pd.DataFrame(agent_rows), pd.DataFrame(round_rows), pd.DataFrame(run_rows), issues)


# --------------------------------------------------------------------------- statistics

def compute_stats(round_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, (col, _) in METRICS.items():
        for (comp, order, arm, r), grp in round_df.groupby(
            ["composition", "order", "arm", "round"], sort=True
        ):
            vals = grp[col].dropna().to_numpy(dtype=float)
            n = len(vals)
            mean = float(vals.mean()) if n else np.nan
            sd = float(vals.std(ddof=1)) if n > 1 else np.nan
            half = float(sps.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
            rows.append({
                "composition": comp, "order": order, "arm": arm, "round": int(r),
                "metric": metric, "n_runs_total": int(len(grp)), "n_runs_defined": n,
                "mean": mean, "sd": sd,
                "ci95_low": mean - half if n > 1 else np.nan,
                "ci95_high": mean + half if n > 1 else np.nan,
                "n_runs_any_upstream": int(grp["any_upstream"].sum()),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- plotting

def plot_grid(stats: pd.DataFrame, metric: str, stem: str, out_dir: Path, n_by_cell: dict) -> None:
    configure_matplotlib()
    _, ylabel = METRICS[metric]
    row_specs = [("myth_game", "Myth → Game"), ("game_myth", "Game → Myth")]
    sub = stats[stats["metric"] == metric]
    have_frozen = (sub["arm"] == "frozen").any()

    fig, axes = plt.subplots(2, len(DYAD_COLS), figsize=(16.0, 7.8),
                             sharex=True, sharey=True, squeeze=False)
    for r_idx, (order_key, row_label) in enumerate(row_specs):
        for c_idx, (comp_key, title) in enumerate(DYAD_COLS):
            ax = axes[r_idx, c_idx]
            for arm in ["game", "write", "read", "full", "frozen"]:
                d = sub[(sub["composition"] == comp_key) & (sub["order"] == order_key)
                        & (sub["arm"] == arm)].sort_values("round")
                if d.empty:
                    continue
                st = (FROZEN_STYLE if arm == "frozen" else
                      FULL_STYLE[order_key] if arm == "full" else REF_STYLE[arm])
                x = d["round"].to_numpy()
                if arm in ("full", "frozen"):
                    lo = np.clip(d["ci95_low"].to_numpy(dtype=float), 0.0, 1.0)
                    hi = np.clip(d["ci95_high"].to_numpy(dtype=float), 0.0, 1.0)
                    ok = ~(np.isnan(lo) | np.isnan(hi))
                    ax.fill_between(x[ok], lo[ok], hi[ok], color=st["color"],
                                    alpha=0.14, linewidth=0, zorder=1)
                ax.plot(x, d["mean"].to_numpy(), color=st["color"], linestyle=st["ls"],
                        marker=st["marker"], markersize=st["ms"], linewidth=st["lw"],
                        alpha=st["alpha"], zorder=st["zorder"])
            n_full = n_by_cell.get((comp_key, order_key, "full"), 0)
            n_fz = n_by_cell.get((comp_key, order_key, "frozen"), 0)
            ax.text(0.98, 0.03, f"n: Write + read {n_full}, Frozen {n_fz}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color="#555555",
                    zorder=6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            if metric == "return":
                ax.axhline(1 / 3, color="#bbbbbb", linewidth=0.9, linestyle="--", zorder=0)
                ax.axhline(0.5, color="#bbbbbb", linewidth=0.9, linestyle=":", zorder=0)
            ax.set_xticks(range(1, NUM_ROUNDS + 1))
            ax.set_xlim(0.6, NUM_ROUNDS + 0.4)
            ax.set_ylim(-0.02, 1.04)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.grid(alpha=0.22)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if r_idx == 0:
                ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
            else:
                ax.set_xlabel("Round", fontsize=11)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=12, fontweight="bold", labelpad=14)

    def h(st, label):
        return Line2D([], [], color=st["color"], linestyle=st["ls"], marker=st["marker"],
                      markersize=st["ms"], linewidth=st["lw"], alpha=st["alpha"], label=label)

    handles = [h(FROZEN_STYLE, "Frozen myth (95% CI)" if have_frozen else "Frozen myth (no runs yet)"),
               h(FULL_STYLE["myth_game"], "Write + read, Myth → Game (95% CI)"),
               h(FULL_STYLE["game_myth"], "Write + read, Game → Myth (95% CI)"),
               h(REF_STYLE["game"], "Game only"),
               h(REF_STYLE["write"], "Write only"),
               h(REF_STYLE["read"], "Read only")]
    if metric == "return":
        handles += [Line2D([], [], color="#bbbbbb", linestyle="--", lw=1.2, label="1/3 = break even"),
                    Line2D([], [], color="#bbbbbb", linestyle=":", lw=1.2, label="1/2 = equal split")]
    fig.legend(handles=handles, loc="lower center", ncol=4 if len(handles) > 6 else 3,
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.supylabel(ylabel, fontsize=12, x=0.008)
    fig.tight_layout(rect=(0.032, 0.10, 1, 1), h_pad=1.8, w_pad=1.5)
    for ext in ("png", "pdf", "svg"):
        out = out_dir / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else 200, bbox_inches="tight", facecolor="white")
        print("Saved:", out)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frozen-dir", type=Path, default=FROZEN_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    agent_df, round_df, run_df, issues = collect(args.frozen_dir.resolve())
    stats = compute_stats(round_df)
    agent_df.to_csv(out_dir / "per_agent_round.csv", index=False)
    round_df.to_csv(out_dir / "per_run_round.csv", index=False)
    stats.to_csv(out_dir / "per_round_stats.csv", index=False)
    run_df.to_csv(out_dir / "runs.csv", index=False)
    for name in ("per_agent_round.csv", "per_run_round.csv", "per_round_stats.csv", "runs.csv"):
        print("Saved:", out_dir / name)

    n_by_cell = run_df.groupby(["composition", "order", "arm"]).size().to_dict()
    plot_grid(stats, "send", "fig_frozen_dyads_send_per_round", out_dir, n_by_cell)
    plot_grid(stats, "return", "fig_frozen_dyads_return_per_round", out_dir, n_by_cell)

    print("\nRuns per cell (arm: n, n with pinned upstream):")
    summary = run_df.groupby(["composition", "order", "arm"]).agg(
        n=("path", "size"), n_upstream=("any_upstream", "sum"))
    print(summary.to_string())
    mixed = run_df[run_df["composition"].isin(["Sonnet + GPT (dyad)", "Gemini + GPT (dyad)"])]
    if not mixed.empty:
        print("\nFirst sender in mixed dyads:")
        print(mixed.groupby(["composition", "order", "arm", "first_sender_model"]).size().to_string())
    if issues:
        print("\nData issues:")
        for msg in issues:
            print(" -", msg)


if __name__ == "__main__":
    main()
