#!/usr/bin/env python3
"""Game-only Opus 5 + GPT-5.6 Sol dyads, with vs without memory, n = 20 per version (2026-12-14).

Replicates 0-5 come from the main runs (with memory: frontier_mixed_main_20260928; no memory:
frontier_stateless_dyads_20261214 all_receipt), replicates 6-19 from the extension
(ext_receipt.json). Opus sends first on even replicates, Sol on odd; each no-memory run is
the twin (same replicate, same noise draws) of a with-memory run.

  python3 analyses/frontier_stateless_game_only_n20.py --memory-root <checkout holding frontier_mixed_main_20260928>

Writes docs/research/frontier_stateless_dyads_20261214/game_only_n20_rounds.csv and
docs/figures/frontier_stateless_game_only_n20_20261214/game_only_{send,return}_per_round.{png,pdf} (layout of send_per_round.png: mean over runs, band ± 1 sd)
and game_only_{send,return}_per_round_by_opener.{png,pdf} (thin solid = Opus sent first, dashed = Sol sent first).
Prints resources, early/late sends and paired tests. No API calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses._shared import configure_matplotlib, publish_figure  # noqa: E402

TABLE = ROOT / "docs/research/frontier_stateless_dyads_20261214/game_only_n20_rounds.csv"
FIGURES = ROOT / "docs/figures/frontier_stateless_game_only_n20_20261214"
CONDITIONS = ["With memory", "No memory"]
GAME_GREY = "#777777"  # game-only colour of send_per_round.png
COLORS = {"With memory": "#555555", "No memory": "#c0504d"}


def sources(memory_root: Path):
    out = "data/json/noise_experiments/"
    return [(memory_root, out + "frontier_mixed_main_20260928/all_receipt.json", "frontier_main_mixed_dyad_game_", "With memory"),
            (ROOT, out + "frontier_stateless_dyads_20261214/all_receipt.json", "frontier_stateless_dyad_game_", "No memory"),
            (ROOT, out + "frontier_stateless_dyads_20261214/ext_receipt.json", "frontier_memory_dyad_game_", "With memory"),
            (ROOT, out + "frontier_stateless_dyads_20261214/ext_receipt.json", "frontier_stateless_dyad_game_", "No memory")]


def build(memory_root: Path) -> pd.DataFrame:
    rows = []
    for root, receipt, prefix, condition in sources(memory_root):
        for f in json.loads((root / receipt).read_text())["finals"]:
            if f["num_agents"] != 2 or f["task_order"] != "game" or not f["set"].startswith(prefix) or not ("_opus5_sol_" in f["set"] or "_sol_opus5_" in f["set"]):
                continue
            run = json.loads((root / f["path"]).read_text())
            history = run["conversation_history"]
            family = {a: "Opus" if "opus" in m else "Sol" for a, m in run["run_metadata"]["agent_models"].items()}
            opener = family[history[0]["dyads"][0]["investor"]]
            resources = float(np.mean(list(history[-1]["balances"].values())))
            for r in history:
                (dy,) = r["dyads"]
                rows.append({"condition": condition, "replicate_id": f["replicate_id"], "opener": opener, "round": int(r["round"]),
                             "send_fraction": dy["sent_decision"] / 5.0,
                             "return_share": dy["returned_decision"] / dy["received"] if dy["received"] else np.nan,
                             "run_resources": resources})
    df = pd.DataFrame(rows)
    counts = df.drop_duplicates(["condition", "replicate_id"]).groupby("condition").size()
    if sorted(counts.tolist()) != [20, 20] or df.duplicated(["condition", "replicate_id", "round"]).any():
        raise SystemExit(f"expected 20 runs per version, one per replicate\n{counts}")
    return df


def report(df: pd.DataFrame) -> None:
    run = df.groupby(["condition", "replicate_id", "opener"]).agg(
        resources=("run_resources", "first"), early=("send_fraction", lambda s: s.iloc[:3].mean()),
        late=("send_fraction", lambda s: s.iloc[-3:].mean()), ret=("return_share", "mean")).reset_index()
    fmt = lambda v: f"{v.mean():.1f} (±{v.std():.1f})"  # noqa: E731
    print("Resources per agent:\n", run.groupby(["condition", "opener"]).resources.agg(fmt).unstack().to_string())
    print(run.groupby("condition").resources.agg(fmt).to_string())
    p = run.pivot(index="replicate_id", columns="condition", values="resources")
    print(f"twins: no memory lower in {int((p['No memory'] < p['With memory']).sum())}/20, "
          f"paired Wilcoxon p={stats.wilcoxon(p['With memory'], p['No memory']).pvalue:.3f}")
    for c, g in run.groupby("condition"):
        print(f"{c}: send rounds 1-3 {g.early.mean():.2f} -> rounds 8-10 {g.late.mean():.2f} "
              f"(paired Wilcoxon p={stats.wilcoxon(g.late, g.early).pvalue:.3f}); mean return share {g.ret.mean():.2f}; "
              f"Opus-first minus Sol-first resources {g[g.opener == 'Opus'].resources.mean() - g[g.opener == 'Sol'].resources.mean():.1f} "
              f"(Mann-Whitney p={stats.mannwhitneyu(g[g.opener == 'Opus'].resources, g[g.opener == 'Sol'].resources).pvalue:.3f})")


def plot(df: pd.DataFrame, metric: str, out: Path, by_opener: bool = False) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharex=True, sharey=True)
    for ax, condition in zip(axes, CONDITIONS):
        d = df[df.condition == condition]
        color = COLORS[condition] if by_opener else GAME_GREY
        g = d.groupby("round")[metric]
        x, mean, sd = g.mean().index.to_numpy(), g.mean().to_numpy(), np.nan_to_num(g.std(ddof=1).to_numpy())
        ax.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=.13, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2.6 if by_opener else 2.2, marker="o", ms=3.5)
        if by_opener:
            for opener, style in (("Opus", "-"), ("Sol", "--")):
                m = d[d.opener == opener].groupby("round")[metric].mean()
                ax.plot(m.index, m.to_numpy(), color=color, linewidth=1.1, linestyle=style, alpha=.7)
        if metric == "return_share":
            ax.axhline(.5, color="#bbbbbb", linewidth=.9, linestyle=":", zorder=0)
            ax.axhline(1 / 3, color="#bbbbbb", linewidth=.9, linestyle="--", zorder=0)
        ax.set_title(f"{condition} (n = 20)" if by_opener else condition, fontsize=12, fontweight="bold")
        ax.set_xticks(range(1, 11))
        ax.set_xlim(.6, 10.4)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Round")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Send fraction (sent / $5)" if metric == "send_fraction" else "Return share (returned / received)")
    if not by_opener:  # the layout of send_per_round.png / return_per_round.png, game only
        handles = [Line2D([], [], color=GAME_GREY, linewidth=2.2, marker="o", ms=4, label="Game only (n = 20)")]
    else:
        handles = [Line2D([], [], color="#777777", linewidth=2.6, marker="o", ms=4, label="All runs"),
                   Line2D([], [], color="#777777", linewidth=1.1, linestyle="-", label="Opus sent first (n = 10)"),
                   Line2D([], [], color="#777777", linewidth=1.1, linestyle="--", label="Sol sent first (n = 10)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, .08, 1, 1), w_pad=1.2)
    name = "send" if metric == "send_fraction" else "return"
    for ext in ("png", "pdf"):
        fig.savefig(out / f"game_only_{name}_per_round{'_by_opener' if by_opener else ''}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--memory-root", default=str(ROOT))
    args = p.parse_args()
    configure_matplotlib()
    df = build(Path(args.memory_root))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE, index=False)
    report(df)
    with publish_figure(FIGURES, inputs=[TABLE]) as out:
        plot(df, "send_fraction", out)
        plot(df, "return_share", out)
        plot(df, "send_fraction", out, by_opener=True)
        plot(df, "return_share", out, by_opener=True)


if __name__ == "__main__":
    main()
