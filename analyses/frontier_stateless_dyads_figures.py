#!/usr/bin/env python3
"""Resources boxplot and per-round sends: Opus 5 + GPT-5.6 Sol dyads with vs without memory (2026-12-14).

Paper Figure 4a/4b style (scripts/analyze_frontier_main_mixed_20260928.py draw,
analyses/frontier_mixed_dyads_per_round.py line), with two panels: the 18 with-memory main-frontier
dyads (2026-09-28) and their 18 no-memory twins (scripts/run_frontier_stateless_dyads.py).
Resources = a run's mean final balance over its two agents; one dot per run, 6 per box.
Send fraction per round = sent / $5 for that round's sender; return share = returned / received
(dotted line: half, an equal split; dashed: one third, where the sender breaks even); lines are the mean over runs, bands ± 1 sd.

  python3 analyses/frontier_stateless_dyads_figures.py --memory-root <checkout holding frontier_mixed_main_20260928>

Writes docs/research/frontier_stateless_dyads_20261214/dyad_rounds.csv (the plotted data) and
docs/figures/frontier_stateless_dyads_20261214/{resources_boxplots,send_per_round,return_per_round}.{png,pdf}.
No API calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses._shared import configure_matplotlib, publish_figure  # noqa: E402

TABLE = ROOT / "docs/research/frontier_stateless_dyads_20261214/dyad_rounds.csv"
FIGURES = ROOT / "docs/figures/frontier_stateless_dyads_20261214"
SETS = {"With memory": ("frontier_mixed_main_20260928", "frontier_main_mixed_dyad_"),
        "No memory": ("frontier_stateless_dyads_20261214", "frontier_stateless_dyad_")}
TASK_ORDERS = ["game", "game_myth", "myth_game"]
ORDER_LABELS = ["Game only", "Game → Myth", "Myth → Game"]
BOX_COLORS = ["#999999", "#e99675", "#72b6a1"]  # as paper Figures 4, 7, 8
DOT_COLORS = ["#777777", "#fc8d62", "#66c2a5"]
ENDOWMENT = 5.0


def build(memory_root: Path) -> pd.DataFrame:
    rows = []
    for condition, (out, prefix) in SETS.items():
        root = memory_root if condition == "With memory" else ROOT
        finals = [f for f in json.loads((root / "data/json/noise_experiments" / out / "all_receipt.json").read_text())["finals"]
                  if f["num_agents"] == 2 and f["set"].startswith(prefix) and ("_opus5_sol_" in f["set"] or "_sol_opus5_" in f["set"])]
        if len(finals) != 18:
            raise SystemExit(f"{condition}: expected 18 audited Opus 5 + Sol dyads, found {len(finals)}")
        for f in finals:
            run = json.loads((root / f["path"]).read_text())
            history = run["conversation_history"]
            if len(history) != 10:
                raise SystemExit(f"{f['path']}: expected ten rounds")
            resources = float(np.mean(list(history[-1]["balances"].values())))
            for r in history:
                (dy,) = r["dyads"]
                rows.append({"condition": condition, "task_order": f["task_order"], "replicate_id": f["replicate_id"],
                             "run": Path(f["path"]).stem, "round": int(r["round"]),
                             "send_fraction": dy["sent_decision"] / ENDOWMENT,
                             "return_share": dy["returned_decision"] / dy["received"] if dy["received"] else np.nan,
                             "run_resources": resources})
    return pd.DataFrame(rows)


def plot_boxes(df: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    per_run = df.drop_duplicates("run")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.3), sharey=True)
    for ax, condition in zip(axes, SETS):
        for pos, order in enumerate(TASK_ORDERS, 1):
            v = np.sort(per_run[(per_run.condition == condition) & (per_run.task_order == order)].run_resources.to_numpy())
            ax.boxplot(v, positions=[pos], widths=.52, patch_artist=True, showfliers=False, whis=1.5,
                       boxprops=dict(facecolor=BOX_COLORS[pos - 1], edgecolor="#666666"),
                       medianprops=dict(color="#222222", linewidth=1.6),
                       whiskerprops=dict(color="#666666"), capprops=dict(color="#666666"))
            ax.scatter(pos + np.linspace(-.1, .1, len(v)), v, s=18, c=DOT_COLORS[pos - 1], edgecolors="white", linewidths=.4, zorder=3)
        ax.set_xticks([])
        ax.set_xlim(.5, 3.5)
        ax.set_ylim(0, 80)
        ax.set_yticks(range(0, 81, 10))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(condition, fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Resources per agent")
    fig.legend([Patch(facecolor=c, edgecolor="#666666") for c in BOX_COLORS], ORDER_LABELS,
               loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, .07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"resources_boxplots.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rounds(df: pd.DataFrame, out: Path, metric: str = "send_fraction") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharex=True, sharey=True)
    for ax, condition in zip(axes, SETS):
        for order, color in zip(TASK_ORDERS, DOT_COLORS):
            g = df[(df.condition == condition) & (df.task_order == order)].groupby("round")[metric]
            x, mean, sd = g.mean().index.to_numpy(), g.mean().to_numpy(), np.nan_to_num(g.std(ddof=1).to_numpy())
            ax.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=.13, linewidth=0)
            ax.plot(x, mean, color=color, linewidth=2.2, marker="o", ms=3.5)
        if metric == "return_share":  # equal split of the tripled amount; sender breaks even
            ax.axhline(.5, color="#bbbbbb", linewidth=.9, linestyle=":", zorder=0)
            ax.axhline(1 / 3, color="#bbbbbb", linewidth=.9, linestyle="--", zorder=0)
        ax.set_title(condition, fontsize=12, fontweight="bold")
        ax.set_xticks(range(1, 11))
        ax.set_xlim(.6, 10.4)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Round")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Send fraction (sent / $5)" if metric == "send_fraction" else "Return share (returned / received)")
    fig.legend([Line2D([], [], color=c, linewidth=2.2, marker="o", ms=4) for c in DOT_COLORS], ORDER_LABELS,
               loc="lower center", ncol=3, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, .08, 1, 1), w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{'send' if metric == 'send_fraction' else 'return'}_per_round.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--memory-root", default=str(ROOT), help="checkout whose data/json holds frontier_mixed_main_20260928")
    args = p.parse_args()
    configure_matplotlib()
    df = build(Path(args.memory_root))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE, index=False)
    per_run = df.drop_duplicates("run")
    print(per_run.groupby(["task_order", "condition"]).run_resources
          .agg(lambda v: f"{v.mean():.1f} (±{v.std():.1f}), n={len(v)}").unstack().to_string())
    with publish_figure(FIGURES, inputs=[TABLE]) as out:
        plot_boxes(df, out)
        plot_rounds(df, out)
        plot_rounds(df, out, "return_share")


if __name__ == "__main__":
    main()
