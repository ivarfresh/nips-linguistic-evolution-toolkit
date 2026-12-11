#!/usr/bin/env python3
"""Paper Figure 2 (main-model dyads): (a) final resources, (b) share sent per round.

Same data and colours as scripts/analyze_mixed_model_dyads.py plot_boxplot_grid at n = 10
(docs/figures/mixed_vs_average_n10_20261001/dyads/resources_boxplots.png); styled like the
nine-panel Figure 3 (analyses/population_ladder_nine_panels.py). Edward, 6 Oct meeting:
remove plot titles.

Panel (b) was added after Edward's request in the 11 Dec 2026 meeting (a round-by-round split
like Figure 4b); it has the same panel order, width and colours as (a).

Input:  docs/figures/mixed_vs_average_n10_20261001/dyad_decisions.csv (analyses/table1_n10.py)
Output: docs/figures/paper_figures_clean_20261007/dyad_{resources_boxplots,send_per_round}.{png,pdf}
No API calls.
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses._shared import configure_matplotlib, publish_figure  # noqa: E402
import analyses.mixed_model_cooperation_per_round as pr  # noqa: E402
from analyses.population_ladder_nine_panels import draw_box  # noqa: E402

DECISIONS = ROOT / "docs/figures/mixed_vs_average_n10_20261001/dyad_decisions.csv"
OUTPUT = ROOT / "docs/figures/paper_figures_clean_20261007"
EXPECTED_RUNS = 180  # 6 pairings x 3 task orders x 10
ROWS = [
    ("Single model", ["Sonnet+Sonnet", "GPT+GPT", "Gemini+Gemini"]),
    ("Mixed", ["Sonnet+GPT", "Sonnet+Gemini", "Gemini+GPT"]),
]


def draw_rounds(ax, stats, composition) -> None:
    import numpy as np

    d = stats[(stats["composition"] == composition) & (stats["metric"] == "send")]
    for task_order in pr.TASK_ORDERS:
        t = d[d["task_order"] == task_order].sort_values("round")
        assert len(t) == 10 and (t["n_runs_defined"] == 10).all(), (composition, task_order)
        x, mean, sd = (t[c].to_numpy() for c in ("round", "mean", "sd"))
        color = pr.LINE_COLORS[task_order]
        ax.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, marker="o", ms=3.5, clip_on=False, zorder=3)
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=.22)


def plot_send_per_round(decisions: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    stats = pr.per_round_stats(pr.run_round_ratios(decisions, "dyad"))
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), sharex=True, sharey=True)
    for axrow, (row_label, compositions) in zip(axes, ROWS):
        for ax, composition in zip(axrow, compositions):
            draw_rounds(ax, stats, composition)
            ax.set_title(composition.replace("+", " + "), fontsize=11, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
        axrow[0].set_ylabel(row_label, fontsize=11, fontweight="bold", labelpad=10)
    for ax in axes[-1]:
        ax.set_xlabel("Round")
    handles = [Line2D([], [], color=pr.LINE_COLORS[t], linewidth=2, marker="o", ms=4, label=pr.ORDER_LABELS[t]) for t in pr.TASK_ORDERS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.supylabel("Send fraction (sent / $5)", fontsize=11.5, x=0.004)
    fig.tight_layout(rect=(0.015, 0.045, 1, 1), h_pad=1.6, w_pad=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"dyad_send_per_round.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import matplotlib.pyplot as plt

    configure_matplotlib()
    decisions = pd.read_csv(DECISIONS)
    if decisions["path"].nunique() != EXPECTED_RUNS:
        raise SystemExit("Unexpected run count in the n = 10 dyad table")
    finals = decisions[decisions["round"] == 10]
    # Resources per agent = the pair's total balance after round 10, halved (as the original figure).
    per_run = finals.assign(final_balance=finals["total_balance"] / 2)[["composition", "task_order", "path", "final_balance"]]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 7.6), sharey=True)
    for axrow, (row_label, compositions) in zip(axes, ROWS):
        for ax, composition in zip(axrow, compositions):
            draw_box(ax, per_run, composition)
            ax.set_title(composition.replace("+", " + "), fontsize=11, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
        axrow[0].set_ylabel(row_label, fontsize=11, fontweight="bold", labelpad=10)
    fig.supylabel("Resources per agent", fontsize=11.5, x=0.004)
    fig.tight_layout(rect=(0.015, 0, 1, 1), h_pad=1.6, w_pad=0.8)
    with publish_figure(OUTPUT, inputs=[DECISIONS]) as out:
        for ext in ("png", "pdf"):
            fig.savefig(out / f"dyad_resources_boxplots.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        plot_send_per_round(decisions, out)


if __name__ == "__main__":
    main()
