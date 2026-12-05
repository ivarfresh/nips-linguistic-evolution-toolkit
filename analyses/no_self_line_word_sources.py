#!/usr/bin/env python3
"""Where the words of a new myth come from: the agent's own last myth or the partner's (2026-12-04).

The self-inspiration ablation (analyses/no_self_line_dyads.py, no_self_line_mixed_dyads.py)
reports self-copying and partner-word uptake on different scales, so the two cannot be set
side by side. This script puts them on one scale. For every myth written in rounds 2-10 it
takes the myth's content words and asks where each was just seen:

  own only      in the myth the agent wrote in the previous round, not in the shown partner myth
  both          in both
  partner only  in the partner myth shown in the prompt, not in the agent's previous myth
  neither       in neither (not drawn; the four shares sum to 1)

"Partner only" would be above zero even if the agent never read the partner's myth, because
myths about the same game share vocabulary. The chance level is the same share computed with
a myth the agent was never shown: the myth by the same seat (single-model dyads) or by the
same model family (mixed dyads) in that round in the other runs of the same condition and arm.

Shares are averaged over an agent's myths, then over the agents of a run. One value per run:
10 runs per arm for Sonnet-4.5 dyads, 30 per arm for the three mixed pairings (replicates 0-4,
both task orders). Runs with and without the sentence are paired by replicate and noise seed.
Word definitions follow analyses/linguistic_uptake.py. No API calls.

  python3 analyses/no_self_line_word_sources.py --data-root <checkout holding data/json>

Outputs (docs/research/no_self_line_dyads_20261127/):
  word_sources_per_run.csv, word_sources_summary.csv, no_self_line_word_sources.{png,pdf}
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses import no_self_line_dyads as single  # noqa: E402
from analyses import no_self_line_mixed_dyads as mixed  # noqa: E402
from analyses._shared import configure_matplotlib  # noqa: E402
from analyses.linguistic_uptake import MIN_WORDS, content_words, holm, stars  # noqa: E402

OUT = ROOT / "docs/research/no_self_line_dyads_20261127"
PARTS = ["own_only", "both", "partner_only"]
COLORS = {"own_only": "#444444", "both": "#888888", "partner_only": "#bbbbbb"}  # greys of paper Figure 5a
LABELS = {"own_only": "own previous myth only", "both": "both myths", "partner_only": "partner's myth only"}
ARM_LABEL = {"line": "with sentence", "no_line": "without sentence"}


def word_sources(runs: list[dict], same_author) -> pd.DataFrame:
    """One row per run. `same_author(rep, agent, other_rep, other_agent)` says whether another
    run's myth counts as a comparable unseen myth for this author."""
    words = {}
    for r in runs:
        rep = r["run_metadata"]["replicate_id"]
        for e in r["conversation_history"]:
            for agent, text in (e.get("myths") or {}).items():
                if len(str(text).split()) >= MIN_WORDS:
                    words[(rep, int(e["round"]), agent)] = content_words(str(text))
    rows = []
    for r in runs:
        m = r["run_metadata"]
        rep = m["replicate_id"]
        per_agent, n_myths = [], 0
        for agent in r["agents"]:
            shares = []
            for e in r["conversation_history"][1:]:
                rnd = int(e["round"])
                exp = (e.get("myth_exposures") or {}).get(agent)
                if not exp:
                    continue
                new, prev = words.get((rep, rnd, agent)), words.get((rep, rnd - 1, agent))
                src, author = exp.get("source_round"), exp.get("original_author_id")
                shown = words.get((rep, src, author))
                if not new or prev is None or shown is None:
                    continue
                unseen = [len((new & w) - prev) / len(new) for (q, k, a), w in words.items()
                          if q != rep and k == src and same_author(rep, author, q, a)]
                shares.append({
                    "own_only": len((new & prev) - shown) / len(new),
                    "both": len(new & prev & shown) / len(new),
                    "partner_only": len((new & shown) - prev) / len(new),
                    "neither": len(new - prev - shown) / len(new),
                    "unseen_only": np.mean(unseen) if unseen else np.nan,
                })
            if shares:
                per_agent.append(pd.DataFrame(shares).mean())
                n_myths += len(shares)
        row = pd.concat(per_agent, axis=1).mean(axis=1).to_dict()
        rows.append({"replicate": rep, "noise_seed": m["noise_seed"], "myths": n_myths, **row})
    return pd.DataFrame(rows)


def collect(data_root: Path) -> pd.DataFrame:
    frames = []
    for order in ("game_myth", "myth_game"):
        for arm in ("line", "no_line"):
            runs = single.load(arm, order, data_root)
            frames.append(word_sources(runs, lambda rep, author, q, a: a == author)
                          .assign(group="single", pair="sonnet+sonnet", task_order=order, arm=arm))
    for one, other in (("sonnet", "gpt"), ("sonnet", "gemini"), ("gemini", "gpt")):
        for order in ("game_myth", "myth_game"):
            for arm in ("line", "no_line"):
                runs = mixed.load(arm, order, one, other, data_root)
                fam = {(r["run_metadata"]["replicate_id"], agent): mixed.FAMILY[a["model"]]
                       for r in runs for agent, a in r["agents"].items()}
                frames.append(word_sources(runs, lambda rep, author, q, a, fam=fam: fam[(q, a)] == fam[(rep, author)])
                              .assign(group="mixed", pair=f"{one}+{other}", task_order=order, arm=arm))
    return pd.concat(frames, ignore_index=True)


def mean_ci(v: pd.Series) -> tuple[float, float]:
    v = v.dropna()
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def summarise(per_run: pd.DataFrame) -> pd.DataFrame:
    keys = ["pair", "task_order", "replicate"]
    rows = []
    for group, g in per_run.groupby("group", sort=False):
        a, b = g[g["arm"] == "line"], g[g["arm"] == "no_line"]
        pair = a.merge(b, on=keys, suffixes=("_line", "_no_line"))
        assert len(pair) == len(a) == len(b) and (pair["noise_seed_line"] == pair["noise_seed_no_line"]).all()
        for part in PARTS + ["neither", "unseen_only"]:
            d = pair[f"{part}_no_line"] - pair[f"{part}_line"]
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"group": group, "part": part, "n_runs": len(d),
                         "with_mean": a[part].mean(), "with_sd": a[part].std(ddof=1),
                         "without_mean": b[part].mean(), "without_sd": b[part].std(ddof=1),
                         "diff": d.mean(), "ci_lo": d.mean() - half, "ci_hi": d.mean() + half,
                         "p_paired_t": stats.ttest_1samp(d, 0).pvalue})
    return pd.DataFrame(rows)


def plot(per_run: pd.DataFrame) -> None:
    """(a) word sources; (b) final resources per agent, the same panel as in
    no_self_line_transmission_cooperation (analyses/plot_no_self_line_dyads.py)."""
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from analyses.plot_no_self_line_dyads import draw_resource_panels, load_runs

    cells = [(f"{name}\n{ARM_LABEL[arm]}", per_run[(per_run["group"] == group) & (per_run["arm"] == arm)])
             for group, name in (("single", "single-model\ndyads"), ("mixed", "mixed\ndyads")) for arm in ("line", "no_line")]
    fig = plt.figure(figsize=(15.5, 4.15))
    grid = fig.add_gridspec(1, 6, width_ratios=[2.6, 0.32, 1, 1, 1, 1], wspace=0.1)
    ax = fig.add_subplot(grid[0, 0])
    width = 0.25
    # As in paper Figure 5a: partner-only words against the unseen-myth chance level, per run
    # (Wilcoxon signed-rank, Holm-corrected over the four groups), with the count of runs above chance.
    p = holm(np.array([stats.wilcoxon(g["partner_only"] - g["unseen_only"]).pvalue for _, g in cells]))
    for x, (_, g) in enumerate(cells):
        for k, part in enumerate(PARTS):
            mean, ci = mean_ci(100 * g[part])
            ax.bar(x + (k - 1) * width, mean, width=width * 0.94, color=COLORS[part], yerr=ci, capsize=3,
                   error_kw=dict(lw=1, ecolor="#666666"))
        chance = 100 * g["unseen_only"].mean()
        ax.hlines(chance, x + width * 0.53, x + width * 1.47, color="#111111", linewidth=1.6, zorder=4)
        higher = int((g["partner_only"] > g["unseen_only"]).sum())
        ax.annotate(f"{stars(p[x])}\n{higher}/{len(g)}", (x + width, mean + ci), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7)
        print(f"partner only vs chance, {_!r}: Holm p = {p[x]:.2g}, {higher}/{len(g)} runs above chance")
    ax.set_xticks(range(len(cells)), [name for name, _ in cells], fontsize=8)
    ax.set_ylabel("% of the new myth's words")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    handles = [Patch(color=COLORS[p], label=LABELS[p]) for p in PARTS]
    handles.append(Line2D([0], [0], color="#111111", linewidth=1.6, label="unseen myth (chance level)"))
    ax.legend(handles=handles, loc="upper right", fontsize=8, ncol=2)
    ax.text(-0.1, 1.03, "a", transform=ax.transAxes, fontweight="bold", fontsize=12)
    draw_resource_panels(fig, grid, load_runs())
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"no_self_line_word_sources.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(OUT / "no_self_line_word_sources.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT, help="checkout holding data/json (baseline and no-sentence runs)")
    args = ap.parse_args()
    per_run = collect(args.data_root.resolve())
    n = per_run.groupby(["group", "arm"]).size()
    assert n.to_dict() == {("mixed", "line"): 30, ("mixed", "no_line"): 30, ("single", "line"): 10, ("single", "no_line"): 10}, n
    assert np.allclose(per_run[PARTS + ["neither"]].sum(axis=1), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(OUT / "word_sources_per_run.csv", index=False)
    summary = summarise(per_run)
    summary.to_csv(OUT / "word_sources_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print((summary.set_index(["group", "part"]) * 1).round(4).to_string())
    plot(per_run)


if __name__ == "__main__":
    main()
