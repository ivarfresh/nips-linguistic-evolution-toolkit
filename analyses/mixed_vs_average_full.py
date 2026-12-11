#!/usr/bin/env python3
"""Mixed vs. weighted-parts and myth-interaction tests across all 18 compositions (n = 10 each).

Extends analyses/table1_n10.py and analyses/mixed_vs_average_interaction.py from the
9 original mixed compositions (3 dyads + 6 eight-agent populations) to all 18 mixed
compositions (3 dyads + all 15 two-family eight-agent populations; 54 cells total,
36 myth cells).

Inputs (committed per-run CSVs and provenance manifests; no raw JSON, no API calls):
  docs/figures/mixed_vs_average_n10_20261001/{dyad_decisions.csv,provenance.json}
  docs/figures/population_ladder_full_20261127/{population_agent_finals.csv,provenance.json}

Outputs: docs/figures/mixed_vs_average_full_20261210/
  mixed_vs_average.csv, mixed_vs_average_table_rows.tex,
  interaction.csv, interaction_table_rows.tex, README.md, provenance.json

Run from the repo root: python3 analyses/mixed_vs_average_full.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses._shared import configure_matplotlib  # noqa: E402
from analyses.mixed_vs_average import B, TASK_ORDERS, per_run_values, welch_contrast  # noqa: E402
from analyses.mixed_vs_average_interaction import MYTH_ORDERS, fmt_p  # noqa: E402
from src.experiment_condition import check_pooled_conditions, validate_output_provenance  # noqa: E402

N10 = ROOT / "docs/figures/mixed_vs_average_n10_20261001"
LADDER = ROOT / "docs/figures/population_ladder_full_20261127"
OUT = ROOT / "docs/figures/mixed_vs_average_full_20261210"
MVA_SEED = 20260930
INT_SEED = 20261009

DYAD_SPECS = [
    ("Sonnet + GPT (dyad)", "Sonnet+GPT", [("Sonnet+Sonnet", 0.5), ("GPT+GPT", 0.5)]),
    ("Sonnet + Gemini (dyad)", "Sonnet+Gemini", [("Sonnet+Sonnet", 0.5), ("Gemini+Gemini", 0.5)]),
    ("Gemini + GPT (dyad)", "Gemini+GPT", [("Gemini+Gemini", 0.5), ("GPT+GPT", 0.5)]),
]
# Ordered along each family-pair ladder from majority-left to majority-right.
POP_LADDER = [
    ("Gemini", "GPT", [1, 2, 4, 6, 7]),
    ("Sonnet", "GPT", [1, 2, 4, 6, 7]),
    ("Gemini", "Sonnet", [1, 2, 4, 6, 7]),
]


def build_specs(available: set[str]) -> list[tuple[str, str, list[tuple[str, float]]]]:
    """Build (label, composition, parts) for all 3 dyads and 15 mixed populations."""
    specs = list(DYAD_SPECS)
    for fam_a, fam_b, counts in POP_LADDER:
        for k in counts:
            c1 = f"{k} {fam_a} + {8 - k} {fam_b}"
            c2 = f"{8 - k} {fam_b} + {k} {fam_a}"
            comp = c1 if c1 in available else c2
            if comp not in available:
                raise ValueError(f"Missing population composition for {c1} / {c2}")
            specs.append((comp, comp, [(f"8 {fam_a}", k / 8), (f"8 {fam_b}", (8 - k) / 8)]))
    return specs


def compute_mixed_vs_average(runs: pd.DataFrame, specs: list) -> pd.DataFrame:
    """Compare each mixed group against the composition-weighted mean of its single-model parts."""
    rng = np.random.default_rng(MVA_SEED)
    get = lambda comp, to: runs[(runs.composition == comp) & (runs.task_order == to)]["v"].to_numpy()
    rows = []
    for label, comp, parts in specs:
        for to in TASK_ORDERS:
            m = get(comp, to)
            hs = [(get(c, to), w) for c, w in parts]
            assert len(m) == 10 and all(len(h) == 10 for h, _ in hs), (comp, to)
            expected = sum(w * h.mean() for h, w in hs)
            boot = rng.choice(m, (B, len(m))).mean(1) - sum(
                w * rng.choice(h, (B, len(h))).mean(1) for h, w in hs
            )
            t, df, p = welch_contrast([(m, 1.0)] + [(h, -w) for h, w in hs])
            rows.append({
                "group": label, "task_order": to, "n_mixed": len(m),
                "parts": " / ".join(f"{c} (w={w:g}, n={len(get(c, to))})" for c, w in parts),
                "mixed_mean": m.mean(), "mixed_sd": m.std(ddof=1), "expected": expected,
                "diff": m.mean() - expected,
                "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                "welch_t": t, "welch_df": df, "welch_p": p,
            })
    return pd.DataFrame(rows)


def compute_interaction(runs: pd.DataFrame, specs: list) -> pd.DataFrame:
    """Test whether each myth task order widens the mix-minus-parts margin vs. game-only."""
    rng = np.random.default_rng(INT_SEED)
    get = lambda comp, to: runs[(runs.composition == comp) & (runs.task_order == to)]["v"].to_numpy()
    rows = []
    for label, comp, parts in specs:
        g_mix = get(comp, "game")
        g_parts = [(get(c, "game"), w) for c, w in parts]
        for to in MYTH_ORDERS:
            m_mix = get(comp, to)
            m_parts = [(get(c, to), w) for c, w in parts]
            groups = (
                [(m_mix, 1.0)] + [(h, -w) for h, w in m_parts]
                + [(g_mix, -1.0)] + [(h, w) for h, w in g_parts]
            )
            assert all(len(g) == 10 for g, _ in groups), (comp, to, [len(g) for g, _ in groups])
            est = sum(c * g.mean() for g, c in groups)
            boot = sum(c * rng.choice(g, (B, len(g))).mean(1) for g, c in groups)
            t, df, p = welch_contrast(groups)
            se = np.sqrt(sum(c ** 2 * g.var(ddof=1) / len(g) for g, c in groups))
            half = stats.t.ppf(0.975, df) * se
            diff_myth = m_mix.mean() - sum(w * h.mean() for h, w in m_parts)
            diff_game = g_mix.mean() - sum(w * h.mean() for h, w in g_parts)
            rows.append({
                "group": label, "task_order": to,
                "parts": " / ".join(f"{c} (w={w:g})" for c, w in parts),
                "diff_myth_order": diff_myth, "diff_game_only": diff_game, "diff": est,
                "ci_lo": est - half, "ci_hi": est + half,
                "boot_ci_lo": np.percentile(boot, 2.5), "boot_ci_hi": np.percentile(boot, 97.5),
                "welch_t": t, "welch_df": df, "welch_p": p,
            })
    return pd.DataFrame(rows)


def write_mva_latex(table: pd.DataFrame, specs: list) -> None:
    """LaTeX rows for tab:mixed-vs-average (bold = uncorrected Welch p < 0.05)."""
    cell = {(r.group, r.task_order): r for r in table.itertuples()}
    lines = []
    for i, (group, _, _) in enumerate(specs):
        parts = []
        for to in TASK_ORDERS:
            r = cell[(group, to)]
            value = rf"\mathbf{{{r.diff:.1f}}}" if r.welch_p < 0.05 else f"{r.diff:.1f}"
            parts.append(f"${value}$ [${r.ci_lo:.1f}$, ${r.ci_hi:.1f}$]")
        lines.append(f"    {group:<22} & " + " & ".join(parts) + r" \\")
        if i in (2, 7, 12):
            lines.append(r"    \midrule")
    (OUT / "mixed_vs_average_table_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_interaction_latex(table: pd.DataFrame, specs: list) -> None:
    """LaTeX rows for tab:s-interaction (bold = uncorrected Welch p < 0.05, matching 95% t-CI)."""
    cell = {(r.group, r.task_order): r for r in table.itertuples()}
    lines = []
    for i, (label, _, _) in enumerate(specs):
        parts = []
        for to in MYTH_ORDERS:
            r = cell[(label, to)]
            diff = f"{r.diff:.1f}".replace("-", "$-$")
            value = rf"\textbf{{{diff}}}" if r.welch_p < 0.05 else diff
            lo, hi = (f"{x:.1f}".replace("-", "$-$") for x in (r.ci_lo, r.ci_hi))
            parts.append(f"{value} [{lo}, {hi}] & {fmt_p(r.welch_p)}")
        lines.append(f"{label.replace(' (dyad)', ' dyad')} & " + " & ".join(parts) + r" \\")
        if i in (2, 7, 12):
            lines.append(r"\midrule")
    (OUT / "interaction_table_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readme(mva: pd.DataFrame, inter: pd.DataFrame, specs: list) -> None:
    """Write human-readable summary tables and headline counts."""
    m_cell = {(r.group, r.task_order): r for r in mva.itertuples()}
    i_cell = {(r.group, r.task_order): r for r in inter.itertuples()}
    myth = mva[mva["task_order"] != "game"]

    lines = [
        "# Mixed groups vs. weighted parts & myth interaction — full 18 compositions (2026-12-10)",
        "",
        "Extends `mixed_vs_average_n10_20261001/` and `mixed_vs_average_interaction_20261009/` from the",
        "9 original mixed compositions (3 dyads + 6 eight-agent populations) to all **18 mixed compositions**",
        "(3 dyads + all 15 two-family eight-agent populations, `n = 10` runs per cell, 720 runs total).",
        "Regenerate with `python3 analyses/mixed_vs_average_full.py` (reads only committed CSVs and",
        "provenance manifests; no raw JSON, no API calls).",
        "",
        "## Summary counts",
        "",
        f"- **Mixed vs. weighted parts (`mixed_vs_average.csv`, 54 cells):** "
        f"{int((mva.welch_p < 0.05).sum())}/54 with uncorrected Welch `p < 0.05`.",
        f"- **Mixed vs. weighted parts, myth orders only (36 cells):** "
        f"{int((myth['diff'] > 0).sum())}/36 positive, "
        f"{int((myth.welch_p < 0.05).sum())}/36 with uncorrected Welch `p < 0.05`.",
        f"- **Interaction — myth margin minus game-only margin (`interaction.csv`, 36 cells):** "
        f"{int((inter['diff'] > 0).sum())}/36 positive, "
        f"{int((inter.welch_p < 0.05).sum())}/36 with uncorrected Welch `p < 0.05` "
        f"({int(((inter.welch_p < 0.05) & (inter['diff'] > 0)).sum())} positive, "
        f"{int(((inter.welch_p < 0.05) & (inter['diff'] < 0)).sum())} negative — all negative "
        f"cells with `p < 0.05` are `Gemini + Sonnet` `myth_game`, where `game`-only mixes already sit near ceiling "
        f"while `8 Sonnet` rises under `myth_game`).",
        "",
        "All reported `p`-values are uncorrected two-sided Welch contrasts.",
        "",
        "## Mixed minus weighted average (`mixed_vs_average.csv`)",
        "",
        "| Group | Game only [boot 95% CI] (uncorr. p) | Game→myth [boot 95% CI] (uncorr. p) | Myth→game [boot 95% CI] (uncorr. p) |",
        "|---|---|---|---|",
    ]
    for label, _, _ in specs:
        cols = []
        for to in TASK_ORDERS:
            r = m_cell[(label, to)]
            val = f"**{r.diff:+.1f}**" if r.welch_p < 0.05 else f"{r.diff:+.1f}"
            cols.append(f"{val} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}] ({r.welch_p:.3f})")
        lines.append(f"| {label} | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## Interaction: myth margin minus game-only margin (`interaction.csv`)",
        "",
        "| Group | Game→myth [95% t-CI] (uncorr. p) | Myth→game [95% t-CI] (uncorr. p) |",
        "|---|---|---|",
    ]
    for label, _, _ in specs:
        cols = []
        for to in MYTH_ORDERS:
            r = i_cell[(label, to)]
            val = f"**{r.diff:+.1f}**" if r.welch_p < 0.05 else f"{r.diff:+.1f}"
            cols.append(f"{val} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}] ({r.welch_p:.3f})")
        lines.append(f"| {label} | " + " | ".join(cols) + " |")

    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_forest(mva: pd.DataFrame, inter: pd.DataFrame, specs: list) -> None:
    """Two-panel forest plot of mixed-minus-parts and myth-interaction effects across all 18 compositions."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    configure_matplotlib()
    labels = [s[0] for s in specs]
    y_base = np.arange(len(labels))[::-1].astype(float)
    colors = {"game": "#6e6e6e", "game_myth": "#e87d4b", "myth_game": "#43a384"}
    order_names = {"game": "Game only", "game_myth": "Game → Myth", "myth_game": "Myth → Game"}
    offsets = {"game": 0.22, "game_myth": 0.0, "myth_game": -0.22}
    int_offsets = {"game_myth": 0.14, "myth_game": -0.14}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 8.2), sharey=True)
    m_cell = {(r.group, r.task_order): r for r in mva.itertuples()}
    i_cell = {(r.group, r.task_order): r for r in inter.itertuples()}

    for ax in (ax1, ax2):
        ax.axvline(0, color="#333333", linewidth=1.0, linestyle="--", zorder=1)
        for sep in (14.5, 9.5, 4.5):
            ax.axhline(sep, color="#dddddd", linewidth=0.8, zorder=0)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    for idx, label in enumerate(labels):
        y = y_base[idx]
        for to in TASK_ORDERS:
            r = m_cell[(label, to)]
            yy = y + offsets[to]
            filled = r.welch_p < 0.05
            ax1.plot([r.ci_lo, r.ci_hi], [yy, yy], color=colors[to], linewidth=1.6, zorder=2)
            ax1.scatter(
                [r.diff], [yy], s=36,
                facecolor=colors[to] if filled else "white",
                edgecolor=colors[to], linewidth=1.4, zorder=3,
            )
        for to in MYTH_ORDERS:
            r = i_cell[(label, to)]
            yy = y + int_offsets[to]
            filled = r.welch_p < 0.05
            ax2.plot([r.ci_lo, r.ci_hi], [yy, yy], color=colors[to], linewidth=1.6, zorder=2)
            ax2.scatter(
                [r.diff], [yy], s=36,
                facecolor=colors[to] if filled else "white",
                edgecolor=colors[to], linewidth=1.4, zorder=3,
            )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_ylim(-0.7, len(labels) - 0.3)
    ax1.set_xlabel("Mixed minus weighted single-model average (resources / agent)", fontsize=10)
    ax1.set_title("Mix vs. weighted parts (95% bootstrap CI)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Myth margin minus game-only margin (resources / agent)", fontsize=10)
    ax2.set_title("Myth × mixing interaction (95% Welch t-CI)", fontsize=11, fontweight="bold")

    handles = [
        Line2D([], [], color=colors[to], marker="o", ms=6, linewidth=1.6, label=order_names[to])
        for to in TASK_ORDERS
    ] + [
        Line2D([], [], color="#444444", marker="o", ms=6, linestyle="None", label="Filled: Welch p < 0.05 (uncorr.)"),
        Line2D([], [], color="#444444", marker="o", mfc="white", ms=6, linestyle="None", label="Open: Welch p ≥ 0.05"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.6)
    fig.savefig(OUT / "mixed_vs_average_and_interaction_full.png", dpi=200)
    fig.savefig(OUT / "mixed_vs_average_and_interaction_full.pdf")
    plt.close(fig)


def write_provenance() -> None:
    """Combine the validated 180 dyad runs (N10) and 540 population runs (LADDER) into provenance v2."""
    n10 = json.loads((N10 / "provenance.json").read_text(encoding="utf-8"))
    lad = json.loads((LADDER / "provenance.json").read_text(encoding="utf-8"))

    lad_shas = {r["sha256"] for r in lad["runs"]}
    dyad_runs = [r for r in n10["runs"] if r["sha256"] not in lad_shas]
    assert len(dyad_runs) == 180 and len(lad["runs"]) == 540

    n10_pool = {p: name for name, d in n10["pools"].items() for p in d["paths"]}
    lad_pool = {p: name for name, d in lad["pools"].items() for p in d["paths"]}
    all_runs = dyad_runs + lad["runs"]
    pools = {"mixed": [], "september": [], "november": []}
    for r in dyad_runs:
        pools[n10_pool[r["path"]]].append(r["path"])
    for r in lad["runs"]:
        pools[lad_pool[r["path"]]].append(r["path"])

    allowed = {**n10["allowed_differences"], **lad["allowed_differences"]}
    conditions_by_path = {r["path"]: r["condition"] for r in all_runs}
    per_pool, cross = check_pooled_conditions(conditions_by_path, pools, allowed)

    outputs = sorted(
        p for p in OUT.iterdir()
        if p.is_file() and p.name != "provenance.json" and not p.name.startswith(".")
    )
    document = {
        "provenance_version": 2,
        "n_runs": len(all_runs),
        "runs": all_runs,
        "allowed_differences": allowed,
        "legacy_reason": None,
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in outputs
        },
        "pools": {
            name: {"paths": paths, "observed_differences": per_pool[name]}
            for name, paths in pools.items()
        },
        "pool_reason": (
            "Combines the 180 dyad runs from mixed_vs_average_n10_20261001/provenance.json with "
            "all 540 eight-agent population runs from population_ladder_full_20261127/provenance.json "
            "(September single-model, September/October mixed, and November Vertex-Gemini completion runs). "
            "Mixed runs record one request plan per agent under llm.agents instead of a run-level block; "
            "every agent plan equals the September profile of its model."
        ),
        "observed_differences": cross,
    }
    validate_output_provenance(document)
    (OUT / "provenance.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"provenance: {document['n_runs']} runs, {len(outputs)} outputs -> {OUT / 'provenance.json'}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = per_run_values(N10 / "dyad_decisions.csv", LADDER / "population_agent_finals.csv")
    specs = build_specs(set(runs["composition"]))
    assert len(specs) == 18

    mva = compute_mixed_vs_average(runs, specs)
    inter = compute_interaction(runs, specs)
    mva.to_csv(OUT / "mixed_vs_average.csv", index=False)
    inter.to_csv(OUT / "interaction.csv", index=False)
    write_mva_latex(mva, specs)
    write_interaction_latex(inter, specs)
    write_readme(mva, inter, specs)
    plot_forest(mva, inter, specs)
    write_provenance()

    myth = mva[mva["task_order"] != "game"]
    print(f"Mixed vs average: {len(mva)} cells; myth {int((myth['diff'] > 0).sum())}/{len(myth)} positive, "
          f"{int((myth.welch_p < 0.05).sum())} uncorr p<0.05")
    print(f"Interaction: {len(inter)} cells; {int((inter['diff'] > 0).sum())}/{len(inter)} positive, "
          f"{int((inter.welch_p < 0.05).sum())} uncorr p<0.05")


if __name__ == "__main__":
    main()
