"""Do the model families that change their myths most change their play least?

Claim under test (raised 2026-12-12 while reading the round-1 style classifier):
"the families that change their myths most change their behaviour least, and the reverse."

Prediction, fixed before looking at the numbers:
  Across model families, the rank of myth change is negatively related to the rank of
  behaviour change.

Measures, one value per agent, then averaged to run -> cell (family x composition kind x
task order) -> family, so each family gets the same eight cells with equal weight:
  Myth change, primary:   self-change = 1 - cosine(own round-1 myth, own round-10 myth).
  Myth change, secondary: style drift = how much closer the round-1 myth sat to its family's
                          round-1 centroid than the round-10 myth does. The centroid is built
                          from the same family's round-1 myths in other runs of the same data
                          set (leave-run-out).
  Behaviour change, primary: |mean send in rounds 7-10 - mean send in rounds 1-4|.
  Behaviour change, secondary: partner sensitivity = |mean send in mixed runs - mean send in
                          single-model runs|, per size and task order (family level only).
  Headroom: share of the family's sends at the maximum ($5).

Kill rule: the claim fails if the family-level Spearman rho >= 0, or if its sign flips when
any one family is left out. "Supported" needs both myth measures to point the same way.
With six families only |rho| >= 0.886 reaches p < .05 (exact permutation over all 720
orderings), so the family test is descriptive with very little power. Families whose sends
sit at the maximum almost all the time cannot show behaviour change whatever their myths do;
the test is rerun without them.

Within families, agents in the same run are not independent, so the within-family checks use
one value per run (mean over its agents of that family), centred on the cell mean.

Inputs: the September n=10 linguistic corpus (Sonnet 4.5, GPT-5 Nano, Gemini 3.7 Flash) and
the frontier corpus (Opus 5, Gemini 3.1 Pro, GPT-5.6 Sol). Both use informed negative-only
U(-1,0) noise, memory_primary chat memory, the same history windows, the same reasoning
settings per provider and noise seed 202608250 (checked in run_metadata of the finals), and
all-mpnet-base-v2 embeddings (analyses/_shared.py:cached_embeddings).

Run from the repo root:
  python analyses/myth_change_vs_behaviour_change.py [--data-root data/analysis]
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses._shared import configure_matplotlib, publish_figure  # noqa: E402

DATASETS = {"september": "linguistic_n10_20261001", "frontier": "linguistic_frontier_20260930"}
OUTPUT = ROOT / "docs/figures/myth_change_vs_behaviour_change_20261212"
LABELS = {"GPT": "GPT-5-Nano", "Gemini": "Gemini-3.7", "Sonnet": "Sonnet-4.5",
          "Opus": "Opus-5", "GeminiPro": "Gemini-3.1", "Sol": "GPT-5.6-Sol"}
CEILING_LOCK = 0.95  # share of sends at $5 above which a family cannot show behaviour change
MIN_WORDS = 20


def load(data_root: Path):
    agents, inputs = [], []
    for name, folder in DATASETS.items():
        base = data_root / folder
        inputs += [base / "myths.csv", base / "embeddings_mpnet.npy", base / "decisions.csv"]
        myths = pd.read_csv(base / "myths.csv")
        emb = np.load(base / "embeddings_mpnet.npy")
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        myths["row"] = np.arange(len(myths))
        myths = myths[myths.n_words >= MIN_WORDS]
        key = ["run_id", "agent"]
        r1 = myths[myths["round"] == 1].set_index(key)
        r10 = myths[myths["round"] == 10].set_index(key)
        idx = r1.index.intersection(r10.index)
        e1, e10 = emb[r1.loc[idx, "row"].to_numpy()], emb[r10.loc[idx, "row"].to_numpy()]
        a = r1.loc[idx, ["family", "mixed", "size", "task_order", "composition"]].copy()
        a["self_change"] = 1 - np.einsum("ij,ij->i", e1, e10)

        # Leave-run-out round-1 centroid per family within this data set.
        r1_all = myths[myths["round"] == 1]
        e_r1 = emb[r1_all.row.to_numpy()]
        drift = np.empty(len(idx))
        runs = idx.get_level_values(0).to_numpy()
        fams = a.family.to_numpy()
        for (fam, run), pos in pd.Series(range(len(idx))).groupby([fams, runs]):
            mask = ((r1_all.family == fam) & (r1_all.run_id != run)).to_numpy()
            c = e_r1[mask].mean(axis=0)
            c = c / np.linalg.norm(c)
            p = pos.to_numpy()
            drift[p] = e1[p] @ c - e10[p] @ c
        a["style_drift"] = drift

        dec = pd.read_csv(base / "decisions.csv")
        inv = dec[dec.role == "investor"]
        g = inv.groupby(key).sent
        a = a.join(inv[inv["round"] <= 4].groupby(key).sent.mean().rename("early"))
        a = a.join(inv[inv["round"] >= 7].groupby(key).sent.mean().rename("late"))
        a = a.join(g.mean().rename("mean_send")).join((g.apply(lambda s: (s >= 5 - 1e-9).mean())).rename("at_max"))
        a["send_change"] = a.late - a.early
        a["abs_change"] = a.send_change.abs()
        a["dataset"] = name
        agents.append(a.reset_index())
    a = pd.concat(agents, ignore_index=True)
    a["kind"] = pd.Series(np.where(~a.mixed.astype(bool), "single", "mixed")) + "_" + np.where(a["size"] == 2, "dyad", "pop")
    return a, inputs


def exact_perm_spearman(x, y):
    """Spearman rho and two-sided exact permutation p over all orderings of y."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rho = stats.spearmanr(rx, ry).statistic
    perms = [stats.spearmanr(rx, np.array(p)).statistic for p in itertools.permutations(ry)]
    p = np.mean(np.abs(perms) >= abs(rho) - 1e-12)
    return rho, p, math.factorial(len(x))


def family_table(a):
    run = a.groupby(["dataset", "family", "kind", "task_order", "run_id"]).agg(
        self_change=("self_change", "mean"), style_drift=("style_drift", "mean"),
        abs_change=("abs_change", "mean"), send_change=("send_change", "mean"), early_send=("early", "mean"),
        mean_send=("mean_send", "mean"), at_max=("at_max", "mean"))
    cell = run.groupby(["dataset", "family", "kind", "task_order"]).mean()
    fam = cell.groupby(["dataset", "family"]).mean()
    fam_sd = run.groupby(["dataset", "family"]).std()
    # Partner sensitivity: |mixed - single| mean send, per size and task order.
    c = cell.mean_send.unstack("kind")
    sens = pd.concat([(c.mixed_dyad - c.single_dyad).abs(), (c.mixed_pop - c.single_pop).abs()], axis=1).mean(axis=1)
    fam["partner_sensitivity"] = sens.groupby(["dataset", "family"]).mean()
    fam["n_runs"] = run.groupby(["dataset", "family"]).size()
    fam["n_cells"] = cell.groupby(["dataset", "family"]).size()
    return run, cell, fam.reset_index(), fam_sd.reset_index()


def family_tests(fam):
    rows = []
    subsets = {"all six": fam, "no ceiling-locked": fam[fam.at_max < CEILING_LOCK],
               "also without Opus (post hoc)": fam[(fam.at_max < CEILING_LOCK) & (fam.family != "Opus")],
               "September only": fam[fam.dataset == "september"], "frontier only": fam[fam.dataset == "frontier"]}
    for sub_name, f in subsets.items():
        for myth in ["self_change", "style_drift"]:
            for beh in ["abs_change", "partner_sensitivity"]:
                rho, p, n_perm = exact_perm_spearman(f[myth].to_numpy(), f[beh].to_numpy())
                loo = []
                if len(f) > 3:
                    for i in range(len(f)):
                        g = f.drop(f.index[i])
                        loo.append(stats.spearmanr(g[myth], g[beh]).statistic)
                rows.append(dict(subset=sub_name, n_families=len(f), myth=myth, behaviour=beh, rho=rho,
                                 exact_p=p, orderings=n_perm,
                                 loo_min=min(loo) if loo else np.nan, loo_max=max(loo) if loo else np.nan))
    return pd.DataFrame(rows)


def bootstrap_family_order(run, families, n=2000, seed=0):
    """Resample runs within each family x cell, recompute family means and the family rho."""
    rng = np.random.default_rng(seed)
    r = run.reset_index()
    r = r[r.family.isin(families)]
    cells = {k: g for k, g in r.groupby(["family", "kind", "task_order"])}
    out = []
    for _ in range(n):
        means = {}
        for (fam, kind, order), g in cells.items():
            s = g.iloc[rng.integers(0, len(g), len(g))]
            means.setdefault(fam, []).append(s[["self_change", "style_drift", "abs_change"]].mean())
        f = pd.DataFrame({fam: pd.concat(v, axis=1).mean(axis=1) for fam, v in means.items()}).T
        row = {m: stats.spearmanr(f[m], f.abs_change).statistic for m in ["self_change", "style_drift"]}
        if {"Sol", "Sonnet"} <= set(f.index):
            row["sol_gt_sonnet_play"] = float(f.loc["Sol", "abs_change"] > f.loc["Sonnet", "abs_change"])
        out.append(row)
    b = pd.DataFrame(out)
    res = {"families": "+".join(families), "n_boot": n}
    for m in ["self_change", "style_drift"]:
        res[f"{m}_share_rho_eq_-1"] = float((b[m] <= -1 + 1e-9).mean())
        res[f"{m}_share_rho_lt_0"] = float((b[m] < 0).mean())
    if "sol_gt_sonnet_play" in b:
        res["share_sol_play_change_gt_sonnet"] = b.sol_gt_sonnet_play.mean()
    return res


def cluster_boot_spearman(df, x, y, cluster, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(cluster)]
    vals = []
    for _ in range(n):
        s = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if s[x].std() > 0 and s[y].std() > 0:
            vals.append(stats.spearmanr(s[x], s[y]).statistic)
    return np.percentile(vals, [2.5, 97.5])


def within_family(run):
    """Run-level, cell-centred Spearman of myth change vs behaviour within each family."""
    r = run.reset_index()
    for col in ["self_change", "style_drift", "abs_change", "mean_send"]:
        r[col + "_c"] = r[col] - r.groupby(["dataset", "family", "kind", "task_order"])[col].transform("mean")
    rows = []
    for (ds, fam), g in r.groupby(["dataset", "family"]):
        for myth in ["self_change", "style_drift"]:
            for beh in ["abs_change", "mean_send"]:
                x, y = g[myth + "_c"], g[beh + "_c"]
                if y.std() < 1e-9:
                    rows.append(dict(dataset=ds, family=fam, myth=myth, behaviour=beh, n_runs=len(g),
                                     rho=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan, note="sends never vary"))
                    continue
                res = stats.spearmanr(x, y)
                lo, hi = cluster_boot_spearman(g, myth + "_c", beh + "_c", "run_id")
                rows.append(dict(dataset=ds, family=fam, myth=myth, behaviour=beh, n_runs=len(g),
                                 rho=res.statistic, p=res.pvalue, ci_lo=lo, ci_hi=hi, note=""))
    return pd.DataFrame(rows)


def cell_level(cell):
    """Within-family: across a family's 8 cells, do cells with more myth change show less play change?"""
    c = cell.reset_index()
    rows = []
    for myth in ["self_change", "style_drift"]:
        d = c.copy()
        for col in [myth, "abs_change"]:
            d[col + "_c"] = d[col] - d.groupby(["dataset", "family"])[col].transform("mean")
        obs = stats.spearmanr(d[myth + "_c"], d["abs_change_c"]).statistic
        rng = np.random.default_rng(1)
        null = []
        for _ in range(5000):
            sh = d.groupby(["dataset", "family"])["abs_change_c"].transform(lambda s: rng.permutation(s.to_numpy()))
            null.append(stats.spearmanr(d[myth + "_c"], sh).statistic)
        rows.append(dict(myth=myth, n_cells=len(d), rho_within_family=obs,
                         perm_p=float(np.mean(np.abs(null) >= abs(obs)))))
    return pd.DataFrame(rows)


def plot(fam, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, myth, xlabel in [(axes[0], "self_change", "Myth self-change, round 1 → 10\n(1 − cosine, own myths)"),
                             (axes[1], "style_drift", "Style drift from family's round-1 myths\n(drop in cosine to centroid)")]:
        for _, r in fam.iterrows():
            locked = r.at_max >= CEILING_LOCK
            ax.scatter(r[myth], r.abs_change, s=80, marker="o" if r.dataset == "september" else "s",
                       facecolor="white" if locked else "#3b6ea8", edgecolor="#3b6ea8", linewidth=1.5, zorder=3)
            ax.annotate(f"{LABELS[r.family]}\n{r.at_max:.0%} at $5", (r[myth], r.abs_change),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Change in own send ($)\n|rounds 7–10 − rounds 1–4|")
    fig.text(0.5, -0.04, "Circles: September families; squares: frontier families. Hollow: sends at $5 in ≥95% of "
             "decisions (no room to change).", ha="center", fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"myth_change_vs_behaviour_change.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/analysis")
    args = ap.parse_args()
    configure_matplotlib()
    a, inputs = load(args.data_root)
    run, cell, fam, fam_sd = family_table(a)
    tests = family_tests(fam)
    within = within_family(run)
    cells = cell_level(cell)
    unlocked = fam[fam.at_max < CEILING_LOCK].family.tolist()
    boot = pd.DataFrame([bootstrap_family_order(run, unlocked)])
    pd.set_option("display.width", 200)
    with publish_figure(OUTPUT, inputs=inputs) as out:
        fam.round(4).to_csv(out / "family_summary.csv", index=False)
        fam_sd.round(4).to_csv(out / "family_run_sd.csv", index=False)
        cell.round(4).to_csv(out / "cell_summary.csv")
        tests.round(4).to_csv(out / "family_tests.csv", index=False)
        within.round(4).to_csv(out / "within_family_run_level.csv", index=False)
        cells.round(4).to_csv(out / "within_family_cell_level.csv", index=False)
        boot.round(4).to_csv(out / "bootstrap_family_order.csv", index=False)
        plot(fam, out)
    print(fam.round(3).to_string())
    print(fam_sd[["dataset", "family", "self_change", "style_drift", "abs_change"]].round(3).to_string())
    print(tests.round(3).to_string())
    print(within.round(3).to_string())
    print(cells.round(3).to_string())
    print(boot.T.to_string())


if __name__ == "__main__":
    main()
