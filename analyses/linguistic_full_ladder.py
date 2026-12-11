#!/usr/bin/env python3
"""Word-adoption, placebo, marker-uptake, style-drift, and PCA/768-d convergence on all 15 populations.

Extends the September n=10 linguistic analyses (300 myth-bearing runs: 3 dyad + 6 mixed
population + homogeneous controls) to include the 180 myth-bearing November completion runs
(the 9 remaining two-family 8-agent compositions, 480 myth-bearing runs total; 31,200 myths).

Two-step usage so raw JSON reads outside the workspace stay isolated:
  1. Extract the 180 November runs into data/analysis/linguistic_full_20261210/november_myths.csv:
       python3 analyses/linguistic_full_ladder.py --extract-november
  2. Run embeddings, word-adoption/placebo/marker/style, and PCA/768-d convergence + plots:
       python3 analyses/linguistic_full_ladder.py --run

Outputs (no LLM API calls):
  data/analysis/linguistic_full_20261210/          (myths.csv, embeddings_mpnet.npy, uptake_children.csv, ...)
  docs/figures/linguistic_analysis_full_20261210/  (word adoption, placebo, markers, style drift + plots)
  docs/figures/myth_convergence_map_full_20261210/ (PCA maps, chosen-axes time maps, 768-d convergence + plots)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyses import linguistic_corpus as lc  # noqa: E402
from analyses import linguistic_datasets as ld  # noqa: E402
from analyses import linguistic_uptake as lu  # noqa: E402
from analyses import myth_convergence_map as mcm  # noqa: E402
from analyses import myth_map_significance as mms  # noqa: E402
from analyses import plot_myth_trajectory_panel as pmtp  # noqa: E402
from analyses import plot_word_adoption_panel as pwap  # noqa: E402
from analyses import population_ladder_full as plf  # noqa: E402
from analyses._shared import configure_matplotlib  # noqa: E402
from src.experiment_condition import check_pooled_conditions, validate_output_provenance  # noqa: E402

N10_DATA = ROOT / "data/analysis/linguistic_n10_20261001"
LADDER_PROV = ROOT / "docs/figures/population_ladder_full_20261127/provenance.json"
MVA_FULL_PROV = ROOT / "docs/figures/mixed_vs_average_full_20261210/provenance.json"

DATA_OUT = ROOT / "data/analysis/linguistic_full_20261210"
LING_OUT = ROOT / "docs/figures/linguistic_analysis_full_20261210"
MAP_OUT = ROOT / "docs/figures/myth_convergence_map_full_20261210"

FAMILIES = ("Sonnet", "Gemini", "GPT")
COLORS = {"Sonnet": "#7570b3", "GPT": "#d95f02", "Gemini": "#1b9e77"}
MIN_WORDS = lu.MIN_WORDS


# --------------------------------------------------------------------------- 1. Extract November myths

def extract_november(new_root: Path | None = None) -> Path:
    """Extract myths.csv rows for the 180 myth-bearing November completion runs."""
    prov = json.loads(LADDER_PROV.read_text(encoding="utf-8"))
    nov_paths = [Path(p) for p in prov["pools"]["november"]["paths"]]
    assert len(nov_paths) == 270, len(nov_paths)

    rows = []
    myth_runs = 0
    for p in nov_paths:
        src = (new_root / p.relative_to(p.parents[5])) if new_root is not None else p
        run = json.loads(src.read_text(encoding="utf-8"))
        task_order = "_".join(run["task_order"])
        if task_order == "game":
            continue
        myth_runs += 1
        meta = run["run_metadata"]
        per_agent = meta["llm_request"]["agents"]
        fams = {a: lc.family(v["model"]) for a, v in per_agent.items()}
        comp = plf.canonical(" + ".join(f"{n} {f}" for f, n in pd.Series(list(fams.values())).value_counts().items()))
        base = {
            "run_id": p.stem,
            "path": str(p),
            "size": len(fams),
            "composition": comp,
            "mixed": True,
            "task_order": task_order,
            "replicate_id": int(meta["replicate_id"]),
        }
        for entry in run["conversation_history"]:
            rnd = int(entry["round"])
            partner = {}
            for pair in entry["pairings"]:
                partner[pair["investor"]] = pair["trustee"]
                partner[pair["trustee"]] = pair["investor"]
            exposures = entry.get("myth_exposures") or {}
            for agent, text in (entry.get("myths") or {}).items():
                exp = exposures.get(agent) or {}
                author = exp.get("original_author_id")
                rows.append({
                    **base,
                    "round": rnd,
                    "agent": agent,
                    "family": fams[agent],
                    "partner_this_round": partner.get(agent),
                    "exposed_author": author,
                    "exposed_family": fams.get(author) if author else None,
                    "exposed_round": exp.get("source_round"),
                    "text": text,
                    "n_words": len(str(text).split()),
                })
    assert myth_runs == 180, myth_runs
    df = pd.DataFrame(rows)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_OUT / "november_myths.csv"
    df.to_csv(out_csv, index=False)
    print(f"extracted {len(df)} myths from {myth_runs} November runs -> {out_csv}")
    return out_csv


# --------------------------------------------------------------------------- 2. Pool + embeddings

def build_corpus_and_embeddings() -> tuple[pd.DataFrame, np.ndarray]:
    """Combine N10 myths/embeddings with November myths and encode only the new texts locally."""
    n10_myths = pd.read_csv(N10_DATA / "myths.csv")
    n10_emb = np.load(N10_DATA / "embeddings_mpnet.npy")
    assert len(n10_myths) == len(n10_emb) == 16800

    nov_myths = pd.read_csv(DATA_OUT / "november_myths.csv")
    assert nov_myths["run_id"].nunique() == 180
    assert not (set(n10_myths["run_id"]) & set(nov_myths["run_id"]))

    myths = pd.concat([n10_myths, nov_myths], ignore_index=True)
    myths["text"] = myths["text"].fillna("")
    myths["valid"] = myths["n_words"] >= MIN_WORDS
    myths.to_csv(DATA_OUT / "myths.csv", index=False)

    emb_path = DATA_OUT / "embeddings_mpnet.npy"
    if emb_path.exists():
        emb = np.load(emb_path)
        if len(emb) == len(myths):
            print(f"loaded cached full embeddings {emb.shape} from {emb_path}")
            return myths, emb

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-mpnet-base-v2", local_files_only=True)
    nov_texts = nov_myths["text"].fillna("").tolist()
    print(f"encoding {len(nov_texts)} new November myths with local all-mpnet-base-v2...")
    nov_emb = model.encode(nov_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=False)
    emb = np.vstack([n10_emb, np.asarray(nov_emb, dtype=n10_emb.dtype)])
    assert len(emb) == len(myths)
    np.save(emb_path, emb)
    print(f"saved combined embeddings {emb.shape} -> {emb_path}")
    return myths, emb


# --------------------------------------------------------------------------- 3. Word adoption + placebo + markers + style

def run_word_adoption_placebo(myths: pd.DataFrame, words: list, hist: list, cands: dict, children: pd.DataFrame) -> pd.DataFrame:
    """Future-myth placebo across all 480 myth runs (logic from analyses/word_adoption_placebo.py)."""
    later = myths[myths["round"] > 1]
    assert (later["exposed_round"] == later["round"] - 1).all()
    idx = lu.index_of(myths)

    shown_words: dict[tuple, set] = {}
    earlier_words: dict[tuple, set] = {}
    for (run, agent), g in myths.groupby(["run_id", "agent"]):
        acc: set[str] = set()
        for i in g.sort_values("round").index:
            p = idx.get((run, myths.at[i, "exposed_round"], myths.at[i, "exposed_author"])) \
                if pd.notna(myths.at[i, "exposed_author"]) else None
            if p is not None:
                acc |= words[p]
            t = int(myths.at[i, "round"])
            earlier_words[(run, agent, t)] = shown_words.get((run, agent, t - 1), set())
            shown_words[(run, agent, t)] = set(acc)

    def share(i, pool):
        new = words[i] - hist[i]
        return len(new & pool) / len(pool) if pool else np.nan

    valid = myths[myths["valid"]]
    by_run_round = {k: g.index.to_list() for k, g in valid.groupby(["run_id", "round"])}
    by_cell_round = {k: g.index.to_list() for k, g in valid.groupby(["composition", "task_order", "round"])}

    def same_round_nulls(i, p):
        r = myths.loc[i]
        t, pfam = int(r["round"]), myths.at[p, "family"]
        if r["size"] == 8:
            return [j for j in by_run_round.get((r.run_id, t), [])
                    if myths.at[j, "agent"] not in (r.agent, r.exposed_author, r.partner_this_round)
                    and myths.at[j, "family"] == pfam]
        return [j for j in by_cell_round.get((r.composition, r.task_order, t), [])
                if myths.at[j, "run_id"] != r.run_id and myths.at[j, "family"] == pfam
                and (r.mixed or myths.at[j, "agent"] == r.exposed_author)]

    rows = []
    for i, js in cands.items():
        p = js[0]
        r = myths.loc[i]
        f = idx.get((r.run_id, int(r["round"]), r.exposed_author))
        if f is None or not myths.at[f, "valid"]:
            rows.append({"i": i, "placebo_ok": False})
            continue
        H = hist[i]
        pool_p = words[p] - H
        pool_f = words[f] - H
        seen = shown_words[(r.run_id, r.agent, int(r["round"]))]
        earlier = earlier_words[(r.run_id, r.agent, int(r["round"]))]
        rows.append({
            "i": i, "placebo_ok": True,
            "adopt_placebo": share(i, pool_f),
            "adopt_null_same_round": np.nanmean([share(i, words[j] - H) for j in same_round_nulls(i, p)] or [np.nan]),
            "adopt_shown_only": share(i, pool_p - words[f]),
            "adopt_future_unseen": share(i, pool_f - seen),
            "adopt_shared": share(i, pool_p & words[f]),
            "adopt_sym_shown_only": share(i, pool_p - words[f] - earlier),
            "adopt_sym_future_only": share(i, pool_f - words[p] - earlier),
            "overlap_placebo_with_shown": len(pool_f & pool_p) / len(pool_f) if pool_f else np.nan,
            "partner_now_is_author": r.partner_this_round == r.exposed_author,
        })
    pl = pd.DataFrame(rows).set_index("i")
    ch = children.copy()
    ch.index = list(cands.keys())
    ch = ch.join(pl)
    ch = ch[ch["placebo_ok"]].copy()
    ch.to_csv(DATA_OUT / "placebo_children.csv", index=False)

    cols = ["adopt_parent", "adopt_null", "adopt_null_same_round", "adopt_placebo", "adopt_shown_only",
            "adopt_future_unseen", "adopt_shared", "adopt_sym_shown_only", "adopt_sym_future_only",
            "overlap_placebo_with_shown"]
    per_run = ch.groupby(["size", "exposure", "run_id"])[cols].mean().reset_index()
    per_run.to_csv(LING_OUT / "placebo_per_run.csv", index=False)

    order = [(2, "homogeneous"), (2, "mixed, other family"), (8, "homogeneous"),
             (8, "mixed, same family"), (8, "mixed, other family")]
    contrasts = {
        "shown_vs_unseen": ("adopt_parent", "adopt_null"),
        "shown_vs_placebo": ("adopt_parent", "adopt_placebo"),
        "placebo_vs_unseen": ("adopt_placebo", "adopt_null"),
        "placebo_vs_unseen_same_round": ("adopt_placebo", "adopt_null_same_round"),
        "shownonly_vs_futureunseen": ("adopt_shown_only", "adopt_future_unseen"),
        "sym_shown_vs_future": ("adopt_sym_shown_only", "adopt_sym_future_only"),
    }
    out = []
    for size, exp in order:
        g = per_run[(per_run["size"] == size) & (per_run["exposure"] == exp)]
        rec = {"size": size, "exposure": exp, "n_runs": len(g),
               "n_pairs": int(((ch["size"] == size) & (ch["exposure"] == exp)).sum())}
        for c in cols:
            rec[c] = g[c].mean()
            rec[c + "_sd"] = g[c].std(ddof=1)
        for name, (a, b) in contrasts.items():
            d = (g[a] - g[b]).dropna().round(10)
            rec[f"{name}_ratio"] = g[a].mean() / g[b].mean() if g[b].mean() else np.nan
            rec[f"{name}_runs_pos"] = int((d > 0).sum())
            rec[f"{name}_n"] = len(d)
            rec[f"{name}_p"] = stats.wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
        out.append(rec)
    out_df = pd.DataFrame(out)
    out_df.to_csv(LING_OUT / "placebo_summary.csv", index=False)
    return out_df


def run_linguistic_suite(myths: pd.DataFrame, emb: np.ndarray) -> dict:
    """Run word adoption, placebo, marker uptake, and style drift across all 480 myth runs."""
    LING_OUT.mkdir(parents=True, exist_ok=True)
    lu.DATA = DATA_OUT
    lu.FIGS = LING_OUT
    lu.FAMILIES = list(FAMILIES)
    lu.FAMILY_COLORS = dict(COLORS)
    pwap.FIGS = LING_OUT

    emb_unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    words = [lu.content_words(t) for t in myths["text"]]
    hist = lu.own_history(myths, words)
    cands = lu.null_candidates(myths)
    children = lu.child_table(myths, words, hist, emb_unit, cands)
    children.to_csv(DATA_OUT / "uptake_children.csv", index=False)

    lu.write_reuse(children)
    pwap.main()  # draws language_reuse_words_only.png + language_reuse_meaning_only.png
    placebo_summary = run_word_adoption_placebo(myths, words, hist, cands, children)

    rng = np.random.default_rng(20261210)
    X, vocab = lu.marker_matrix(myths)
    H = lu.history_matrix(myths, X)
    spec, markers, rates = lu.marker_tests(myths, X, vocab, H, cands, 1000, rng)
    spec.to_csv(LING_OUT / "marker_specific_uptake.csv", index=False)
    markers.to_csv(LING_OUT / "family_markers_top25.csv", index=False)
    rates.to_csv(LING_OUT / "marker_rates_by_round.csv", index=False)
    lu.plot_marker_rates(rates)

    probs, accuracy = lu.style_classifier(myths)
    probs.to_csv(DATA_OUT / "style_probabilities.csv", index=False)
    drift = lu.style_drift(probs)
    drift.to_csv(LING_OUT / "style_drift_by_round.csv", index=False)
    lu.plot_style(drift, accuracy)
    print(f"style classifier accuracy (held-out homogeneous): {accuracy:.4f}")

    return {
        "n_myths": len(myths),
        "n_valid": int(myths["valid"].sum()),
        "n_cands": len(cands),
        "style_acc": accuracy,
        "reuse": pd.read_csv(LING_OUT / "reuse_summary.csv"),
        "placebo": placebo_summary,
        "markers": spec,
    }


# --------------------------------------------------------------------------- 4. PCA + 768-d convergence maps

def plot_pooled_trajectory_panel(myths: pd.DataFrame, emb: np.ndarray, ds, size: int, axes_mode: str, out: Path) -> None:
    """Pooled single-model vs mixed trajectory panel (same style as plot_myth_trajectory_panel.py)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.interpolate import make_interp_spline

    configure_matplotlib()
    df = myths.copy()
    m = mcm.Map(df, emb) if axes_mode == "pca" else pmtp.ChosenMap(df, emb, ds)
    cell = df[df["size"] == size]
    rounds = np.array(mcm.ROUNDS)
    t = np.linspace(rounds[0], rounds[-1], 120)
    out_name = (f"myth_map_trajectories_{size}agent_pooled.png" if axes_mode == "pca"
                else f"myth_time_map_{size}agent_pooled.png")

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.5), sharex=True, sharey=True)
    for ax, mixed in zip(axs, (False, True)):
        runs = cell[cell.mixed == mixed]
        ax.set_facecolor(pmtp.BG)
        for fam in ds.families:
            last = runs[(runs.family == fam) & (runs["round"] == mcm.ROUNDS[-1])]
            if last.empty:
                continue
            d = m.density(last, bw=0.3)
            cmap = LinearSegmentedColormap.from_list(fam, [mcm.shade(ds.colors[fam], 0), ds.colors[fam]])
            ax.contourf(m.gx, m.gy, d, levels=np.linspace(d.max() * 0.15, d.max(), 6), cmap=cmap, alpha=pmtp.BAND_ALPHA)
        for fam in ds.families:
            f = runs[runs.family == fam]
            if f.empty:
                continue
            color = ds.colors[fam]
            per_run = f[f["round"] == mcm.ROUNDS[-1]].groupby("run_id")[["x", "y"]].mean()
            ax.scatter(per_run.x, per_run.y, s=8, color=color, alpha=0.75, lw=0.3, edgecolor="white", zorder=3)
            path = f.groupby("round")[["x", "y"]].mean().reindex(rounds)
            sx = make_interp_spline(rounds, path.x, k=3)(t)
            sy = make_interp_spline(rounds, path.y, k=3)(t)
            ax.plot(sx, sy, color="k", lw=pmtp.PATH_LW + 1.1, solid_capstyle="round", zorder=4)
            for a in range(len(t) - 1):
                ax.plot(sx[a:a + 2], sy[a:a + 2], color=pmtp.tone(color, a / len(t)), lw=pmtp.PATH_LW,
                        solid_capstyle="round", zorder=4.5)
            for r in mcm.MARK_ROUNDS:
                ax.scatter(*path.loc[r], s=26, color=pmtp.tone(color, (r - 1) / (rounds[-1] - 1)),
                           edgecolor="k", lw=0.7, zorder=6)
            ax.text(*path.loc[1], f" {fam}", fontsize=8, color=color, fontweight="bold", zorder=7, va="center")
        kind = "Single-model" if not mixed else "Mixed"
        ax.set_title(f"{kind} {'populations' if size == 8 else 'dyads'} (n={runs.run_id.nunique()} runs)", fontsize=9.5, pad=4)
        ax.set_xlim(*m.xr)
        ax.set_ylim(*m.yr)
        ax.tick_params(labelsize=8)
        ax.set_xlabel(m.xlabel, fontsize=8.5)
    axs[0].set_ylabel(m.ylabel, fontsize=8.5)
    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(out / out_name, dpi=300)
    plt.close(fig)


def run_convergence_suite(myths_all: pd.DataFrame, emb_all: np.ndarray) -> dict:
    """Run PCA trajectory maps, chosen-axes time maps, and 768-d convergence tests (without moral judge)."""
    MAP_OUT.mkdir(parents=True, exist_ok=True)
    valid_mask = (myths_all["n_words"] >= MIN_WORDS).to_numpy()
    myths = myths_all[valid_mask].reset_index(drop=True)
    emb = emb_all[valid_mask]
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

    ds = ld.Dataset(
        "full_ladder", DATA_OUT, MAP_OUT,
        {"claude-sonnet-4.5": "Sonnet", "gpt-5-nano": "GPT", "gemini-3.7-flash": "Gemini"},
        False, FAMILIES, COLORS,
    )

    m = mcm.Map(myths, emb)
    for size in (8, 2):
        mcm.plot_trajectories(myths, m, ds, size, MAP_OUT)
        plot_pooled_trajectory_panel(myths, emb, ds, size, "pca", MAP_OUT)
        plot_pooled_trajectory_panel(myths, emb, ds, size, "time", MAP_OUT)

    sep = mcm.family_separation(myths, emb).round(3)
    sep.to_csv(MAP_OUT / "family_separation.csv", index=False)
    pconv = mcm.partner_convergence(myths, emb).round(3)
    pconv.to_csv(MAP_OUT / "partner_convergence.csv", index=False)

    rng = np.random.default_rng(mms.SEED)
    myths["group"] = [mms.group_of(r, ds.families) for r in myths.itertuples()]
    curves, boots = mms.distance_curves(myths, emb, ds, rng)
    curves.round(4).to_csv(MAP_OUT / "convergence_over_rounds.csv", index=False)
    mms.plot_distance_curves(curves, ds, MAP_OUT)

    x_dir, y_dir = mms.chosen_axes(myths, emb, ds)
    for size in (8, 2):
        mms.plot_family_time_map(myths, emb, ds, x_dir, y_dir, size, MAP_OUT)

    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict

    pca = PCA(2, svd_solver="full").fit(emb)
    var = pd.DataFrame([
        dict(view="PCA map (PC1 + PC2)", **mms.share_kept(myths, emb, list(pca.components_))),
        dict(view="Chosen axes (family + time)", **mms.share_kept(myths, emb, [x_dir, y_dir])),
    ])
    var.round(3).to_csv(MAP_OUT / "variance.csv", index=False)

    # Significance tests (1, 2, 4, 5, 6 from myth_map_significance.py; moral-label tests omitted)
    rows = []
    for to in mms.TASK_ORDERS:
        s = myths[(myths["round"] == 1) & (myths.task_order == to)]
        pred = cross_val_predict(LogisticRegression(max_iter=2000), emb[s.index], s.family,
                                 groups=s.run_id, cv=GroupKFold(5))
        acc = float((pred == s.family).mean())
        base = float(s.family.value_counts(normalize=True).max())
        p = stats.binomtest(int((pred == s.family).sum()), len(s), base, alternative="greater").pvalue
        mms.add(rows, f"Round-1 myths reveal the family ({mms.TASK_ORDERS[to]})",
                "logistic regression, 5 folds split by run",
                f"accuracy {acc:.3f} vs {base:.3f} largest-family guess", p, f"{len(s)} myths")
    for to in mms.TASK_ORDERS:
        s = myths[(myths["round"] == 1) & (myths.task_order == to) & (~myths.mixed)]
        runs = s.groupby("run_id")
        fam = runs.family.first().to_numpy()
        cent = np.stack([mms.unit(emb[s.index[ix]].mean(0)) for ix in runs.indices.values()])
        sim = cent @ cent.T
        off = ~np.eye(len(fam), dtype=bool)
        obs = sim[(fam[:, None] == fam[None, :]) & off].mean() - sim[off & ~(fam[:, None] == fam[None, :])].mean()
        null = np.array([
            sim[(p_f[:, None] == p_f[None, :]) & off].mean() - sim[off & ~(p_f[:, None] == p_f[None, :])].mean()
            for p_f in (rng.permutation(fam) for _ in range(10000))
        ])
        mms.add(rows, f"Round-1 families differ, run level ({mms.TASK_ORDERS[to]})",
                "permute family labels over single-model runs",
                f"within - between family similarity {obs:.3f}", (np.sum(null >= obs) + 1) / 10001, f"{len(fam)} runs")
    for (to, size, group, pair), draws in boots.items():
        c = curves[(curves.task_order == to) & (curves["size"] == size) & (curves.group == group) & (curves.pair == pair)]
        d1, d10 = c[c["round"] == 1].distance.iloc[0], c[c["round"] == 10].distance.iloc[0]
        lo, hi = np.nanpercentile(draws[:, -1] - draws[:, 0], [2.5, 97.5])
        kind = "single-model" if group == "single" else "mixed"
        mms.add(rows, f"{kind.capitalize()} {pair}: family distance round 1 -> 10 ({size} agents, {mms.TASK_ORDERS[to]})",
                "paired run bootstrap of the change (different-run pairs)",
                f"{d1:.3f} -> {d10:.3f} ({d10 - d1:+.3f}); 95% interval [{lo:+.3f}, {hi:+.3f}]", np.nan,
                f"{c.n_runs.iloc[0]} runs", "interval excludes 0" if lo > 0 or hi < 0 else "interval includes 0")
    for (to, size, group, pair), mx in boots.items():
        if group == "single" or (to, size, "single", pair) not in boots:
            continue
        sg = boots[(to, size, "single", pair)]
        c = curves[(curves.task_order == to) & (curves["size"] == size) & (curves.pair == pair) & (curves["round"] == 10)]
        d_s, d_m = c[c.group == "single"].distance.iloc[0], c[c.group == group].distance.iloc[0]
        lo, hi = np.nanpercentile(mx[:, -1] - sg[:, -1], [2.5, 97.5])
        mms.add(rows, f"Round 10, {pair}: mixed vs single-model distance ({size} agents, {mms.TASK_ORDERS[to]})",
                "run bootstrap of the difference (different-run pairs)",
                f"single {d_s:.3f} vs mixed {d_m:.3f} ({d_m - d_s:+.3f}); 95% interval [{lo:+.3f}, {hi:+.3f}]", np.nan,
                f"{c[c.group == 'single'].n_runs.iloc[0]} vs {c[c.group == group].n_runs.iloc[0]} runs",
                "interval excludes 0" if lo > 0 or hi < 0 else "interval includes 0")
    sig = pd.DataFrame(rows)
    sig.to_csv(MAP_OUT / "significance.csv", index=False, float_format="%.3g")

    return {"pca_var": (m.xlabel, m.ylabel), "variance": var, "sep": sep, "sig": sig}


# --------------------------------------------------------------------------- 5. READMEs & Provenance

def write_provenance_for_480(myths: pd.DataFrame, out: Path) -> None:
    """Filter the validated 720-run manifest down to the 480 myth-bearing runs."""
    base = json.loads(MVA_FULL_PROV.read_text(encoding="utf-8"))
    used_rel = set(myths["path"].unique())
    # Match either full path (November) or repo-relative suffix (September N10)
    keep_runs = [
        r for r in base["runs"]
        if (r["path"] in used_rel) or any(r["path"].endswith("/" + u) for u in used_rel)
    ]
    assert len(keep_runs) == 480, len(keep_runs)
    keep_paths = {r["path"] for r in keep_runs}
    pools = {
        name: [p for p in d["paths"] if p in keep_paths]
        for name, d in base["pools"].items()
    }
    conditions_by_path = {r["path"]: r["condition"] for r in keep_runs}
    per_pool, cross = check_pooled_conditions(conditions_by_path, pools, base["allowed_differences"])
    outputs = sorted(
        p for p in out.iterdir()
        if p.is_file() and p.name != "provenance.json" and not p.name.startswith(".")
    )
    doc = {
        "provenance_version": 2,
        "n_runs": len(keep_runs),
        "runs": keep_runs,
        "allowed_differences": base["allowed_differences"],
        "legacy_reason": None,
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs},
        "pools": {name: {"paths": paths, "observed_differences": per_pool[name]} for name, paths in pools.items()},
        "pool_reason": base["pool_reason"] + " Restricted here to the 480 myth-bearing runs (game-only runs have no myths).",
        "observed_differences": cross,
    }
    validate_output_provenance(doc)
    (out / "provenance.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"provenance: {doc['n_runs']} runs, {len(outputs)} outputs -> {out / 'provenance.json'}")


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_readmes(ling: dict, cmap: dict) -> None:
    reuse = ling["reuse"]
    pl = ling["placebo"]
    mk = ling["markers"]
    ling_lines = [
        "# Linguistic uptake, placebo, markers & style drift — full 15 populations (2026-12-10)",
        "",
        f"Covers all **480 myth-bearing runs** (300 from `september_n10` + 180 November completion runs "
        f"for the 9 new populations; {ling['n_myths']} myths, {ling['n_valid']} valid ≥{MIN_WORDS} words, "
        f"{ling['n_cands']} exposed child myths).",
        "",
        "## Word adoption & cosine similarity (`reuse_summary.csv`)",
        "",
        "All `p`-values below are uncorrected two-sided paired Wilcoxon tests over runs.",
        "",
        "| Size | Exposure | n_runs | Adopt shown | Adopt unseen | Excess [95% CI] | p (uncorr.) | Runs > 0 | Cosine excess | Cos p (uncorr.) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reuse.itertuples():
        ling_lines.append(
            f"| {r.size} | {r.exposure} | {r.n_runs} | {r.adopt_parent_mean:.4f} | {r.adopt_null_mean:.4f} | "
            f"{r.adopt_excess_mean:+.4f} [{r.adopt_excess_ci_lo:+.4f}, {r.adopt_excess_ci_hi:+.4f}] | "
            f"{r.adopt_excess_p:.2e} | {r.adopt_excess_runs_positive}/{r.n_runs} | "
            f"{r.cos_excess_mean:+.4f} | {r.cos_excess_p:.2e} |"
        )
    ling_lines += [
        "",
        "## Future-myth placebo (`placebo_summary.csv`)",
        "",
        "| Size | Exposure | n_runs | Shown / Unseen | Shown / Placebo | Placebo p (uncorr.) | Sym shown-only / future-only | Sym p (uncorr.) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in pl.itertuples():
        ling_lines.append(
            f"| {r.size} | {r.exposure} | {r.n_runs} | {r.shown_vs_unseen_ratio:.2f}× ({r.shown_vs_unseen_runs_pos}/{r.n_runs}) | "
            f"{r.shown_vs_placebo_ratio:.2f}× ({r.shown_vs_placebo_runs_pos}/{r.n_runs}) | {r.shown_vs_placebo_p:.2e} | "
            f"{r.sym_shown_vs_future_ratio:.2f}× ({r.sym_shown_vs_future_runs_pos}/{r.sym_shown_vs_future_n}) | {r.sym_shown_vs_future_p:.2e} |"
        )
    ling_lines += [
        "",
        "## Cross-family marker uptake (`marker_specific_uptake.csv`)",
        "",
        f"Style classifier held-out accuracy on homogeneous runs: **{ling['style_acc']:.3f}**.",
        "",
        "| Size | Child | Parent | n_markers | n_children | P(start \| used) | P(start \| not) | Excess | Perm p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in mk.itertuples():
        ling_lines.append(
            f"| {r.size} | {r.child_family} | {r.parent_family} | {r.n_markers} | {r.n_children} | "
            f"{r.p_start_if_parent_used:.4f} | {r.p_start_if_parent_did_not:.4f} | {r.excess:+.4f} | {r.p_perm:.4f} |"
        )
    (LING_OUT / "README.md").write_text("\n".join(ling_lines) + "\n", encoding="utf-8")

    sep = cmap["sep"]
    var = cmap["variance"]
    sig = cmap["sig"]
    map_lines = [
        "# Myth convergence map & 768-d word-spread measures — full 15 populations (2026-12-10)",
        "",
        "Covers all **480 myth-bearing runs** (300 from `september_n10` + 180 November completion runs). "
        f"PCA axes: {cmap['pca_var'][0]}, {cmap['pca_var'][1]}. "
        "(Round-1 moral-colored scatter omitted because the 180 November runs have no moral-judge labels.)",
        "",
        "## Variance explained (`variance.csv`)",
        "",
        _md_table(var),
        "",
        "## Family separation (`family_separation.csv`)",
        "",
        _md_table(sep),
        "",
        "## Significance tests (`significance.csv`)",
        "",
        _md_table(sig),
    ]
    (MAP_OUT / "README.md").write_text("\n".join(map_lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract-november", action="store_true", help="read the 180 November myth JSONs into november_myths.csv")
    ap.add_argument("--new-root", type=Path, default=None, help="optional override checkout holding November JSONs")
    ap.add_argument("--run", action="store_true", help="compute embeddings, word-adoption, placebo, markers, style, and PCA/768-d maps")
    args = ap.parse_args()
    if not (args.extract_november or args.run):
        ap.print_help()
        return
    if args.extract_november:
        extract_november(args.new_root)
    if args.run:
        myths, emb = build_corpus_and_embeddings()
        ling = run_linguistic_suite(myths, emb)
        cmap = run_convergence_suite(myths, emb)
        write_readmes(ling, cmap)
        write_provenance_for_480(myths, LING_OUT)
        write_provenance_for_480(myths, MAP_OUT)


if __name__ == "__main__":
    main()
