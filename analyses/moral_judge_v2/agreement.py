#!/usr/bin/env python3
"""Reliability of the v2 field judges on the calibration set (offline, no API calls).

Reads the per-judge CSVs written by judge_fields.py and reports, per field:
  - pairwise Cohen's kappa between judges, and Krippendorff's alpha (nominal) across the panel
  - test-retest agreement and kappa for each judge (k0 vs k1 on the retest subset)
  - each judge's agreement with the leave-one-out majority of the other judges
  - the same, split by the family that wrote the myth (own-family bias check)
  - the derived 3-way label against the old GLM / DeepSeek labels
  - human agreement, if a coded human sheet is given (--human, joined via the key)

  python3 analyses/moral_judge_v2/agreement.py
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/analysis/moral_judge_v2_20261211"
OUT = ROOT / "docs/research/moral_judge_v2_20261211"
FIELDS = ["send", "return", "conditionality", "noise", "derived_label"]


def kappa(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    a, b = a[m].astype(str), b[m].astype(str)
    if len(a) == 0:
        return np.nan
    po = (a == b).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


NO_LABEL = "(no label)"


def with_missing(x: pd.Series) -> pd.Series:
    """Treat a missing label as its own answer (a judge that gave no label disagrees with one that did)."""
    return x.astype(object).where(x.notna(), NO_LABEL)


def kripp_alpha(table: pd.DataFrame) -> float:
    """Nominal Krippendorff's alpha; rows = items, columns = coders, NaN = missing."""
    vals = table.astype(object).where(table.notna(), None).values.tolist()
    units = [[v for v in row if v is not None] for row in vals]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return np.nan
    cats = sorted({v for u in units for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        m = len(u)
        counts = np.zeros(len(cats))
        for v in u:
            counts[idx[v]] += 1
        o += (np.outer(counts, counts) - np.diag(counts)) / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    d_o = n - np.trace(o)
    d_e = (n * n - (n_c ** 2).sum()) / (n - 1)
    return 1 - d_o / d_e if d_e > 0 else np.nan


def majority(row: pd.Series) -> str | None:
    v = row.dropna().astype(str)
    if v.empty:
        return None
    top = v.value_counts()
    return top.index[0] if len(top) == 1 or top.iloc[0] > top.iloc[1] else None


def load(tag: str, sample: int) -> dict[str, pd.DataFrame]:
    out = {}
    for p in sorted(DATA.glob(f"{tag}__*__k{sample}.csv")):
        judge = p.stem.split("__")[1]
        d = pd.read_csv(p)
        out[judge] = d[d["status"] == "ok"].set_index("myth_id")
    return out


def like_for_like(meta: pd.DataFrame, tab: pd.DataFrame, n_boot: int = 2000) -> list[str]:
    """Old vs v2 agreement for the SAME judge pair (GLM, DeepSeek) on the SAME items.

    The panel alpha above is not comparable with the old kappa 0.53: different judges, and a
    sample that over-represents myths the old judges disagreed on. Only the strata drawn
    without regard to old agreement (random, human90) give a fair comparison.
    """
    rows, rng = [], np.random.default_rng(0)
    strata = {"random + human90 (fair comparison)": meta["stratum"].str.startswith(("random", "human90")),
              "old-disagreement strata (selected for low old agreement)": meta["stratum"].str.contains("disagree"),
              "all items with old labels": meta["old_glm_label"].notna() & meta["old_ds_label"].notna()}
    for name, mask in strata.items():
        ids = meta.index[mask]
        old = kappa(meta.loc[ids, "old_glm_label"], meta.loc[ids, "old_ds_label"])
        new = kappa(tab.loc[ids, "glm"], tab.loc[ids, "deepseek"])
        boot = []
        for _ in range(n_boot):
            pick = rng.choice(ids, len(ids))
            boot.append(kappa(tab.loc[pick, "glm"], tab.loc[pick, "deepseek"])
                        - kappa(meta.loc[pick, "old_glm_label"], meta.loc[pick, "old_ds_label"]))
        low, high = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({"items": name, "n": len(ids), "old_kappa": old, "v2_kappa": new,
                     "v2_minus_old": new - old, "ci_low": low, "ci_high": high})
    return ["## Like-for-like: GLM vs DeepSeek, old labels vs v2 derived label\n",
            "Same two judges on the same items. Only the first row is a fair comparison; the old "
            "kappa 0.53 (all n5 myths) and the panel alpha above are not comparable with each other.\n",
            pd.DataFrame(rows).round(3).to_markdown(index=False), "\n"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="calibration_sample")
    ap.add_argument("--sample", default=str(DATA / "calibration_sample.csv"))
    ap.add_argument("--human", help="coded human sheet CSV (item_no + fields + coder); joined via the key")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.sample).set_index("myth_id")
    main_ = load(args.tag, 0)
    retest = load(args.tag, 1)
    judges = sorted(main_)
    print(f"judges: {judges}; items: {len(meta)}")
    lines = [f"# v2 judge reliability on the calibration set\n", f"Judges: {', '.join(judges)}. Items: {len(meta)}.\n"]

    # 1. pairwise kappa + panel alpha
    rows = []
    for f in FIELDS:
        tab = pd.DataFrame({j: main_[j][f] for j in judges}).reindex(meta.index)
        rec = {"field": f, "alpha_panel": kripp_alpha(tab),
               "alpha_panel_no_label_counted": kripp_alpha(tab.apply(with_missing))}
        for a, b in combinations(judges, 2):
            rec[f"{a}~{b}"] = kappa(tab[a], tab[b])
        rows.append(rec)
    pw = pd.DataFrame(rows).set_index("field")
    pw.round(3).to_csv(OUT / "pairwise_kappa.csv")
    lines += ["## Panel alpha and pairwise kappa\n", pw.round(2).T.to_markdown(), "\n"]

    # 2. test-retest
    rows = []
    for j in judges:
        if j not in retest:
            continue
        ids = retest[j].index.intersection(main_[j].index)
        for f in FIELDS:
            # a field missing in one run and present in the other is a disagreement, not a dropped item
            a, b = with_missing(main_[j].loc[ids, f]), with_missing(retest[j].loc[ids, f])
            rows.append({"judge": j, "field": f, "n": len(ids),
                         "agree": (a == b).mean(), "kappa": kappa(a, b)})
    if rows:
        rt = pd.DataFrame(rows)
        rt.round(3).to_csv(OUT / "test_retest.csv", index=False)
        lines += ["## Test-retest (k0 vs k1)\n",
                  rt.pivot(index="judge", columns="field", values="kappa").round(2).to_markdown(), "\n"]

    # 3. agreement with leave-one-out majority, overall and by writing family
    rows = []
    for f in FIELDS:
        tab = pd.DataFrame({j: main_[j][f] for j in judges}).reindex(meta.index)
        for j in judges:
            others = tab.drop(columns=[j]).apply(majority, axis=1)
            m = others.notna() & tab[j].notna()
            hit = (tab.loc[m, j].astype(str) == others[m])
            rec = {"field": f, "judge": j, "n": int(m.sum()), "agree_loo": hit.mean()}
            for fam, g in hit.groupby(meta.loc[m[m].index, "family"]):
                rec[f"agree_{fam}"] = g.mean()
            rows.append(rec)
    loo = pd.DataFrame(rows)
    loo.round(3).to_csv(OUT / "loo_majority.csv", index=False)
    lines += ["## Agreement with the majority of the other judges (by writing family)\n",
              loo.round(2).to_markdown(index=False), "\n"]

    # 4. derived label vs the old labels, and the "send all, return half" block
    tab = pd.DataFrame({j: main_[j]["derived_label"] for j in judges}).reindex(meta.index)
    meta["panel_label"] = tab.apply(majority, axis=1)
    old = []
    for col in ["old_glm_label", "old_ds_label"]:
        if col in meta:
            old.append({"old": col, "kappa_vs_panel": kappa(meta[col], meta["panel_label"]),
                        "agree": (meta[col].astype(str) == meta["panel_label"].astype(str))[meta["panel_label"].notna() & meta[col].notna()].mean()})
    if old:
        lines += ["## Derived label (panel majority) vs old labels\n", pd.DataFrame(old).round(2).to_markdown(index=False), "\n"]
    if {"glm", "deepseek"} <= set(judges) and {"old_glm_label", "old_ds_label"} <= set(meta.columns):
        lines += like_for_like(meta, tab)
    dist = pd.DataFrame({j: main_[j]["derived_label"].value_counts(normalize=True) for j in judges}).round(2)
    lines += ["## Derived-label distribution per judge\n", dist.to_markdown(), "\n"]
    meta[["panel_label"]].to_csv(DATA / "calibration_panel_label.csv")

    # 5. humans (optional)
    if args.human:
        key = pd.read_csv(DATA / "human_coding_key.csv")
        hum = pd.read_csv(args.human).merge(key, on="item_no")
        rows = []
        for f in ["send", "return", "conditionality", "noise"]:
            coders = sorted(hum["coder"].dropna().unique())
            wide = hum.pivot_table(index="myth_id", columns="coder", values=f, aggfunc="first")
            if len(coders) >= 2:
                rows.append({"field": f, "who": "human~human", "kappa": kappa(wide[coders[0]], wide[coders[1]])})
            hmaj = wide.apply(majority, axis=1)
            for j in judges:
                rows.append({"field": f, "who": f"{j}~human_majority",
                             "kappa": kappa(main_[j][f].reindex(hmaj.index), hmaj)})
        hk = pd.DataFrame(rows)
        hk.round(3).to_csv(OUT / "human_agreement.csv", index=False)
        lines += ["## Human agreement\n", hk.pivot(index="who", columns="field", values="kappa").round(2).to_markdown(), "\n"]

    (OUT / "reliability_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
