#!/usr/bin/env python3
"""Rerun the paper's moral analyses (Section 4.5, Figure 6, supplementary moral figures) with a
swapped moral-label source. September n = 10 corpus only (data/analysis/linguistic_n10_20261001).

    python3 analyses/moral_judge_v2/rerun_moral_analyses.py --labels old_glm [--check]
    python3 analyses/moral_judge_v2/rerun_moral_analyses.py --labels v2_glm
    python3 analyses/moral_judge_v2/rerun_moral_analyses.py --labels v2_qwen
    python3 analyses/moral_judge_v2/rerun_moral_analyses.py --labels v2_agree

Label sources
  old_glm   data/analysis/linguistic_n10_20261001/moral_labels_z-ai__glm-5.2.csv, column `label`
            (the labels the paper uses).
  v2_glm    data/analysis/moral_judge_v2_20261211/n10__glm__k0.csv, column `derived_label`
            (status == "ok" only).
  v2_qwen   ... n10__qwen__k0.csv, same columns. May be partial (budget stop).
  v2_agree  derived_label kept only where GLM and Qwen are both non-null and equal.

The one-sentence moral `summary` always comes from the old GLM file, for every label source. The
placebo and moral-uptake pair filters use `summary.notna()` and the cached summary embeddings, so
keeping the old summaries holds the pair set fixed. The moral_cos (summary-cosine) placebo numbers
therefore do NOT change with the label source and are not reported as new results.

What is reused and what is reimplemented
  * Regression and Figure 6: analyses/moral_carryover.py load()/decision_table() and
    analyses/plot_moral_send_return_simple.py main()/per_round(), with the label file swapped in
    (mc.load gets an absolute path) and outputs redirected. The regression formula is the one in
    docs/research/statistics_audit_20261123/section45/reproduce.py:regression() (identical to
    moral_carryover.carryover_models, fe=agent, all settings).
  * Label shares (supplementary fig:morals): moral_carryover.label_shares() and
    paper_figures_extra.pooled_shares()/supplement() with SHARES/OUTPUT redirected.
  * Moral placebo: analyses/moral_placebo.main() hard-codes the GLM label file and gates on the
    stored moral_uptake_children.csv (which a new label would fail), so its pair loop is copied here
    (place_pairs). Its statistics helpers (wil, boot_ci, summarise) are imported. With --labels
    old_glm --check the copied loop is verified against the audited child table.
  * Descriptive numbers (Gemini drift, population shares, cautious shares): the few lines from the
    audit's reproduce.py:descriptive(), verified with --check.
  --check (old_glm only) asserts every table equals the stored audit outputs in
  docs/research/statistics_audit_20261123/section45/ and docs/figures/linguistic_analysis_n10_20261001/.

Field-level versions (v2 sources only): the `send` field mapped all=5, most=4, half=2.5, part=1,
none=0 (not_stated/unclear -> missing), and the `return` field mapped to a share of the amount
received: more_than_half=0.67, half=0.5, about_sent=0.33 (returning what was sent under the x3
multiplier), less=0.17, none=0. Same regression design as the label model. Plus the placebo with the
send-field string as the "label", and the Gemini / population drift in send-field terms.

No API calls. Outputs: docs/research/moral_judge_v2_20261211/rerun/<labels>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

os.environ["LINGUISTIC_DATASET"] = "september_n10"  # must precede any analyses import (DATA binds at import)
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir() + "/moral_judge_v2_mpl")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analyses import linguistic_uptake as lu  # noqa: E402
from analyses import moral_carryover as mc  # noqa: E402
from analyses import moral_placebo as mp  # noqa: E402
from analyses import plot_moral_send_return_simple as plot  # noqa: E402
from analyses import paper_figures_extra as pfe  # noqa: E402

DATA = ROOT / "data/analysis/linguistic_n10_20261001"
V2 = ROOT / "data/analysis/moral_judge_v2_20261211"
AUDIT = ROOT / "docs/research/statistics_audit_20261123/section45"
OUTROOT = ROOT / "docs/research/moral_judge_v2_20261211/rerun"
OLD_LABELS = DATA / "moral_labels_z-ai__glm-5.2.csv"
KEY = ["run_id", "round", "agent"]
LABELS = ["be generous", "be fair", "be cautious"]
SEND_NUM = {"all": 5.0, "most": 4.0, "half": 2.5, "part": 1.0, "none": 0.0}
RETURN_NUM = {"more_than_half": 0.67, "half": 0.5, "about_sent": 0.33, "less": 0.17, "none": 0.0}
FORMULA = ("coop ~ C(own_label, Treatment('be fair')) + C(shown_label, Treatment('be fair'))"
           " + coop_lag_same_role + C(run_agent) + C(round)")
FIELD_FORMULA = "coop ~ own_f + shown_f + coop_lag_same_role + C(run_agent) + C(round)"


# ----------------------------------------------------------------------------- labels

FROM_CACHE: set[str] = set()  # judge keys read from the response cache instead of the final CSV


def read_v2_cache(model: str) -> pd.DataFrame:
    """Rebuild a (possibly partial) n10 v2 table from judge_fields.py's per-prompt response cache,
    for a run that has not written its CSV yet. Read-only: no client is created, no API call."""
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("judge_fields", Path(__file__).with_name("judge_fields.py"))
    jf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jf)
    cfg = jf.JUDGES[model]
    holder = SimpleNamespace(cfg=cfg, cache=jf.CACHE / cfg["model"].replace("/", "__"))
    frame = pd.read_csv(DATA / "myths.csv")
    frame = frame[frame["text"].astype(str).str.split().str.len() >= 20]  # as judge_fields.main
    rows = []
    for r in frame.itertuples(index=False):
        cp = jf.Judge.cache_path(holder, jf.render(str(r.text)), 0)
        f = jf.parse(json.loads(cp.read_text()).get("raw", "")) if cp.exists() else None
        rows.append({"myth_id": f"{r.run_id}|r{r.round}|{r.agent}", **{c: (f or {}).get(c) for c in [*jf.FIELDS, "unclear"]},
                     "derived_label": jf.derive_label(f) if f else None,
                     "status": "ok" if f else ("missing" if not cp.exists() else "unparsed")})
    return pd.DataFrame(rows)


def read_v2(model: str) -> pd.DataFrame:
    path = V2 / f"n10__{model}__k0.csv"
    if model in FROM_CACHE:
        v = read_v2_cache(model)
    elif not path.exists():
        raise SystemExit(f"missing {path} (pass --from-cache {model} to read the partial response cache)")
    else:
        v = pd.read_csv(path)
    parts = v["myth_id"].str.rsplit("|", n=2, expand=True)
    v["run_id"], v["round"], v["agent"] = parts[0], parts[1].str.lstrip("r").astype(int), parts[2]
    ok = v["status"] == "ok"
    v.loc[~ok, ["derived_label", "send", "return", "conditionality"]] = np.nan
    v = v.drop_duplicates(KEY, keep="last")
    return v[KEY + ["derived_label", "send", "return", "conditionality", "unclear", "status"]]


def label_table(source: str) -> tuple[pd.DataFrame, dict]:
    """KEY + label + summary (+ send/return fields for v2). Summary always from the old file."""
    old = pd.read_csv(OLD_LABELS)[KEY + ["label", "summary"]]
    info = {"source": source, "from_cache": sorted(FROM_CACHE)}
    if source == "old_glm":
        return old, info
    base = old[KEY + ["summary"]]
    if source in ("v2_glm", "v2_qwen"):
        v = read_v2(source.split("_")[1])
        info["file_rows"] = len(v)
        info["status_ok"] = int((v["status"] == "ok").sum())
        info["derived_label_nonnull"] = int(v["derived_label"].notna().sum())
        t = base.merge(v, on=KEY, how="left").rename(columns={"derived_label": "label"})
    elif source == "v2_agree":
        g, q = read_v2("glm"), read_v2("qwen")
        info["glm_rows"], info["qwen_rows"] = len(g), len(q)
        j = g.merge(q, on=KEY, how="inner", suffixes=("_g", "_q"))
        both = j["derived_label_g"].notna() & j["derived_label_q"].notna()
        info["both_labelled"] = int(both.sum())
        info["label_agreement"] = float((j.loc[both, "derived_label_g"] == j.loc[both, "derived_label_q"]).mean())
        from sklearn.metrics import cohen_kappa_score
        info["label_kappa"] = float(cohen_kappa_score(j.loc[both, "derived_label_g"], j.loc[both, "derived_label_q"]))
        sb = j["send_g"].notna() & j["send_q"].notna()
        info["send_field_agreement"] = float((j.loc[sb, "send_g"] == j.loc[sb, "send_q"]).mean())
        j["label"] = np.where(both & (j["derived_label_g"] == j["derived_label_q"]), j["derived_label_g"], np.nan)
        # field-level under v2_agree: keep a field only where both judges give the same value
        for f in ("send", "return", "conditionality"):
            j[f] = np.where(j[f + "_g"] == j[f + "_q"], j[f + "_g"], np.nan)
        t = base.merge(j[KEY + ["label", "send", "return", "conditionality"]], on=KEY, how="left")
    else:
        raise ValueError(source)
    t["label"] = t["label"].where(t["label"].isin(LABELS))
    return t, info


def coverage(myths: pd.DataFrame, info: dict) -> pd.DataFrame:
    myths = myths.assign(has_label=myths["label"].notna())
    info["myths"] = len(myths)
    info["labelled"] = int(myths["has_label"].sum())
    info["label_counts"] = myths["label"].value_counts().to_dict()
    cov = myths.groupby(["setting", "task_order"]).agg(n_myths=("has_label", "size"), labelled=("has_label", "sum"),
                                                       runs=("run_id", "nunique")).reset_index()
    full_runs = myths.groupby("run_id")["has_label"].mean()
    cov["runs_fully_labelled"] = [int((full_runs[myths[(myths.setting == s) & (myths.task_order == o)].run_id.unique()] > 0.97).sum())
                                  for s, o in zip(cov.setting, cov.task_order)]
    return cov


# ----------------------------------------------------------------------------- descriptive

def descriptive(myths: pd.DataFrame, dec: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """As reproduce.py:descriptive(), GLM rows only (the DeepSeek n5 rows are a different corpus)."""
    m = myths
    g = m[(m.family == "Gemini") & (m["size"] == 8) & (~m.mixed)]
    out = []
    for order, x in [("pooled", g), *g.groupby("task_order")]:
        for rnd, h in x[x["round"].isin([1, 10])].groupby("round"):
            v = h.groupby("run_id").label.apply(lambda s: (s == "be generous").mean())
            lab = h.label.notna()
            out.append(dict(order=order, round=rnd, n_myths=len(h), n_labelled=int(lab.sum()), n_runs=len(v),
                            generous=int((h.label == "be generous").sum()), share=(h.label == "be generous").mean(),
                            share_of_labelled=(h.label[lab] == "be generous").mean(), run_sd=v.std()))
    supp = []
    for rnd, h in m[(m["size"] == 8) & m["round"].isin([1, 10])].groupby("round"):
        for label in LABELS:
            supp.append(dict(test="population moral share", family="all", round=rnd, label=label, n=len(h),
                             count=int((h.label == label).sum()), share=float((h.label == label).mean()),
                             share_of_labelled=float((h.label[h.label.notna()] == label).mean())))
    for fam, h in m[m["size"] == 8].groupby("family"):
        supp.append(dict(test="population-only cautious share", family=fam, round="all", label="be cautious", n=len(h),
                         count=int((h.label == "be cautious").sum()), share=float((h.label == "be cautious").mean()),
                         share_of_labelled=float((h.label[h.label.notna()] == "be cautious").mean())))
    return pd.DataFrame(out), pd.DataFrame(supp)


# ----------------------------------------------------------------------------- placebo

def place_pairs(myths: pd.DataFrame, labs: np.ndarray) -> pd.DataFrame:
    """Copy of the pair loop in analyses/moral_placebo.py:main(), with the label array passed in."""
    emb = np.load(DATA / "embeddings_moral_summary_mpnet.npy")
    assert emb.shape[0] == len(myths), (emb.shape, len(myths))
    has = myths["summary"].notna().to_numpy()
    idx = {k: i for i, k in enumerate(zip(myths["run_id"], myths["round"], myths["agent"]))}

    def islab(j):
        return isinstance(labs[j], str)

    rows = []
    for i, js in lu.null_candidates(myths).items():
        p, nulls = js[0], [j for j in js[1:] if has[j]]
        if not (has[i] and has[p]) or not nulls:
            continue
        r = myths.loc[i]
        lab_i, lab_p = labs[i], labs[p]
        rec = {"run_id": r.run_id, "setting": r.setting, "family": r.family, "agent": r.agent,
               "parent_family": myths.at[p, "family"], "round": r["round"], "task_order": r.task_order,
               "author": myths.at[p, "agent"], "exposed_round": myths.at[p, "round"],
               "same_label_shown": float(lab_i == lab_p) if isinstance(lab_i, str) and isinstance(lab_p, str) else np.nan,
               "same_label_unseen": np.nanmean([float(lab_i == labs[j]) for j in nulls if islab(j)]) if isinstance(lab_i, str) else np.nan}
        f = idx.get((myths.at[p, "run_id"], myths.at[p, "round"] + 1, myths.at[p, "agent"]))
        rec["placebo_exists"] = f is not None and has[f] and islab(f)
        rec["same_label_placebo"] = float(lab_i == labs[f]) if rec["placebo_exists"] and isinstance(lab_i, str) else np.nan
        nxt = [idx.get((myths.at[j, "run_id"], myths.at[j, "round"] + 1, myths.at[j, "agent"])) for j in nulls]
        nxt = [k for k in nxt if k is not None and has[k] and islab(k)]
        rec["n_unseen_next"] = len(nxt)
        rec["same_label_unseen_next"] = np.mean([float(lab_i == labs[k]) for k in nxt]) if nxt and isinstance(lab_i, str) else np.nan
        rows.append(rec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nanmean of all-NaN when the reader has a label but no unseen does
        U = pd.DataFrame(rows)
    U["exposure"] = np.where(U["family"] == U["parent_family"], "same family", "other family")
    U["same_label_excess"] = U["same_label_shown"] - U["same_label_unseen"]
    return U


def placebo(U: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paper = U[(U.setting == mp.MAIN_SETTING) & (U.task_order == mp.MAIN_ORDER)]
    rows = []
    for exp, g in paper.groupby("exposure"):
        v = g.groupby("run_id")["same_label_excess"].mean().dropna()
        p, pos, neg = mp.wil(v)
        rows.append({"exposure": exp, "n_runs": len(v), "n_pairs": int(g["same_label_excess"].notna().sum()),
                     "shown_minus_unseen": v.mean(), "p": p, "runs_pos": pos, "runs_neg": neg})
    R = U.dropna(subset=["same_label_shown", "same_label_unseen", "same_label_placebo", "same_label_unseen_next"])
    main_tab = mp.summarise(R[(R.setting == mp.MAIN_SETTING) & (R.task_order == mp.MAIN_ORDER)], ["exposure"])
    allt = mp.summarise(R, ["setting", "exposure", "task_order"])
    return pd.DataFrame(rows), main_tab, allt


# ----------------------------------------------------------------------------- regressions

def _objectify(sub: pd.DataFrame) -> pd.DataFrame:
    for c in sub.select_dtypes(include=["str", "string"]).columns:
        sub[c] = sub[c].astype(object)  # patsy cannot read pandas-3 string columns (see audit REPORT)
    return sub


def fit_absorbed(sub: pd.DataFrame, formula: str):
    """Same OLS fit with the agent dummies removed by demeaning (Frisch-Waugh-Lovell): identical
    coefficients, and clustered SEs rescaled to the full model's parameter count."""
    import statsmodels.api as sm
    from patsy import dmatrices
    if "+ C(run_agent)" not in formula:
        print("  fit skipped: no agent effects to absorb")
        return None
    y, x = dmatrices(formula.replace("+ C(run_agent)", ""), sub, return_type="dataframe")
    x = x.drop(columns="Intercept")
    key = sub["run_agent"].to_numpy()
    y, x = y - y.groupby(key).transform("mean"), x - x.groupby(key).transform("mean")
    x = x.loc[:, x.abs().max() > 1e-9]
    k = np.linalg.matrix_rank(x.to_numpy())
    if k < x.shape[1]:
        print("  fit skipped: collinear after absorbing agents")
        return None
    n, k_full = len(x), k + sub["run_agent"].nunique()
    f = sm.OLS(y.iloc[:, 0], x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.run_id)[0]})
    from types import SimpleNamespace
    from scipy import stats
    bse = f.bse * np.sqrt((n - k) / (n - k_full))
    z = stats.norm.ppf(0.975)
    ci = pd.DataFrame({0: f.params - z * bse, 1: f.params + z * bse})
    return SimpleNamespace(params=f.params, bse=bse, conf_int=lambda: ci,
                           pvalues=pd.Series(2 * stats.norm.sf(np.abs(f.params / bse)), index=f.params.index))


def fit(sub: pd.DataFrame, formula: str, keep) -> list[dict]:
    import statsmodels.formula.api as smf
    if sub["run_id"].nunique() < 8:
        return []  # too few runs (e.g. a partial label file)
    sub = _objectify(sub.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = smf.ols(formula, sub).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.run_id)[0]})
        except np.linalg.LinAlgError as err:  # SVD of the wide agent-dummy matrix can fail to converge
            print(f"SVD failed ({err}), absorbing agent effects instead: {formula[:60]}... n={len(sub)}")
            f = fit_absorbed(sub, formula)
            if f is None:
                return []
    rows = []
    for term in f.params.index:
        if not keep(term):
            continue
        ci = f.conf_int().loc[term]
        rows.append(dict(term=term, coef=f.params[term], se=f.bse[term], ci_low=ci.iloc[0], ci_high=ci.iloc[1],
                         p=f.pvalues[term], n_rows=len(sub), n_runs=sub.run_id.nunique(), n_agents=sub.run_agent.nunique()))
    return rows


def label_regression(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role in ["investor", "trustee"]:
        cols = ["coop", "own_label", "shown_label", "coop_lag_same_role", "run_id", "run_agent", "round", "partner_family"]
        sub = d[d.role == role][cols].dropna()
        for r in fit(sub, FORMULA, lambda t: "label" in t or t == "coop_lag_same_role"):
            rows.append({"role": role, **r})
    return pd.DataFrame(rows)


def field_regression(myths: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    """coop ~ own myth's field value + shown myth's field value + own lag + agent FE + round FE.
    Investors: send field (dollars, 0-5). Trustees: return field (share of amount received)."""
    rows = []
    for role, field, mapping in [("investor", "send", SEND_NUM), ("trustee", "return", RETURN_NUM),
                                 ("trustee", "send", SEND_NUM)]:
        d = mc.decision_table(myths.assign(label=myths[field].map(mapping)), dec)
        d["run_agent"] = d.run_id + "|" + d.agent
        d = d.rename(columns={"own_label": "own_f", "shown_label": "shown_f"})
        cols = ["coop", "own_f", "shown_f", "coop_lag_same_role", "run_id", "run_agent", "round"]
        sub = d[d.role == role][cols].dropna()
        sub[["own_f", "shown_f"]] = sub[["own_f", "shown_f"]].astype(float)
        for spec, formula in [("agent FE + own lag", FIELD_FORMULA),
                              ("pooled, round FE only", "coop ~ own_f + shown_f + C(round)")]:
            for r in fit(sub, formula, lambda t: t in ("own_f", "shown_f", "coop_lag_same_role")):
                rows.append({"role": role, "field": field, "spec": spec, **r})
        # shown-only, 8-agent myth->game investors whose shown author is not the current partner (cleanest)
        if role == "investor":
            dd = d[(d.role == role) & (d["size"] == 8) & (d.task_order == "myth_game") & (d.shown_author != d.partner)]
            sub = dd[cols].dropna()
            sub[["own_f", "shown_f"]] = sub[["own_f", "shown_f"]].astype(float)
            for r in fit(sub, FIELD_FORMULA, lambda t: t in ("own_f", "shown_f")):
                rows.append({"role": role, "field": field, "spec": "8-agent myth->game, shown author != partner", **r})
    return pd.DataFrame(rows)


def field_descriptive(myths: pd.DataFrame) -> pd.DataFrame:
    out = []
    m = myths.assign(send_num=myths["send"].map(SEND_NUM))
    for name, g in [("Gemini all-Gemini populations", m[(m.family == "Gemini") & (m["size"] == 8) & (~m.mixed)]),
                    ("all 8-agent populations", m[m["size"] == 8])]:
        for rnd, h in g[g["round"].isin([1, 10])].groupby("round"):
            out.append(dict(group=name, round=rnd, n=len(h), share_send_all=float((h["send"] == "all").mean()),
                            share_send_all_or_most=float(h["send"].isin(["all", "most"]).mean()),
                            mean_send_num=float(h.send_num.mean()), n_send_stated=int(h.send_num.notna().sum())))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- figures

def figure6(label_csv: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run plot_moral_send_return_simple.main() with the label file and output folder swapped.
    The heavy carryover_models refit inside it is stubbed; the paper's regression is fitted above."""
    orig_load, orig_models, orig_setup = mc.load, mc.carryover_models, dict(plot.SETUP)
    cols = ["fe", "setting", "model", "predictor", "role", "level", "coef", "ci_low", "ci_high", "p", "n_decisions", "n_runs"]
    try:
        mc.load = lambda _f: orig_load(str(label_csv))
        mc.carryover_models = lambda d: pd.DataFrame(columns=cols)
        _, fam, models, ymin = orig_setup["september_n10"]
        plot.SETUP["september_n10"] = (out, fam, models, ymin)
        plot.main()
    finally:
        mc.load, mc.carryover_models = orig_load, orig_models
        plot.SETUP.clear(); plot.SETUP.update(orig_setup)
    (out / "carryover_test_shown_label.csv").unlink(missing_ok=True)  # stub output, not a result
    table = pd.read_csv(out / "send_return_by_shown_moral.csv")
    return table


def figure6_overall(d: pd.DataFrame) -> pd.DataFrame:
    plotted = d[d.family != "Gemini"].dropna(subset=["shown_label", "coop"])
    return plotted.groupby(["role", "shown_label"]).coop.agg(["mean", "std", "count"]).reset_index()


def label_share_figure(myths: pd.DataFrame, out: Path) -> pd.DataFrame:
    shares = mc.label_shares(myths)
    shares.to_csv(out / "moral_label_shares.csv", index=False)
    orig_shares, orig_out = pfe.SHARES, pfe.OUTPUT
    try:
        pfe.SHARES, pfe.OUTPUT = out / "moral_label_shares.csv", out
        pfe.supplement(pfe.pooled_shares())
    finally:
        pfe.SHARES, pfe.OUTPUT = orig_shares, orig_out
    return shares


# ----------------------------------------------------------------------------- check

def check_old(res: dict) -> list[str]:
    msgs = []

    def same(a: pd.DataFrame, b: pd.DataFrame, name: str, cols: list[str]):
        a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        assert len(a) == len(b), (name, len(a), len(b))
        for c in cols:
            if a[c].dtype.kind in "fi":
                assert np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True, rtol=1e-9, atol=1e-12), (name, c)
            else:
                assert (a[c].astype(str) == b[c].astype(str)).all(), (name, c)
        msgs.append(f"PASS {name}: {len(a)} rows, columns {cols}")

    stored = pd.read_csv(AUDIT / "moral_placebo/moral_placebo_children.csv")
    U = res["children"]
    same(U, stored, "placebo child table vs audit",
         ["run_id", "agent", "round", "same_label_shown", "same_label_unseen", "same_label_placebo", "same_label_unseen_next"])
    pr = pd.read_csv(AUDIT / "moral_placebo/paper_rows_8agent_mixed_myth_game.csv")
    same(res["paper_rows"], pr, "paper rows 2.7/1.6 pp", ["exposure", "n_runs", "shown_minus_unseen", "p", "runs_pos", "runs_neg"])
    mt = pd.read_csv(AUDIT / "moral_placebo/placebo_main_8agent_mixed_myth_game.csv")
    same(res["placebo_main"], mt, "placebo main table", list(mt.columns))
    reg = pd.read_csv(AUDIT / "moral_regression.csv")
    reg = reg[reg.dataset == "september_n10"]
    same(res["regression"], reg, "label regression (send/return)", ["role", "term", "coef", "se", "ci_low", "ci_high", "p", "n_rows", "n_runs", "n_agents"])
    f6 = pd.read_csv(AUDIT / "figure6_september_n10.csv")
    same(res["figure6"], f6, "Figure 6 per-round table", list(f6.columns))
    f6o = pd.read_csv(AUDIT / "figure6_overall_september_n10.csv")
    same(res["figure6_overall"], f6o, "Figure 6 overall means", list(f6o.columns))
    gm = pd.read_csv(AUDIT / "gemini_morals.csv")
    gm = gm[gm.judge == "glm"]
    same(res["gemini"], gm, "Gemini generous drift", ["order", "round", "n_myths", "n_runs", "generous", "share", "run_sd"])
    sd = pd.read_csv(AUDIT / "supplement_descriptive.csv")
    sd = sd[sd.test != "all-corpus cautious share"]
    same(res["supp"], sd, "supplement shares", ["test", "family", "label", "n", "count", "share"])
    ls = pd.read_csv(ROOT / "docs/figures/linguistic_analysis_n10_20261001/moral_label_shares.csv")
    same(res["shares"], ls, "label shares (fig:morals input)", list(ls.columns))
    return msgs


# ----------------------------------------------------------------------------- main

def summarize() -> pd.DataFrame:
    """One row per paper number, one column per rerun folder present under OUTROOT."""
    def rd(path: Path) -> pd.DataFrame:
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=["exposure"])

    def val(folder: Path) -> dict:
        r = {}
        pr = rd(folder / "paper_rows.csv").set_index("exposure")
        if "n_runs" not in pr:
            pr["n_runs"] = 0
        pm = rd(folder / "placebo_main.csv")
        pm = pm.set_index("exposure") if len(pm) else None
        reg = rd(folder / "regression.csv")
        gm = rd(folder / "gemini.csv")
        sp = rd(folder / "supp.csv")
        f6 = rd(folder / "figure6_overall.csv")
        pbr = rd(folder / "pop_by_round.csv")
        info = json.loads((folder / "info.json").read_text())
        fmt = lambda c, lo, hi, p: f"{c:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.2f}"
        r["labelled myths (of 16,800)"] = f"{info['labelled']:,}"
        for exp, name in [("same family", "within"), ("other family", "across")]:
            if exp in pr.index and pr.at[exp, "n_runs"] > 0:
                x = pr.loc[exp]
                r[f"4.5 shown-unseen same-label, {name} family (pp)"] = f"{100*x.shown_minus_unseen:+.1f} p={x.p:.3f} ({int(x.n_runs)} runs)"
            if pm is not None and exp in pm.index:
                x = pm.loc[exp]
                r[f"4.5 shown-placebo, {name} family (pp)"] = (f"{100*x.shown_minus_placebo:+.1f} [{100*x.shown_minus_placebo_ci_lo:+.1f}, "
                                                               f"{100*x.shown_minus_placebo_ci_hi:+.1f}] p={x.shown_minus_placebo_p:.2f}")
        for role in ["investor", "trustee"]:
            for who in ["shown", "own"]:
                for lev in ["be generous", "be cautious"]:
                    t = reg[(reg.role == role) & (reg.term == f"C({who}_label, Treatment('be fair'))[T.{lev}]")]
                    if len(t):
                        t = t.iloc[0]
                        r[f"regression {role} {who} {lev.split()[1]} vs fair"] = fmt(t.coef, t.ci_low, t.ci_high, t.p) + f" n={int(t.n_rows)}"
        for role in ["investor", "trustee"]:
            g = f6[f6.role == role].set_index("shown_label")["mean"]
            r[f"Fig 6 raw mean after gen/fair/caut ({role})"] = " / ".join(f"{g.get(l, np.nan):.3f}" for l in LABELS)
        g = gm[gm.order == "pooled"].set_index("round")
        r["Gemini all-Gemini pops generous share r1->r10 (of labelled)"] = f"{g.at[1, 'share_of_labelled']:.2f} -> {g.at[10, 'share_of_labelled']:.2f}"
        for o in ["game_myth", "myth_game"]:
            g = gm[gm.order == o].set_index("round")
            r[f"  same, {o}"] = f"{g.at[1, 'share_of_labelled']:.2f} -> {g.at[10, 'share_of_labelled']:.2f}"
        ps = sp[sp.test == "population moral share"]
        for lab in LABELS:
            a = ps[(ps.label == lab) & (ps["round"].astype(str) == "1")].share_of_labelled.iloc[0]
            b = ps[(ps.label == lab) & (ps["round"].astype(str) == "10")].share_of_labelled.iloc[0]
            r[f"supp: population {lab} share r1->r10"] = f"{a:.2f} -> {b:.2f}"
        r["supp: population cautious range over rounds"] = f"{pbr['be cautious'].min():.2f}-{pbr['be cautious'].max():.2f}"
        cs = sp[sp.test == "population-only cautious share"].set_index("family").share_of_labelled
        r["supp: cautious share GPT / Sonnet / Gemini (populations)"] = " / ".join(f"{100*cs.get(f, np.nan):.1f}%" for f in ["GPT", "Sonnet", "Gemini"])
        if (folder / "field_regression.csv").exists():
            fr = rd(folder / "field_regression.csv")
            for (role, field, spec), lab in [(("investor", "send", "agent FE + own lag"), "FIELD investor send/5 per $1 of myth `send`"),
                                             (("investor", "send", "pooled, round FE only"), "FIELD investor, pooled (no agent FE)"),
                                             (("investor", "send", "8-agent myth->game, shown author != partner"), "FIELD investor, 8-agent m->g, author != partner"),
                                             (("trustee", "return", "agent FE + own lag"), "FIELD trustee return share per unit of myth `return`")]:
                for term in ["shown_f", "own_f"]:
                    t = fr[(fr.role == role) & (fr.field == field) & (fr.spec == spec) & (fr.term == term)]
                    if len(t):
                        t = t.iloc[0]
                        r[f"{lab}: {term.split('_')[0]}"] = fmt(t.coef, t.ci_low, t.ci_high, t.p) + f" n={int(t.n_rows)}"
            fp = rd(folder / "field_placebo_paper_rows.csv").set_index("exposure")
            fm = rd(folder / "field_placebo_main.csv")
            fm = fm.set_index("exposure") if len(fm) else None
            for exp, name in [("same family", "within"), ("other family", "across")]:
                if exp in fp.index and fp.at[exp, "n_runs"] > 0:
                    x = fp.loc[exp]
                    r[f"FIELD send-match shown-unseen, {name} (pp)"] = f"{100*x.shown_minus_unseen:+.1f} p={x.p:.3f}"
                if fm is not None and exp in fm.index:
                    x = fm.loc[exp]
                    r[f"FIELD send-match shown-placebo, {name} (pp)"] = (f"{100*x.shown_minus_placebo:+.1f} [{100*x.shown_minus_placebo_ci_lo:+.1f}, "
                                                                        f"{100*x.shown_minus_placebo_ci_hi:+.1f}] p={x.shown_minus_placebo_p:.2f}")
            fd = rd(folder / "field_descriptive.csv")
            g = fd[fd.group == "Gemini all-Gemini populations"].set_index("round")
            r["FIELD Gemini all-Gemini pops: share of myths saying send all, r1->r10"] = f"{g.at[1, 'share_send_all']:.2f} -> {g.at[10, 'share_send_all']:.2f}"
        return r

    cols = {}
    for name in ["old_glm", "v2_glm", "v2_qwen", "v2_qwen_partial", "v2_agree", "v2_agree_partial"]:
        if (OUTROOT / name / "info.json").exists():
            cols[name] = val(OUTROOT / name)
    tab = pd.DataFrame(cols)
    tab.index.name = "quantity"
    tab.to_csv(OUTROOT / "claims_table.csv")
    print(tab.to_markdown())
    return tab


def main() -> None:
    if "--summarize" in sys.argv:
        summarize()
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, choices=["old_glm", "v2_glm", "v2_qwen", "v2_agree"])
    ap.add_argument("--check", action="store_true", help="old_glm only: assert equality with the audited outputs")
    ap.add_argument("--from-cache", action="append", default=[], choices=["glm", "qwen"],
                    help="read this judge's n10 labels from the response cache (partial run, no CSV yet)")
    ap.add_argument("--suffix", default="", help="output folder suffix, e.g. _partial")
    args = ap.parse_args()
    FROM_CACHE.update(args.from_cache)
    out = OUTROOT / (args.labels + args.suffix)
    out.mkdir(parents=True, exist_ok=True)

    table, info = label_table(args.labels)
    with tempfile.TemporaryDirectory() as tmp:
        label_csv = Path(tmp) / "labels.csv"
        table.to_csv(label_csv, index=False)
        myths, dec = mc.load(str(label_csv))  # absolute path: DATA / abs == abs
        assert len(myths) == 16800, len(myths)
        fields = [c for c in ("send", "return", "conditionality") if c in table.columns]
        if fields:
            myths = myths.merge(table[KEY + fields], on=KEY, how="left")
        cov = coverage(myths, info)
        cov.to_csv(out / "coverage.csv", index=False)
        print(json.dumps(info, indent=1, default=str))

        res = {}
        res["gemini"], res["supp"] = descriptive(myths, dec)
        pop = myths[(myths["size"] == 8) & myths.label.notna()]
        res["pop_by_round"] = (pd.crosstab(pop["round"], pop["label"], normalize="index")
                               .reindex(columns=LABELS, fill_value=0).reset_index())
        res["shares"] = label_share_figure(myths, out)

        U = place_pairs(myths, myths["label"].to_numpy(dtype=object))
        res["children"] = U
        res["paper_rows"], res["placebo_main"], allt = placebo(U)
        allt.to_csv(out / "placebo_by_setting_task_order.csv", index=False)

        d = mc.decision_table(myths, dec)
        d["run_agent"] = d.run_id + "|" + d.agent
        res["regression"] = label_regression(d)
        # generous vs cautious (v2 makes "be fair" a small reference level; this is the large contrast)
        gc = []
        for role in ["investor", "trustee"]:
            sub = d[d.role == role][["coop", "own_label", "shown_label", "coop_lag_same_role", "run_id", "run_agent", "round"]].dropna()
            for x in fit(sub, FORMULA.replace("'be fair'", "'be cautious'"), lambda t: "generous" in t):
                gc.append({"role": role, **x})
        pd.DataFrame(gc).to_csv(out / "regression_generous_vs_cautious.csv", index=False)
        res["figure6"] = figure6(label_csv, out)
        res["figure6_overall"] = figure6_overall(d)

        if "send" in myths:
            fr = field_regression(myths, dec)
            fr.to_csv(out / "field_regression.csv", index=False)
            field_descriptive(myths).to_csv(out / "field_descriptive.csv", index=False)
            Uf = place_pairs(myths, myths["send"].where(myths["send"].isin(list(SEND_NUM))).to_numpy(dtype=object))
            fpr, fmain, _ = placebo(Uf)
            fpr.to_csv(out / "field_placebo_paper_rows.csv", index=False)
            fmain.to_csv(out / "field_placebo_main.csv", index=False)

    for name in ["gemini", "supp", "pop_by_round", "paper_rows", "placebo_main", "regression", "figure6_overall"]:
        res[name].to_csv(out / f"{name}.csv", index=False)
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str))

    pd.set_option("display.width", 220)
    print(res["paper_rows"].round(4).to_string(index=False))
    print(res["placebo_main"].reindex(columns=["exposure", "n_runs", "shown_minus_placebo", "shown_minus_placebo_ci_lo",
                                               "shown_minus_placebo_ci_hi", "shown_minus_placebo_p"]).round(4).to_string(index=False))
    print(res["regression"].round(4).to_string(index=False))
    print(res["gemini"].round(4).to_string(index=False))
    print(res["supp"].round(4).to_string(index=False))
    if (out / "field_regression.csv").exists():
        print(pd.read_csv(out / "field_regression.csv").round(4).to_string(index=False))
        print(pd.read_csv(out / "field_placebo_paper_rows.csv").round(4).to_string(index=False))
        print(pd.read_csv(out / "field_descriptive.csv").round(4).to_string(index=False))

    if args.check:
        if args.labels != "old_glm":
            raise SystemExit("--check only applies to --labels old_glm")
        msgs = check_old(res)
        (out / "check_vs_audit.txt").write_text("\n".join(msgs) + "\n")
        print("\n".join(msgs))


if __name__ == "__main__":
    main()
