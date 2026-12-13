#!/usr/bin/env python3
"""Does the moral of the myth an agent reads predict its next send or return? Frozen-myth ablation.

In the frozen-myth ablation (docs/research/frozen_myth_ablation_20261211/) each agent writes
one myth, in round 1. From round 2 on, its myth step shows the FIRST myth of its partner in
the previous round, and its own first myth again as its answer. So:

  - dyads: the partner never changes, so an agent reads the same myth in every round. Only
    agents in different runs can be compared (between-run).
  - 8-agent populations: the partner changes, so the myth an agent reads changes from round
    to round. The same agent can be compared with itself (within-player).

Timing (checked in the run JSONs, myth_exposures): no myth is shown in round 1.
myth->game: the round-r myth step comes before the round-r decision.
game->myth: the round-r myth step comes after the round-r decision, so it bears on round r+1.

Steps
  build    one row per founding myth (frozen_myths.csv, the judge's input) and one row per
           decision with the myth read before it (frozen_decisions.csv)
  analyze  label the decisions with the judge's fields (run judge_fields.py on frozen_myths.csv
           first) and write the tables in docs/research/frozen_myth_ablation_20261211/moral/

No model calls here. Judge calls: analyses/moral_judge_v2/judge_fields.py --input
data/analysis/moral_judge_v2_20261211/frozen_myths.csv --model glm --model qwen

  python3 analyses/moral_judge_v2/frozen_myth_moral_play.py build
  python3 analyses/moral_judge_v2/frozen_myth_moral_play.py analyze
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from judge_fields import derive_label  # noqa: E402  (the fixed field -> label rule)

RUNS = ROOT / "data/json/noise_experiments/frozen_myth_ablation_20261211"
DATA = ROOT / "data/analysis/moral_judge_v2_20261211"
OUT = ROOT / "docs/research/frozen_myth_ablation_20261211/moral"
FAMILY = {"claude-sonnet-4.5": "Sonnet", "gpt-5-nano": "GPT", "gemini-3.7-flash": "Gemini"}
# the judge's 'send' and 'return' fields as numbers: dollars of 5, share of the tripled amount
SEND_NUM = {"all": 5.0, "most": 4.0, "half": 2.5, "part": 1.0, "none": 0.0}
RETURN_NUM = {"more_than_half": 0.6, "half": 0.5, "about_sent": 1 / 3, "less": 0.15, "none": 0.0}
N_BOOT = 2000


def family_of(model: str) -> str:
    return next(f for k, f in FAMILY.items() if k in model)


def condition_of(path: str) -> tuple[str, str, str]:
    """(kind, order, composition) from the set name, e.g. frozen_pop_myth_game_gpt4_sonnet4_n5."""
    s = next(p for p in Path(path).parts if p.startswith("frozen_") and p.endswith(("_n3", "_n5")))
    kind = "dyad" if s.startswith("frozen_dyad") else "population"
    order = "myth_game" if "_myth_game_" in s else "game_myth"
    comp = s.split(f"_{order}_")[1].rsplit("_n", 1)[0]
    return kind, order, comp


def build() -> None:
    receipt = json.loads((RUNS / "completion_receipt.json").read_text())
    myths, rows = [], []
    for fin in receipt["finals"]:
        path = ROOT / fin["path"]
        run = json.loads(path.read_text())
        assert run["run_metadata"]["myth_freeze_after_first"], path
        run_id = path.stem
        kind, order, comp_raw = condition_of(fin["path"])
        rm = run["run_metadata"]
        models = rm.get("agent_models") or {a: rm["model"] for a in run["conversation_history"][0]["myths"]}
        fam = {a: family_of(m if isinstance(m, str) else m.get("model", "")) for a, m in models.items()}
        comp = " + ".join(f"{n} {f}" for f, n in sorted(pd.Series(fam).value_counts().items()))
        hist = run["conversation_history"]
        first = hist[0]["myths"]
        for a, text in first.items():
            myths.append(dict(myth_id=f"{run_id}|r1|{a}", run_id=run_id, agent=a, family=fam[a], kind=kind,
                              order=order, composition=comp, text=text))
        # the shown text must be the author's first myth in every later round (frozen)
        for e in hist[1:]:
            for a, text in e["myths"].items():
                assert text == first[a], (run_id, e["round"], a)
        exposure = {}  # (round, reader) -> author whose first myth the reader saw in that round's myth step
        for e in hist:
            for reader, x in (e.get("myth_exposures") or {}).items():
                exposure[(e["round"], reader)] = x["presented_author_id"]
        for i, e in enumerate(hist):
            r = e["round"]
            seen_round = r if order == "myth_game" else r - 1
            for d in e["dyads"]:
                inv, tru = d["investor"], d["trustee"]
                sent = float(e["action_validation"][d["dyad_id"]]["sent"]["raw"])
                ret = e["action_validation"][d["dyad_id"]]["returned"]
                share = float(ret["raw"]) / ret["max"] if ret["max"] > 0 else np.nan
                for agent, role, partner in ((inv, "investor", tru), (tru, "trustee", inv)):
                    # what this agent saw its previous-round partner do to it (communicated, after noise)
                    prev = None
                    if i > 0:
                        pd_ = next(x for x in hist[i - 1]["dyads"] if agent in x["agents"])
                        prev = (pd_["returned_communicated"] / pd_["received"] if pd_["investor"] == agent and pd_["received"]
                                else (pd_["sent_communicated"] / 5 if pd_["trustee"] == agent else np.nan))
                    rows.append(dict(run_id=run_id, kind=kind, order=order, composition=comp, round=r, agent=agent,
                                     family=fam[agent], role=role, partner=partner, partner_family=fam[partner],
                                     sent=sent if role == "investor" else np.nan,
                                     return_share=share if role == "trustee" else np.nan,
                                     shown_author=exposure.get((seen_round, agent)),
                                     prev_partner_coop=prev))
    myths, dec = pd.DataFrame(myths), pd.DataFrame(rows)
    dec["shown_family"] = [None if a is None else
                           myths.set_index(["run_id", "agent"]).family.get((rid, a)) for rid, a in zip(dec.run_id, dec.shown_author)]
    DATA.mkdir(parents=True, exist_ok=True)
    myths.to_csv(DATA / "frozen_myths.csv", index=False)
    dec.to_csv(DATA / "frozen_decisions.csv", index=False)
    print(f"{len(myths)} founding myths from {myths.run_id.nunique()} runs; {len(dec)} decisions, "
          f"{dec.shown_author.notna().sum()} after a shown myth")
    print(myths.groupby(["kind", "composition", "order"]).run_id.nunique().to_string())


# ----------------------------------------------------------------------------- analysis

def boot_ci(df: pd.DataFrame, stat, rng, n_boot: int = 400) -> tuple[float, float, float]:
    """Point estimate and 95% interval, redrawing whole runs (slow, generic: used for the slopes)."""
    groups = [g for _, g in df.groupby("run_id")]
    est = stat(df)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        v = stat(pd.concat([groups[k].assign(run_id=f"{k}#{i}") for i, k in enumerate(pick)]))
        if np.isfinite(v):
            draws.append(v)
    lo, hi = np.percentile(draws, [2.5, 97.5]) if len(draws) > 50 else (np.nan, np.nan)
    return est, lo, hi


def boot_gap_raw(d: pd.DataFrame, y: str, rng) -> tuple[float, float, float]:
    """Generous minus cautious, all decisions; runs redrawn (fast version of boot_ci + gap_raw)."""
    g = d.assign(gen=(d.shown_label == "be generous"), cau=(d.shown_label == "be cautious"))
    per = pd.DataFrame({"sg": (g[y] * g.gen).groupby(g.run_id).sum(), "ng": g.gen.groupby(g.run_id).sum(),
                        "sc": (g[y] * g.cau).groupby(g.run_id).sum(), "nc": g.cau.groupby(g.run_id).sum()})
    est = per.sg.sum() / per.ng.sum() - per.sc.sum() / per.nc.sum()
    idx = rng.integers(0, len(per), (N_BOOT, len(per)))
    a, b, c, e = (per[k].to_numpy()[idx].sum(1) for k in ("sg", "ng", "sc", "nc"))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = a / b - c / e
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return est, lo, hi


def boot_gap_within(d: pd.DataFrame, y: str, rng) -> tuple[float, float, float]:
    """Same-player generous minus cautious, averaged over players; runs redrawn."""
    p = d.pivot_table(index=["run_id", "agent"], columns="shown_label", values=y)
    if not {"be generous", "be cautious"} <= set(p.columns):
        return np.nan, np.nan, np.nan
    gap = (p["be generous"] - p["be cautious"]).dropna()
    if len(gap) < 5:
        return np.nan, np.nan, np.nan
    per = gap.groupby(level="run_id").agg(["sum", "size"])
    idx = rng.integers(0, len(per), (N_BOOT, len(per)))
    v = per["sum"].to_numpy()[idx].sum(1) / per["size"].to_numpy()[idx].sum(1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return gap.mean(), lo, hi


def gap_raw(d: pd.DataFrame, y: str) -> float:
    """Mean outcome after a generous myth minus after a cautious one (all decisions)."""
    a = d.loc[d.shown_label == "be generous", y].mean()
    b = d.loc[d.shown_label == "be cautious", y].mean()
    return a - b


def gap_within(d: pd.DataFrame, y: str) -> float:
    """Same player: average over players of (mean after generous - mean after cautious)."""
    p = d.pivot_table(index=["run_id", "agent"], columns="shown_label", values=y)
    if not {"be generous", "be cautious"} <= set(p.columns):
        return np.nan
    g = (p["be generous"] - p["be cautious"]).dropna()
    return g.mean() if len(g) else np.nan


def slope_within(d: pd.DataFrame, y: str, x: str, controls=("prev_partner_coop",)) -> float:
    """OLS slope of y on x after removing each player's mean and each round's mean, with controls."""
    cols = [y, x, *controls]
    d = d.dropna(subset=cols)
    if len(d) < 10 or d[x].std() == 0:
        return np.nan
    z = d[cols].astype(float)
    for _ in range(20):  # alternate until both player and round means are removed
        for key in (["run_id", "agent"], ["round"]):
            z = z - z.groupby([d[k] for k in key]).transform("mean")
    X = np.column_stack([z[x], *[z[c] for c in controls]])
    beta = np.linalg.lstsq(X, z[y].to_numpy(), rcond=None)[0]
    return beta[0]


def slope_between(d: pd.DataFrame, y: str, x: str) -> float:
    """Slope of a player's mean outcome on the (constant) number in the myth it reads, within condition."""
    p = d.dropna(subset=[y, x]).groupby(["run_id", "agent", "condition"])[[y, x]].mean().reset_index()
    if len(p) < 6 or p[x].std() == 0:
        return np.nan
    z = p[[y, x]] - p.groupby("condition")[[y, x]].transform("mean")
    return float((z[x] * z[y]).sum() / (z[x] ** 2).sum()) if (z[x] ** 2).sum() > 0 else np.nan


def analyze(judges: list[str]) -> None:
    rng = np.random.default_rng(20261213)
    OUT.mkdir(parents=True, exist_ok=True)
    myths = pd.read_csv(DATA / "frozen_myths.csv")
    dec0 = pd.read_csv(DATA / "frozen_decisions.csv")
    lines = ["# Frozen-myth ablation: does the moral of the myth read predict the next send or return?\n",
             "Built by `analyses/moral_judge_v2/frozen_myth_moral_play.py`. Every interval is a 95% interval "
             f"from redrawing whole runs ({N_BOOT} draws). Send in dollars (0-5); return as a share of the "
             "tripled amount (0-1).\n"]

    lab = {}
    for j in judges:
        f = pd.read_csv(DATA / f"frozen_myths__{j}__k0.csv")
        f = f[f.status == "ok"].set_index("myth_id")
        f["unclear"] = f.unclear.astype(str).str.lower().eq("true")
        f["label"] = [derive_label(r) for r in f[["send", "return", "conditionality", "noise", "unclear"]].to_dict("records")]
        assert (f.label.fillna("none") == f.derived_label.fillna("none")).all(), "label rule mismatch"
        lab[j] = f
    from itertools import combinations
    for j1, j2 in combinations(judges, 2):
        both = lab[j1].index.intersection(lab[j2].index)
        a, b = lab[j1].loc[both], lab[j2].loc[both]
        fam = myths.set_index("myth_id").family.loc[both]
        same = {c: (a[c].astype(str) == b[c].astype(str)) for c in ["send", "return", "conditionality", "label"]}
        tab = pd.DataFrame({c: [v.mean(), v[fam != "Gemini"].mean()] for c, v in same.items()},
                           index=["all myths", "GPT and Sonnet myths only"]).T
        lines += [f"## Judges agree ({j1} vs {j2}, {len(both)} of {len(myths)} founding myths answered by both)\n",
                  "Gemini myths almost always say 'give everything', so every judge agrees on them; the second column "
                  "leaves them out.\n", tab.round(2).to_markdown(), "\n"]

    for j in judges:
        L = lab[j].reindex(myths.myth_id)
        m = myths.assign(label=L.label.to_numpy(), send_field=L["send"].to_numpy(), return_field=L["return"].to_numpy())
        lines += [f"\n# Judge: {j}\n", "## Founding-myth labels by family\n",
                  pd.crosstab(m.family, m.label.fillna("no label"), margins=True).to_markdown(), "\n"]
        key = m.set_index(["run_id", "agent"])
        dec = dec0.copy()
        for col, src in (("shown_label", "label"), ("shown_send_num", "send_field"), ("shown_return_num", "return_field")):
            dec[col] = [key[src].get((rid, a)) if isinstance(a, str) else None for rid, a in zip(dec.run_id, dec.shown_author)]
        dec["own_label"] = [key["label"].get((rid, a)) for rid, a in zip(dec.run_id, dec.agent)]
        dec["shown_send_num"] = dec.shown_send_num.map(SEND_NUM)
        dec["shown_return_num"] = dec.shown_return_num.map(RETURN_NUM)
        dec["condition"] = dec.kind + " | " + dec.composition + " | " + dec.order
        dec = dec[dec.shown_author.notna()]
        dec.to_csv(OUT / f"decisions_labelled_{j}.csv", index=False)

        # 1. per condition: raw gap (dyads: between runs) and, in populations, the same-player gap
        rows = []
        for cond, d in dec.groupby("condition"):
            for y in ("sent", "return_share"):
                dd = d.dropna(subset=[y])
                n_g, n_c = (dd.shown_label == "be generous").sum(), (dd.shown_label == "be cautious").sum()
                rec = dict(condition=cond, outcome=y, n_runs=dd.run_id.nunique(), n_after_generous=n_g, n_after_cautious=n_c)
                if n_g >= 5 and n_c >= 5:
                    rec["raw_gap"], rec["raw_lo"], rec["raw_hi"] = boot_gap_raw(dd, y, rng)
                if d.kind.iloc[0] == "population":
                    rec["same_player_gap"], rec["sp_lo"], rec["sp_hi"] = boot_gap_within(dd, y, rng)
                rows.append(rec)
        per_cond = pd.DataFrame(rows)
        per_cond.round(3).to_csv(OUT / f"per_condition_{j}.csv", index=False)
        lines += ["## 1. Generous minus cautious, per condition\n",
                  "`raw_gap`: mean after a generous myth minus mean after a cautious one, all decisions. In dyads every "
                  "agent reads one myth all game, so this compares agents in different runs. `same_player_gap` "
                  "(populations only): the same comparison inside each player, averaged over players who read both.\n",
                  per_cond.round(2).to_markdown(index=False), "\n"]

        # 2. the number the myth recommends: populations within player (with the previous partner's play
        #    as a control), dyads between players within condition
        rows = []
        for kind, d in dec.groupby("kind"):
            for y, x in (("sent", "shown_send_num"), ("return_share", "shown_return_num")):
                dd = d.dropna(subset=[y])
                if kind == "population":
                    for ctl in ((), ("prev_partner_coop",)):
                        est = boot_ci(dd, lambda z: slope_within(z, y, x, ctl), rng)
                        rows.append(dict(kind=kind, outcome=y, predictor=x, comparison="same player, round removed"
                                         + (", previous partner's play held fixed" if ctl else ""), slope=est[0], lo=est[1], hi=est[2]))
                else:
                    est = boot_ci(dd, lambda z: slope_between(z, y, x), rng)
                    rows.append(dict(kind=kind, outcome=y, predictor=x, comparison="between players, within condition",
                                     slope=est[0], lo=est[1], hi=est[2]))
        slopes = pd.DataFrame(rows)
        slopes.round(3).to_csv(OUT / f"slopes_{j}.csv", index=False)
        lines += ["## 2. The amount the myth recommends\n",
                  "Slope of the outcome on the recommended amount (send: dollars; return: share). A slope of 1 for send "
                  "would mean an agent sends one dollar more for each dollar more the myth recommends.\n",
                  slopes.round(3).to_markdown(index=False), "\n"]

        # 3. per round: generous minus cautious, after removing each condition's mean in that round
        rows = []
        for (kind, r), d in dec.groupby(["kind", "round"]):
            for y in ("sent", "return_share"):
                dd = d.dropna(subset=[y]).copy()
                dd[y] = dd[y] - dd.groupby("condition")[y].transform("mean")
                n_g, n_c = (dd.shown_label == "be generous").sum(), (dd.shown_label == "be cautious").sum()
                rec = dict(kind=kind, round=r, outcome=y, n_after_generous=n_g, n_after_cautious=n_c)
                if n_g >= 5 and n_c >= 5:
                    rec["gap"], rec["lo"], rec["hi"] = boot_gap_raw(dd, y, rng)
                rows.append(rec)
        per_round = pd.DataFrame(rows)
        per_round.round(3).to_csv(OUT / f"per_round_{j}.csv", index=False)
        lines += ["## 3. Generous minus cautious, per round (condition means removed)\n",
                  per_round.round(2).to_markdown(index=False), "\n"]

        # count intervals that leave out zero
        ci = pd.concat([per_cond[["raw_lo", "raw_hi"]].set_axis(["lo", "hi"], axis=1),
                        per_cond[["sp_lo", "sp_hi"]].set_axis(["lo", "hi"], axis=1) if "sp_lo" in per_cond else None,
                        per_round[["lo", "hi"]] if "lo" in per_round else None]).dropna()
        hits = ((ci.lo > 0) | (ci.hi < 0)).sum()
        lines += [f"**Intervals that leave out zero (sections 1 and 3): {hits} of {len(ci)}.** By chance alone about "
                  f"{0.05 * len(ci):.1f} would.\n"]

    (OUT / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "analyze"])
    ap.add_argument("--judge", action="append", default=None)
    a = ap.parse_args()
    build() if a.step == "build" else analyze(a.judge or ["glm", "qwen"])


if __name__ == "__main__":
    main()
