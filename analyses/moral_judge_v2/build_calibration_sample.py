"""Build the 300-myth calibration sample and blinded human coding sheet for the v2 moral judge.

No LLM or API calls. Reads existing corpora and old judge labels, draws a stratified sample
with a fixed seed, and writes:

  data/analysis/moral_judge_v2_20261211/calibration_sample.csv   (gitignored, unblinded)
  data/analysis/moral_judge_v2_20261211/human_coding_key.csv     (gitignored, item_no -> myth_id)
  docs/research/moral_judge_v2_20261211/human_coding_sheet.csv   (blinded, committed)

Sample (all myths >= 20 words, no duplicates):
  human90        the 90 items of the old blinded sheet (docs/figures/linguistic_analysis_20260923/validation/)
  gemini_allhalf 60 September Gemini myths whose GLM rule is send=all / return=half,
                 early (rounds 1-2) vs late (rounds 9-10) x old judges agree vs disagree, 15 each
  disagree       30 GPT + 30 Sonnet September myths where the old judges disagree
  random         60 September myths, 3 families x 4 round bands (1-2, 3-5, 6-8, 9-10), 5 each
  november       30 November myths, 3 per composition (9 compositions) + 1 extra in 3
                 compositions picked with the seed
Retest: one third of each stratum (100 items) gets retest=1.
Calibration: 15 extra myths from September n10 runs that are in neither corpus (5 per family),
placed first in the sheet with calibration=1. Not part of the 300.

"Old labels" are GLM-5.2 run A (data/analysis/linguistic_20260923/moral_labels_z-ai__glm-5.2.csv)
and DeepSeek-v4-flash from the same folder. Run A vs DeepSeek reproduces kappa 0.535 on all 8,519
September myths; GLM run B (linguistic_n10_20261001) vs DeepSeek gives 0.499. The old 90-item key
also matches run A exactly.

myth_id = f"{run_id}|r{round}|{agent}"; unique within each corpus (asserted).

Usage: python3 analyses/moral_judge_v2/build_calibration_sample.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261211
MIN_WORDS = 20
REPO = Path(__file__).resolve().parents[2]


def analysis_dir(name: str) -> Path:
    """data/analysis/<name>; in worktrees each subfolder is a symlink to the main checkout."""
    return REPO / "data" / "analysis" / name


SEP = analysis_dir("linguistic_20260923")
N10 = analysis_dir("linguistic_n10_20261001")
FULL = analysis_dir("linguistic_full_20261210")
OUT_DATA = analysis_dir("moral_judge_v2_20261211")
OUT_DOCS = REPO / "docs" / "research" / "moral_judge_v2_20261211"

CODING_COLS = ["send", "return", "conditionality", "noise", "evidence", "unclear", "confidence", "coder", "notes"]


def rng(k: int) -> np.random.Generator:
    return np.random.default_rng([SEED, k])


def add_id(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["myth_id"] = df["run_id"] + "|r" + df["round"].astype(str) + "|" + df["agent"]
    return df


def load_corpus(path: Path, name: str) -> pd.DataFrame:
    df = add_id(pd.read_csv(path))
    assert df["myth_id"].is_unique, f"myth_id not unique in {name}"
    return df


def draw(pool: pd.DataFrame, n: int, k: int) -> pd.DataFrame:
    pool = pool.sort_values("myth_id")
    if len(pool) < n:
        raise ValueError(f"pool too small: need {n}, have {len(pool)}")
    idx = rng(k).choice(len(pool), size=n, replace=False)
    return pool.iloc[np.sort(idx)]


def round_band(r: int) -> str:
    return "r1-2" if r <= 2 else "r3-5" if r <= 5 else "r6-8" if r <= 8 else "r9-10"


def main() -> None:
    sep = load_corpus(SEP / "myths.csv", "september")
    nov = load_corpus(FULL / "november_myths.csv", "november")
    n10 = load_corpus(N10 / "myths.csv", "september_n10")

    glm = add_id(pd.read_csv(SEP / "moral_labels_z-ai__glm-5.2.csv"))[["myth_id", "label"]]
    ds = add_id(pd.read_csv(SEP / "moral_labels_deepseek__deepseek-v4-flash.csv"))[["myth_id", "label"]]
    rules = add_id(pd.read_csv(SEP / "myth_rules_september_z-ai__glm-5.2.csv"))
    rules = rules[rules["status"] == "ok"][["myth_id", "send_rule", "return_rule"]]

    sep = (
        sep.merge(glm.rename(columns={"label": "old_glm_label"}), on="myth_id", how="left")
        .merge(ds.rename(columns={"label": "old_ds_label"}), on="myth_id", how="left")
        .merge(rules, on="myth_id", how="left")
    )
    sep = sep[sep["n_words"] >= MIN_WORDS]
    labelled = sep["old_glm_label"].notna() & sep["old_ds_label"].notna()
    sep["agree"] = np.where(labelled, sep["old_glm_label"] == sep["old_ds_label"], np.nan)
    sep["corpus"] = "september_n5"
    nov = nov[nov["n_words"] >= MIN_WORDS].copy()
    nov["corpus"] = "november"
    for c in ("old_glm_label", "old_ds_label"):
        nov[c] = np.nan

    parts: list[pd.DataFrame] = []
    taken: set[str] = set()

    def take(df: pd.DataFrame, stratum: str) -> None:
        df = df.copy()
        df["stratum"] = stratum
        assert not taken & set(df["myth_id"]), f"duplicate in {stratum}"
        taken.update(df["myth_id"])
        parts.append(df)

    def avail(df: pd.DataFrame) -> pd.DataFrame:
        return df[~df["myth_id"].isin(taken)]

    # 1. the 90 old human-sheet items
    key = add_id(pd.read_csv(SEP / "human_coding_key.csv"))
    old90 = sep[sep["myth_id"].isin(key["myth_id"])]
    assert len(old90) == 90, f"old sheet maps to {len(old90)} items"
    old90 = old90.merge(key[["myth_id", "label_glm"]], on="myth_id")
    for lab, g in old90.groupby("label_glm"):
        take(g.drop(columns="label_glm"), f"human90|glm={lab.replace('be ', '')}")

    # 2. Gemini send=all / return=half, early/late x agree/disagree
    gem = sep[(sep["family"] == "Gemini") & (sep["send_rule"] == "all") & (sep["return_rule"] == "half") & labelled]
    k = 10
    for band, rounds in (("early", (1, 2)), ("late", (9, 10))):
        for agr in (True, False):
            pool = avail(gem[gem["round"].isin(rounds) & (gem["agree"] == agr)])
            take(draw(pool, 15, k), f"gemini_allhalf|{band}|{'agree' if agr else 'disagree'}")
            k += 1

    # 3. GPT and Sonnet disagreements
    for fam in ("GPT", "Sonnet"):
        pool = avail(sep[(sep["family"] == fam) & labelled & (sep["agree"] == False)])  # noqa: E712
        take(draw(pool, 30, k), f"disagree|{fam}")
        k += 1

    # 4. random September by family x round band
    sep["band"] = sep["round"].map(round_band)
    for fam in ("GPT", "Gemini", "Sonnet"):
        for band in ("r1-2", "r3-5", "r6-8", "r9-10"):
            pool = avail(sep[(sep["family"] == fam) & (sep["band"] == band)])
            take(draw(pool, 5, k), f"random|{fam}|{band}")
            k += 1

    # 5. November by composition: 3 each, +1 in 3 seeded compositions
    comps = sorted(nov["composition"].unique())
    assert len(comps) == 9, comps
    extra = set(rng(99).choice(comps, size=30 - 3 * len(comps), replace=False))
    for comp in comps:
        n = 3 + (comp in extra)
        take(draw(avail(nov[nov["composition"] == comp]), n, k), f"november|{comp}")
        k += 1

    cols = ["myth_id", "corpus", "stratum", "family", "round", "composition", "size", "task_order",
            "old_glm_label", "old_ds_label", "text"]
    sample = pd.concat(parts, ignore_index=True)[cols]

    # retest: one third of each block, spread evenly over its sub-strata
    sample["retest"] = 0
    block = sample["stratum"].str.split("|").str[0]
    for b, quota in {"human90": 30, "gemini_allhalf": 20, "disagree": 20, "random": 20, "november": 10}.items():
        sub = sample[block == b]
        strata = sorted(sub["stratum"].unique())
        base, rem = divmod(quota, len(strata))
        bonus = set(rng(200 + len(strata)).choice(strata, size=rem, replace=False)) if rem else set()
        for j, s in enumerate(strata):
            g = sub[sub["stratum"] == s]
            n = base + (s in bonus)
            sample.loc[draw(g, n, 300 + 17 * j + len(b)).index, "retest"] = 1

    # calibration: 15 myths from n10-only runs, 5 per family
    n10 = n10[(n10["n_words"] >= MIN_WORDS) & ~n10["run_id"].isin(sep["run_id"]) & ~n10["run_id"].isin(nov["run_id"])]
    calib = pd.concat(
        [draw(n10[n10["family"] == fam], 5, 500 + i) for i, fam in enumerate(("GPT", "Gemini", "Sonnet"))]
    )
    calib = calib.assign(corpus="september_n10_only", stratum="calibration")

    # checks
    assert len(sample) == 300 and sample["myth_id"].is_unique
    assert sample["retest"].sum() == 100
    assert not set(calib["myth_id"]) & set(sample["myth_id"])
    assert (sample[sample["corpus"] == "september_n5"]["old_glm_label"].notna()).all()
    counts = block.value_counts().to_dict()
    assert counts == {"human90": 90, "gemini_allhalf": 60, "disagree": 60, "random": 60, "november": 30}, counts

    order = ["myth_id", "corpus", "stratum", "retest", "family", "round", "composition", "size", "task_order",
             "old_glm_label", "old_ds_label", "text"]
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_DOCS.mkdir(parents=True, exist_ok=True)
    sample[order].to_csv(OUT_DATA / "calibration_sample.csv", index=False)

    # blinded sheet: 15 calibration items first (shuffled), then the 300 shuffled
    calib = calib.iloc[rng(600).permutation(len(calib))]
    main_items = sample.iloc[rng(601).permutation(len(sample))]
    sheet_src = pd.concat(
        [calib[["myth_id", "corpus", "text"]].assign(calibration=1),
         main_items[["myth_id", "corpus", "text"]].assign(calibration=0)],
        ignore_index=True,
    )
    sheet_src["item_no"] = np.arange(1, len(sheet_src) + 1)
    sheet = sheet_src[["item_no", "calibration", "text"]].copy()
    for c in CODING_COLS:
        sheet[c] = ""
    sheet.to_csv(OUT_DOCS / "human_coding_sheet.csv", index=False)
    sheet_src[["item_no", "calibration", "myth_id", "corpus"]].to_csv(OUT_DATA / "human_coding_key.csv", index=False)

    print(f"sample -> {OUT_DATA / 'calibration_sample.csv'}")
    print(f"sheet  -> {OUT_DOCS / 'human_coding_sheet.csv'} ({len(sheet)} rows)")
    print(f"key    -> {OUT_DATA / 'human_coding_key.csv'}")
    print(sample.groupby("stratum").agg(n=("myth_id", "size"), retest=("retest", "sum")).to_string())
    print("calibration families:", calib["family"].value_counts().to_dict())


if __name__ == "__main__":
    main()
