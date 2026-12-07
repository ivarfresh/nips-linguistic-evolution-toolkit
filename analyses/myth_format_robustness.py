#!/usr/bin/env python3
"""Do the language results survive removing the myths' formatting?

From round 2 the myth prompt ends with "Myth: [your story here]", so nearly every
later myth starts with "Myth:"; in round 1 no model writes the label, and every
Sonnet round-1 myth opens with a markdown title ("# The Myth of the Two Wells").
The analyses embed and tokenise the raw text, so formatting could carry part of
(a) round-1 family identification, (b) round-1 -> round-10 change on the myth map,
(c) word adoption. This script strips a leading "Myth:" label, a leading title
line and markdown symbols, re-embeds the cleaned texts (all-mpnet-base-v2, new
cache files) and reruns the same functions:

  word adoption + meaning closeness   september_n10 corpus (paper Figure 5a)
  round-1 family classifier, family distance round 1 -> 10, mixed vs single
                                      september corpus (the myth map)

Outputs go to data/analysis/myth_format_robustness_20261006/; nothing committed
is overwritten. No API calls.

  python3 analyses/myth_format_robustness.py
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses import linguistic_datasets  # noqa: E402
from analyses._shared import cached_embeddings  # noqa: E402

OUT = ROOT / "data/analysis/myth_format_robustness_20261006"
LABEL = re.compile(r"^\W*myth\s*\W*:\W*", re.I)
TITLE_END = re.compile(r"[.!?:;,\"”’)]$")


def clean(text: str) -> str:
    t = LABEL.sub("", str(text).strip(), count=1)
    lines = t.split("\n")
    first = lines[0].strip()
    is_title = (first.startswith("#") or re.fullmatch(r"\*+[^*]+\*+:?", first) is not None
                or (len(first.split()) <= 12 and not TITLE_END.search(first)))
    if len(lines) > 1 and is_title:
        t = "\n".join(lines[1:])
    t = re.sub(r"[#*_]+", "", t)
    return re.sub(r"\s+", " ", t).strip()


def cleaned_dataset(name: str) -> linguistic_datasets.Dataset:
    """Copy of a dataset whose myths.csv holds cleaned text (raw n_words kept, so filters match)."""
    ds = linguistic_datasets.get(name)
    data = OUT / name
    data.mkdir(parents=True, exist_ok=True)
    myths = pd.read_csv(ds.data / "myths.csv")
    myths["raw_text"] = myths["text"].fillna("")
    myths["text"] = myths["raw_text"].map(clean)
    myths.drop(columns="raw_text").to_csv(data / "myths.csv", index=False)
    for f in ds.data.glob("moral_labels_*.csv"):
        shutil.copy(f, data / f.name)
    changed = (myths["text"] != myths["raw_text"].str.strip()).mean()
    print(f"{name}: {len(myths)} myths, {changed:.1%} changed by cleaning")
    return replace(ds, name=f"{name}_clean", data=data, figs=data)


def uptake(ds) -> pd.DataFrame:
    from analyses import linguistic_uptake as lu
    myths = pd.read_csv(ds.data / "myths.csv")
    myths["valid"] = myths["n_words"] >= lu.MIN_WORDS
    myths["text"] = myths["text"].fillna("")
    words = [lu.content_words(t) for t in myths["text"]]
    hist = lu.own_history(myths, words)
    emb = cached_embeddings(ds.data / "embeddings_mpnet.npy", myths["text"].tolist(), batch_size=64,
                            show_progress_bar=True)
    children = lu.child_table(myths, words, hist, emb, lu.null_candidates(myths))
    return lu.run_level_summary(children, ["size", "exposure"]), lu.run_level_summary(
        children, ["size", "exposure", "task_order"])


def myth_map(ds) -> pd.DataFrame:
    from analyses import myth_map_significance as ms
    from analyses.myth_convergence_map import load
    rng = np.random.default_rng(ms.SEED)
    myths, emb = load(ds)
    myths["group"] = [ms.group_of(r, ds.families) for r in myths.itertuples()]
    curves, boots = ms.distance_curves(myths, emb, ds, rng)
    curves.round(4).to_csv(ds.data / "convergence_over_rounds.csv", index=False)
    ms.plot_distance_curves(curves, ds, ds.data)
    return ms.tests(myths, emb, curves, boots, ds, rng)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n10 = cleaned_dataset("september_n10")
    pooled, by_order = uptake(n10)
    pooled.to_csv(OUT / "reuse_summary_clean.csv", index=False)
    by_order.to_csv(OUT / "reuse_by_task_order_clean.csv", index=False)

    sept = cleaned_dataset("september")
    myth_map(sept).to_csv(OUT / "significance_clean.csv", index=False, float_format="%.3g")
    print(f"outputs in {OUT}")


if __name__ == "__main__":
    main()
