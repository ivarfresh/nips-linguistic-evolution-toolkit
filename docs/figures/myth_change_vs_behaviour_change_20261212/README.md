# Do the families that change their myths most change their play least?

Made by `analyses/myth_change_vs_behaviour_change.py` (2026-12-12). Free analysis of saved data:
the September n=10 corpus (Sonnet-4.5, GPT-5-Nano, Gemini-3.7) and the frontier corpus (Opus-5,
Gemini-3.1, GPT-5.6-Sol). Both use the same noise (informed, negative-only, $1), memory, history
windows, reasoning settings and noise seed (checked in the finals' `run_metadata`).

**Verdict: by the rule set before the numbers, the claim fails across all six families.** The
link is weak (ρ −0.14 on the main measures) and flips sign when one family is dropped. Only four
families ever move their sends (the two Gemini families sit at $5 almost always, so they can test
nothing). Among those four the order is perfectly inverse: the more a family rewrites its myths,
the less it changes its sends. That holds in 93% of bootstrap resamples for the main myth measure
and is negative in all of them, but it is four points and GPT-5-Nano carries most of it. Inside
each family, agents whose myths change more do not change their sends less. So it describes
families, not a link from myth change to play.

Dropping the Gemini families removes a counterexample, not a free win: Gemini-3.7 (big myth
change, flat play) fits the pattern; Gemini-3.1 (small myth change, flat play) breaks it.

## The test, fixed before the numbers

- Myth change (primary): how far each agent's round-10 myth sits from its own round-1 myth
  (1 − cosine, all-mpnet-base-v2). Secondary: how far it moves from its family's round-1 style
  (leave-run-out centroid).
- Play change (primary): |mean send in rounds 7–10 − mean send in rounds 1–4|. Secondary: how much
  the family's send differs between mixed and single-model runs.
- Each family is averaged over the same 8 cells (single/mixed × dyad/population × 2 task orders).
- Claim fails if the family rank correlation is ≥ 0 or flips sign when any one family is dropped.
  With 6 families only |ρ| ≥ 0.886 reaches p < .05, so the family test has little power.

## Family means (mean (±std across runs))

| Family | Myth self-change | Style drift | Send, rounds 1–4 ($) | Play change ($) | Sends at $5 | Mixed vs single gap ($) |
|---|---|---|---|---|---|---|
| GPT-5-Nano | 0.24 (±0.06) | 0.05 (±0.05) | 2.46 (±1.34) | 1.64 (±1.07) | 41% | 1.19 |
| GPT-5.6-Sol | 0.31 (±0.07) | 0.12 (±0.06) | 4.21 (±0.78) | 0.56 (±0.59) | 70% | 0.58 |
| Sonnet-4.5 | 0.35 (±0.07) | 0.19 (±0.06) | 3.44 (±0.73) | 0.47 (±0.48) | 19% | 0.54 |
| Opus-5 | 0.38 (±0.07) | 0.19 (±0.07) | 4.75 (±0.29) | 0.25 (±0.28) | 89% | 0.02 |
| Gemini-3.7 | 0.35 (±0.06) | 0.17 (±0.06) | 4.97 (±0.21) | 0.05 (±0.37) | 99.5% | 0.05 |
| Gemini-3.1 | 0.23 (±0.07) | 0.10 (±0.05) | 4.92 (±0.34) | 0.08 (±0.34) | 97% | 0.03 |

## Results

| Test | ρ | exact p | Holds when any one family is dropped? |
|---|---|---|---|
| All six, self-change vs play change | −0.14 | 0.80 | No (range −0.7 to +0.1) |
| All six, self-change vs mixed/single gap | −0.37 | 0.50 | No (−0.9 to +0.1) |
| All six, style drift vs play change | −0.37 | 0.50 | No (−0.7 to +0.1) |
| All six, style drift vs mixed/single gap | −0.60 | 0.24 | Yes (−0.9 to −0.3) |
| Without the two Gemini families (4), all four measure pairs | −1.00 | 0.083 (smallest possible with 4) | — |
| Also without Opus-5 (3; post hoc, Opus is 89% at $5) | −1.00 | 0.33 | — |

Bootstrap over runs within each family's cells (2,000 resamples, four families): ρ = −1 in 93%
(self-change) and 52% (style drift) of resamples; ρ < 0 in 100% for both.

- Room to move explains part of it: the further below $5 a family opens, the more it can climb
  (GPT-5-Nano opens at 2.46). Not all of it: GPT-5.6-Sol opens higher than Sonnet-4.5 (4.21 vs
  3.44) yet changes its sends more, in 93% of bootstrap resamples. The gap is small (0.56 vs 0.47).
  The 95% cut-off for "no room" was set after seeing the shares at $5; dropping Opus-5 too keeps the order.
- Most of the spread comes from GPT-5-Nano (play change 1.64 against 0.25–0.56 for the other three).
- Within families (one value per run, centred on its cell, cluster-bootstrap CI): no consistent
  negative link. GPT-5.6-Sol shows one (ρ −0.29, CI −0.54 to −0.01); GPT-5-Nano, Opus-5 and
  Sonnet-4.5 do not (Sonnet −0.15, CI −0.31 to +0.03). Sonnet runs whose myths drift more send
  slightly more (ρ +0.19 to +0.21, CIs exclude 0), smaller than the agent-level +0.26 quoted earlier.
- Across a family's 8 cells: ρ −0.22 (permutation p 0.13–0.15).

## Files

`family_summary.csv`, `family_run_sd.csv`, `cell_summary.csv`, `family_tests.csv`,
`within_family_run_level.csv`, `within_family_cell_level.csv`, `myth_change_vs_behaviour_change.{png,pdf}`.
