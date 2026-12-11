# Linguistic uptake, placebo, markers & style drift — full 15 populations (2026-12-10)

Covers all **480 myth-bearing runs** (300 from `september_n10` + 180 November completion runs for the 9 new populations; 31200 myths, 31199 valid ≥20 words, 26758 exposed child myths).

## Word adoption & cosine similarity (`reuse_summary.csv`)

All `p`-values below are uncorrected two-sided paired Wilcoxon tests over runs.

| Size | Exposure | n_runs | Adopt shown | Adopt unseen | Excess [95% CI] | p (uncorr.) | Runs > 0 | Cosine excess | Cos p (uncorr.) |
|---|---|---|---|---|---|---|---|---|---|
| 2 | homogeneous | 60 | 0.1547 | 0.0641 | +0.0906 [+0.0755, +0.1057] | 1.63e-11 | 60/60 | +0.0671 | 1.81e-09 |
| 2 | mixed, other family | 60 | 0.0661 | 0.0451 | +0.0210 [+0.0182, +0.0238] | 1.80e-11 | 59/60 | +0.0545 | 1.02e-10 |
| 8 | homogeneous | 60 | 0.1332 | 0.0848 | +0.0485 [+0.0405, +0.0564] | 2.70e-11 | 58/60 | +0.0153 | 8.99e-05 |
| 8 | mixed, other family | 300 | 0.0617 | 0.0459 | +0.0158 [+0.0143, +0.0173] | 1.33e-46 | 278/300 | +0.0159 | 6.34e-29 |
| 8 | mixed, same family | 300 | 0.1323 | 0.0830 | +0.0493 [+0.0462, +0.0524] | 9.64e-51 | 293/300 | +0.0161 | 7.15e-28 |

## Future-myth placebo (`placebo_summary.csv`)

| Size | Exposure | n_runs | Shown / Unseen | Shown / Placebo | Placebo p (uncorr.) | Sym shown-only / future-only | Sym p (uncorr.) |
|---|---|---|---|---|---|---|---|
| 2 | homogeneous | 60 | 2.41× (60/60) | 1.26× (44/60) | 2.16e-05 | 1.61× (48/60) | 1.59e-06 |
| 2 | mixed, other family | 60 | 1.47× (59/60) | 1.18× (48/60) | 1.11e-08 | 1.33× (42/60) | 1.07e-05 |
| 8 | homogeneous | 60 | 1.57× (58/60) | 1.21× (43/60) | 1.59e-07 | 1.47× (45/60) | 5.78e-08 |
| 8 | mixed, same family | 300 | 1.59× (293/300) | 1.19× (233/300) | 3.23e-29 | 1.43× (239/300) | 1.49e-33 |
| 8 | mixed, other family | 300 | 1.34× (278/300) | 1.13× (232/300) | 4.78e-26 | 1.29× (225/300) | 2.19e-22 |

## Cross-family marker uptake (`marker_specific_uptake.csv`)

Style classifier held-out accuracy on homogeneous runs: **1.000**.

| Size | Child | Parent | n_markers | n_children | P(start \| used) | P(start \| not) | Excess | Perm p |
|---|---|---|---|---|---|---|---|---|
| 2 | GPT | Gemini | 306 | 179 | 0.0253 | 0.0048 | +0.0205 | 0.0010 |
| 8 | GPT | Gemini | 306 | 1228 | 0.0179 | 0.0040 | +0.0140 | 0.0010 |
| 2 | GPT | Sonnet | 186 | 180 | 0.0392 | 0.0062 | +0.0330 | 0.0010 |
| 8 | GPT | Sonnet | 186 | 1228 | 0.0296 | 0.0056 | +0.0239 | 0.0010 |
| 2 | Gemini | GPT | 240 | 179 | 0.0233 | 0.0055 | +0.0178 | 0.0010 |
| 8 | Gemini | GPT | 240 | 1228 | 0.0234 | 0.0055 | +0.0179 | 0.0010 |
| 2 | Gemini | Sonnet | 178 | 180 | 0.0419 | 0.0088 | +0.0330 | 0.0010 |
| 8 | Gemini | Sonnet | 178 | 1228 | 0.0398 | 0.0095 | +0.0303 | 0.0010 |
| 2 | Sonnet | GPT | 179 | 180 | 0.0143 | 0.0045 | +0.0098 | 0.0040 |
| 8 | Sonnet | GPT | 179 | 1228 | 0.0149 | 0.0041 | +0.0108 | 0.0010 |
| 2 | Sonnet | Gemini | 222 | 180 | 0.0390 | 0.0102 | +0.0288 | 0.0010 |
| 8 | Sonnet | Gemini | 222 | 1228 | 0.0324 | 0.0085 | +0.0238 | 0.0010 |
