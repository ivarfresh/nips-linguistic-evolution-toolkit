# Myth convergence map & 768-d word-spread measures — full 15 populations (2026-12-10)

Covers all **480 myth-bearing runs** (300 from `september_n10` + 180 November completion runs). PCA axes: PC1 (19% of variance), PC2 (6% of variance). (Round-1 moral-colored scatter omitted because the 180 November runs have no moral-judge labels.)

## Variance explained (`variance.csv`)

| view | between_family | between_round |
|---|---|---|
| PCA map (PC1 + PC2) | 0.9170257843717754 | 0.26059593805408976 |
| Chosen axes (family + time) | 0.7961249823571166 | 0.7752399709255016 |

## Family separation (`family_separation.csv`)

| size | mixed | task_order | round | n_myths | silhouette_cosine | silhouette_map_2d |
|---|---|---|---|---|---|---|
| 2 | False | game_myth | 1 | 60 | 0.287 | 0.509 |
| 2 | False | game_myth | 5 | 60 | 0.26 | 0.595 |
| 2 | False | game_myth | 10 | 60 | 0.343 | 0.624 |
| 2 | False | myth_game | 1 | 60 | 0.393 | 0.607 |
| 2 | False | myth_game | 5 | 60 | 0.277 | 0.581 |
| 2 | False | myth_game | 10 | 60 | 0.377 | 0.677 |
| 2 | True | game_myth | 1 | 60 | 0.333 | 0.471 |
| 2 | True | game_myth | 5 | 60 | 0.119 | 0.217 |
| 2 | True | game_myth | 10 | 60 | 0.111 | 0.172 |
| 2 | True | myth_game | 1 | 60 | 0.377 | 0.636 |
| 2 | True | myth_game | 5 | 60 | 0.11 | 0.295 |
| 2 | True | myth_game | 10 | 60 | 0.12 | 0.175 |
| 8 | False | game_myth | 1 | 240 | 0.293 | 0.453 |
| 8 | False | game_myth | 5 | 240 | 0.254 | 0.542 |
| 8 | False | game_myth | 10 | 240 | 0.323 | 0.556 |
| 8 | False | myth_game | 1 | 240 | 0.382 | 0.598 |
| 8 | False | myth_game | 5 | 240 | 0.269 | 0.517 |
| 8 | False | myth_game | 10 | 240 | 0.336 | 0.606 |
| 8 | True | game_myth | 1 | 1200 | 0.299 | 0.477 |
| 8 | True | game_myth | 5 | 1200 | 0.182 | 0.404 |
| 8 | True | game_myth | 10 | 1200 | 0.228 | 0.403 |
| 8 | True | myth_game | 1 | 1200 | 0.33 | 0.549 |
| 8 | True | myth_game | 5 | 1200 | 0.183 | 0.398 |
| 8 | True | myth_game | 10 | 1200 | 0.241 | 0.4 |

## Significance tests (`significance.csv`)

| claim | test | statistic | p | n | note |
|---|---|---|---|---|---|
| Round-1 myths reveal the family (Myth → Game) | logistic regression, 5 folds split by run | accuracy 0.997 vs 0.333 largest-family guess | 0.0 | 1560 myths |  |
| Round-1 myths reveal the family (Game → Myth) | logistic regression, 5 folds split by run | accuracy 0.996 vs 0.333 largest-family guess | 0.0 | 1560 myths |  |
| Round-1 families differ, run level (Myth → Game) | permute family labels over single-model runs | within - between family similarity 0.179 | 9.999000099990002e-05 | 60 runs |  |
| Round-1 families differ, run level (Game → Myth) | permute family labels over single-model runs | within - between family similarity 0.139 | 9.999000099990002e-05 | 60 runs |  |
| Mixed Gemini–GPT: family distance round 1 -> 10 (2 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.352 -> 0.296 (-0.056); 95% interval [-0.110, -0.002] | nan | 10 runs | interval excludes 0 |
| Mixed Sonnet–GPT: family distance round 1 -> 10 (2 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.346 -> 0.379 (+0.033); 95% interval [-0.047, +0.121] | nan | 10 runs | interval includes 0 |
| Mixed Sonnet–Gemini: family distance round 1 -> 10 (2 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.346 -> 0.341 (-0.005); 95% interval [-0.096, +0.072] | nan | 10 runs | interval includes 0 |
| Single-model Sonnet–GPT: family distance round 1 -> 10 (2 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.298 -> 0.403 (+0.105); 95% interval [+0.071, +0.143] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Sonnet–Gemini: family distance round 1 -> 10 (2 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.347 -> 0.507 (+0.160); 95% interval [+0.129, +0.193] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Gemini–GPT: family distance round 1 -> 10 (2 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.370 -> 0.511 (+0.141); 95% interval [+0.111, +0.172] | nan | 10 + 10 runs | interval excludes 0 |
| Mixed Gemini–GPT: family distance round 1 -> 10 (8 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.374 -> 0.440 (+0.065); 95% interval [+0.046, +0.084] | nan | 50 runs | interval excludes 0 |
| Mixed Sonnet–GPT: family distance round 1 -> 10 (8 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.312 -> 0.337 (+0.025); 95% interval [+0.010, +0.042] | nan | 50 runs | interval excludes 0 |
| Mixed Sonnet–Gemini: family distance round 1 -> 10 (8 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.342 -> 0.465 (+0.123); 95% interval [+0.109, +0.137] | nan | 50 runs | interval excludes 0 |
| Single-model Sonnet–GPT: family distance round 1 -> 10 (8 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.304 -> 0.401 (+0.098); 95% interval [+0.077, +0.117] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Sonnet–Gemini: family distance round 1 -> 10 (8 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.346 -> 0.544 (+0.198); 95% interval [+0.176, +0.220] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Gemini–GPT: family distance round 1 -> 10 (8 agents, Game → Myth) | paired run bootstrap of the change (different-run pairs) | 0.366 -> 0.541 (+0.175); 95% interval [+0.155, +0.191] | nan | 10 + 10 runs | interval excludes 0 |
| Mixed Gemini–GPT: family distance round 1 -> 10 (2 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.390 -> 0.306 (-0.084); 95% interval [-0.121, -0.046] | nan | 10 runs | interval excludes 0 |
| Mixed Sonnet–GPT: family distance round 1 -> 10 (2 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.351 -> 0.340 (-0.010); 95% interval [-0.070, +0.045] | nan | 10 runs | interval includes 0 |
| Mixed Sonnet–Gemini: family distance round 1 -> 10 (2 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.368 -> 0.371 (+0.004); 95% interval [-0.048, +0.061] | nan | 10 runs | interval includes 0 |
| Single-model Sonnet–GPT: family distance round 1 -> 10 (2 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.348 -> 0.386 (+0.038); 95% interval [+0.006, +0.077] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Sonnet–Gemini: family distance round 1 -> 10 (2 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.353 -> 0.508 (+0.155); 95% interval [+0.110, +0.197] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Gemini–GPT: family distance round 1 -> 10 (2 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.382 -> 0.565 (+0.182); 95% interval [+0.143, +0.217] | nan | 10 + 10 runs | interval excludes 0 |
| Mixed Gemini–GPT: family distance round 1 -> 10 (8 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.374 -> 0.424 (+0.049); 95% interval [+0.035, +0.063] | nan | 50 runs | interval excludes 0 |
| Mixed Sonnet–GPT: family distance round 1 -> 10 (8 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.344 -> 0.364 (+0.019); 95% interval [+0.005, +0.033] | nan | 50 runs | interval excludes 0 |
| Mixed Sonnet–Gemini: family distance round 1 -> 10 (8 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.343 -> 0.431 (+0.088); 95% interval [+0.076, +0.101] | nan | 50 runs | interval excludes 0 |
| Single-model Sonnet–GPT: family distance round 1 -> 10 (8 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.351 -> 0.405 (+0.054); 95% interval [+0.031, +0.076] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Sonnet–Gemini: family distance round 1 -> 10 (8 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.361 -> 0.516 (+0.155); 95% interval [+0.136, +0.173] | nan | 10 + 10 runs | interval excludes 0 |
| Single-model Gemini–GPT: family distance round 1 -> 10 (8 agents, Myth → Game) | paired run bootstrap of the change (different-run pairs) | 0.395 -> 0.519 (+0.124); 95% interval [+0.098, +0.150] | nan | 10 + 10 runs | interval excludes 0 |
| Round 10, Gemini–GPT: mixed vs single-model distance (2 agents, Game → Myth) | run bootstrap of the difference (different-run pairs) | single 0.511 vs mixed 0.296 (-0.215); 95% interval [-0.265, -0.161] | nan | 10 + 10 vs 10 runs | interval excludes 0 |
| Round 10, Sonnet–GPT: mixed vs single-model distance (2 agents, Game → Myth) | run bootstrap of the difference (different-run pairs) | single 0.403 vs mixed 0.379 (-0.024); 95% interval [-0.107, +0.073] | nan | 10 + 10 vs 10 runs | interval includes 0 |
| Round 10, Sonnet–Gemini: mixed vs single-model distance (2 agents, Game → Myth) | run bootstrap of the difference (different-run pairs) | single 0.507 vs mixed 0.341 (-0.167); 95% interval [-0.227, -0.116] | nan | 10 + 10 vs 10 runs | interval excludes 0 |
| Round 10, Gemini–GPT: mixed vs single-model distance (8 agents, Game → Myth) | run bootstrap of the difference (different-run pairs) | single 0.541 vs mixed 0.440 (-0.102); 95% interval [-0.122, -0.079] | nan | 10 + 10 vs 50 runs | interval excludes 0 |
| Round 10, Sonnet–GPT: mixed vs single-model distance (8 agents, Game → Myth) | run bootstrap of the difference (different-run pairs) | single 0.401 vs mixed 0.337 (-0.064); 95% interval [-0.085, -0.043] | nan | 10 + 10 vs 50 runs | interval excludes 0 |
| Round 10, Sonnet–Gemini: mixed vs single-model distance (8 agents, Game → Myth) | run bootstrap of the difference (different-run pairs) | single 0.544 vs mixed 0.465 (-0.079); 95% interval [-0.098, -0.061] | nan | 10 + 10 vs 50 runs | interval excludes 0 |
| Round 10, Gemini–GPT: mixed vs single-model distance (2 agents, Myth → Game) | run bootstrap of the difference (different-run pairs) | single 0.565 vs mixed 0.306 (-0.259); 95% interval [-0.308, -0.213] | nan | 10 + 10 vs 10 runs | interval excludes 0 |
| Round 10, Sonnet–GPT: mixed vs single-model distance (2 agents, Myth → Game) | run bootstrap of the difference (different-run pairs) | single 0.386 vs mixed 0.340 (-0.046); 95% interval [-0.093, -0.000] | nan | 10 + 10 vs 10 runs | interval excludes 0 |
| Round 10, Sonnet–Gemini: mixed vs single-model distance (2 agents, Myth → Game) | run bootstrap of the difference (different-run pairs) | single 0.508 vs mixed 0.371 (-0.137); 95% interval [-0.192, -0.080] | nan | 10 + 10 vs 10 runs | interval excludes 0 |
| Round 10, Gemini–GPT: mixed vs single-model distance (8 agents, Myth → Game) | run bootstrap of the difference (different-run pairs) | single 0.519 vs mixed 0.424 (-0.095); 95% interval [-0.121, -0.070] | nan | 10 + 10 vs 50 runs | interval excludes 0 |
| Round 10, Sonnet–GPT: mixed vs single-model distance (8 agents, Myth → Game) | run bootstrap of the difference (different-run pairs) | single 0.405 vs mixed 0.364 (-0.041); 95% interval [-0.066, -0.013] | nan | 10 + 10 vs 50 runs | interval excludes 0 |
| Round 10, Sonnet–Gemini: mixed vs single-model distance (8 agents, Myth → Game) | run bootstrap of the difference (different-run pairs) | single 0.516 vs mixed 0.431 (-0.084); 95% interval [-0.105, -0.062] | nan | 10 + 10 vs 50 runs | interval excludes 0 |
