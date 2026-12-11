# Mixed groups vs. weighted parts & myth interaction — full 18 compositions (2026-12-10)

Extends `mixed_vs_average_n10_20261001/` and `mixed_vs_average_interaction_20261009/` from the
9 original mixed compositions (3 dyads + 6 eight-agent populations) to all **18 mixed compositions**
(3 dyads + all 15 two-family eight-agent populations, `n = 10` runs per cell, 720 runs total).
Regenerate with `python3 analyses/mixed_vs_average_full.py` (reads only committed CSVs and
provenance manifests; no raw JSON, no API calls).

## Summary counts

- **Mixed vs. weighted parts (`mixed_vs_average.csv`, 54 cells):** 39/54 with uncorrected Welch `p < 0.05`.
- **Mixed vs. weighted parts, myth orders only (36 cells):** 34/36 positive, 25/36 with uncorrected Welch `p < 0.05`.
- **Interaction — myth margin minus game-only margin (`interaction.csv`, 36 cells):** 28/36 positive, 22/36 with uncorrected Welch `p < 0.05` (17 positive, 5 negative — all negative cells with `p < 0.05` are `Gemini + Sonnet` `myth_game`, where `game`-only mixes already sit near ceiling while `8 Sonnet` rises under `myth_game`).

All reported `p`-values are uncorrected two-sided Welch contrasts.

## Mixed minus weighted average (`mixed_vs_average.csv`)

| Group | Game only [boot 95% CI] (uncorr. p) | Game→myth [boot 95% CI] (uncorr. p) | Myth→game [boot 95% CI] (uncorr. p) |
|---|---|---|---|
| Sonnet + GPT (dyad) | **-8.7** [-11.9, -4.6] (0.001) | +1.6 [-6.1, +8.2] (0.688) | +2.8 [-3.4, +8.9] (0.411) |
| Sonnet + Gemini (dyad) | **+6.5** [+4.3, +8.5] (0.000) | **+7.4** [+5.6, +9.0] (0.000) | **+7.6** [+4.9, +10.0] (0.000) |
| Gemini + GPT (dyad) | **-19.3** [-21.0, -17.0] (0.000) | **+5.3** [+2.1, +8.4] (0.007) | **+4.5** [+2.1, +7.4] (0.011) |
| 1 Gemini + 7 GPT | **-5.3** [-5.6, -5.1] (0.000) | +4.4 [-1.8, +11.0] (0.220) | **+10.1** [+4.2, +16.2] (0.006) |
| 2 Gemini + 6 GPT | -0.3 [-6.7, +6.4] (0.930) | **+11.6** [+7.9, +15.2] (0.000) | **+14.6** [+6.4, +21.1] (0.002) |
| 4 Gemini + 4 GPT | **+5.0** [+2.4, +7.6] (0.007) | **+10.7** [+7.0, +14.1] (0.000) | **+12.2** [+9.6, +15.1] (0.000) |
| 2 GPT + 6 Gemini | **+4.2** [+2.7, +5.6] (0.001) | **+7.2** [+6.0, +8.4] (0.000) | **+7.0** [+5.8, +8.4] (0.000) |
| 1 GPT + 7 Gemini | **+3.0** [+1.6, +4.1] (0.002) | **+3.7** [+3.0, +4.3] (0.000) | **+3.4** [+2.7, +4.1] (0.000) |
| 1 Sonnet + 7 GPT | **-2.5** [-3.5, -0.8] (0.013) | -2.9 [-8.6, +3.2] (0.363) | **+7.5** [+1.2, +14.0] (0.045) |
| 2 Sonnet + 6 GPT | **-3.7** [-5.9, -1.2] (0.018) | +2.2 [-3.9, +8.3] (0.513) | **+8.8** [+1.9, +15.5] (0.027) |
| 4 GPT + 4 Sonnet | -1.4 [-5.2, +2.6] (0.532) | +6.6 [+0.8, +12.4] (0.054) | **+7.5** [+3.2, +11.6] (0.003) |
| 2 GPT + 6 Sonnet | -0.2 [-4.4, +4.0] (0.914) | **+5.7** [+2.8, +8.5] (0.002) | +4.0 [+0.4, +7.6] (0.053) |
| 1 GPT + 7 Sonnet | +0.9 [-1.2, +3.0] (0.426) | +2.6 [+0.2, +4.8] (0.051) | -0.7 [-4.0, +2.4] (0.682) |
| 1 Gemini + 7 Sonnet | **+6.6** [+5.1, +8.0] (0.000) | **+5.2** [+2.4, +7.7] (0.002) | +1.1 [-1.4, +3.5] (0.402) |
| 2 Gemini + 6 Sonnet | **+6.1** [+3.7, +8.2] (0.000) | **+8.0** [+5.9, +10.0] (0.000) | +1.4 [-0.8, +3.6] (0.243) |
| 4 Gemini + 4 Sonnet | **+6.4** [+5.3, +7.3] (0.000) | **+6.8** [+5.4, +8.1] (0.000) | **+2.4** [+1.1, +3.6] (0.004) |
| 2 Sonnet + 6 Gemini | **+3.8** [+3.5, +4.1] (0.000) | **+4.0** [+3.4, +4.5] (0.000) | **+1.6** [+1.0, +2.2] (0.001) |
| 1 Sonnet + 7 Gemini | **+1.9** [+1.8, +2.1] (0.000) | **+2.0** [+1.8, +2.3] (0.000) | **+0.7** [+0.4, +1.0] (0.001) |

## Interaction: myth margin minus game-only margin (`interaction.csv`)

| Group | Game→myth [95% t-CI] (uncorr. p) | Myth→game [95% t-CI] (uncorr. p) |
|---|---|---|
| Sonnet + GPT (dyad) | **+10.3** [+1.4, +19.2] (0.026) | **+11.5** [+3.6, +19.5] (0.006) |
| Sonnet + Gemini (dyad) | +0.9 [-2.1, +3.8] (0.551) | +1.1 [-2.6, +4.7] (0.548) |
| Gemini + GPT (dyad) | **+24.6** [+20.4, +28.8] (0.000) | **+23.8** [+20.0, +27.6] (0.000) |
| 1 Gemini + 7 GPT | **+9.7** [+2.4, +17.0] (0.012) | **+15.4** [+8.6, +22.2] (0.000) |
| 2 Gemini + 6 GPT | **+11.9** [+3.3, +20.4] (0.010) | **+14.9** [+4.1, +25.8] (0.009) |
| 4 Gemini + 4 GPT | **+5.7** [+0.9, +10.6] (0.023) | **+7.2** [+3.0, +11.5] (0.002) |
| 2 GPT + 6 Gemini | **+3.0** [+0.9, +5.2] (0.008) | **+2.9** [+0.6, +5.1] (0.015) |
| 1 GPT + 7 Gemini | +0.7 [-0.9, +2.3] (0.382) | +0.4 [-1.2, +2.1] (0.576) |
| 1 Sonnet + 7 GPT | -0.4 [-7.2, +6.3] (0.899) | **+10.0** [+2.5, +17.5] (0.011) |
| 2 Sonnet + 6 GPT | +5.9 [-1.5, +13.2] (0.110) | **+12.6** [+4.5, +20.6] (0.004) |
| 4 GPT + 4 Sonnet | **+8.0** [+0.2, +15.8] (0.046) | **+8.9** [+2.5, +15.2] (0.008) |
| 2 GPT + 6 Sonnet | **+5.9** [+0.2, +11.7] (0.045) | +4.2 [-1.9, +10.4] (0.170) |
| 1 GPT + 7 Sonnet | +1.7 [-1.8, +5.1] (0.330) | -1.7 [-5.9, +2.6] (0.431) |
| 1 Gemini + 7 Sonnet | -1.4 [-4.8, +1.9] (0.387) | **-5.5** [-8.7, -2.4] (0.001) |
| 2 Gemini + 6 Sonnet | +1.9 [-1.4, +5.3] (0.253) | **-4.7** [-8.2, -1.2] (0.010) |
| 4 Gemini + 4 Sonnet | +0.4 [-1.4, +2.3] (0.641) | **-4.0** [-5.8, -2.2] (0.000) |
| 2 Sonnet + 6 Gemini | +0.2 [-0.5, +0.9] (0.581) | **-2.2** [-3.0, -1.5] (0.000) |
| 1 Sonnet + 7 Gemini | +0.1 [-0.2, +0.4] (0.578) | **-1.2** [-1.6, -0.8] (0.000) |
