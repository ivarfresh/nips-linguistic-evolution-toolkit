# Paper moral analyses rerun with the v2 judge labels (2026-12-11)

> **Update, 2026-12-11 evening.** Qwen has finished (16,654 of 16,799 myths coded; 145 failed calls).
> The full-corpus Qwen and judges-agree columns are now in `rerun/claims_table.csv` and replace the partial
> ones discussed below. The within-player null, the placebo result and the flat Gemini share all hold
> with Qwen. The "Qwen status" text below is kept as history.
>
> **Wording.** The placebo contrast shows that copying was *not detected*, not that it is absent. Only about
> 37% of shown/placebo pairs carry different labels, and an exploratory simulation puts 80% power at
> roughly 10% exact label copying.

**Headline:** with the new GLM field-based labels, the paper's central moral claim still holds. Within a player, a myth's moral, whether the player read it or wrote it, does not predict the next transfer or return. The new labels also show that the "send" amount a myth recommends does not predict it either. One claim fails: Gemini 3.7 Flash's drop in generous morals (0.59 to 0.38) does not appear under v2. All 160 all-Gemini population myths are generous in both round 1 and round 10, and nearly all recommend sending everything. That fits Gemini's own play: it sends $5 every time. So the paper's example of "a moral is a poor guide to its author's play" now points the other way. The label-share numbers in the supplement change a lot, because v2 defines the labels differently (a myth that says "send part" now counts as cautious). Those numbers need rewriting, not a comparison with the old ones.

- Corpus: September n = 10, 16,800 myth slots (data/analysis/linguistic_n10_20261001/myths.csv).
- v2 GLM (`n10__glm__k0.csv`): 16,799 rows, 16,796 status ok. 16,482 have a derived label; the other 314 are unclear or make no recommendation.
- v2 Qwen had **not finished**. It writes its CSV only at the end. At 14:41 the log showed 3,500 of 16,799 calls, so these runs read its response cache instead (`--from-cache qwen`). That gave 3,707 labelled myths:
  - nearly all 2,400 dyad myths;
  - 1,204 of the 4,800 mixed-population game→myth myths;
  - about 45 myths in each other population cell.

  So `v2_qwen_partial` and `v2_agree_partial` cannot test the placebo or the Gemini and population claims (see "Qwen status").
- No API calls were made. Script: `analyses/moral_judge_v2/rerun_moral_analyses.py`. Outputs: `docs/research/moral_judge_v2_20261211/rerun/<labels>/` plus `rerun/claims_table.csv`.

## Old numbers reproduce exactly

`--labels old_glm --check` compares 9 tables with the stored audit outputs (`docs/research/statistics_audit_20261123/section45/`) and with `docs/figures/linguistic_analysis_n10_20261001/moral_label_shares.csv`. All 9 pass, at rtol 1e-9. The tables are:

- placebo child table (14,634 pairs)
- paper rows
- placebo main table
- label regression (send and return)
- Figure 6 per-round table and overall means
- Gemini drift
- supplementary shares
- label shares

See `rerun/old_glm/check_vs_audit.txt`.

## Where each paper number comes from

| Paper number | Script (function) | Label input, column | Current value |
|---|---|---|---|
| 4.5: the next moral matches the shown myth's more than an unseen same-family myth's, +2.7 pp, p=0.015 (across families +1.6, p=0.13) | `analyses/moral_placebo.py` main(); pair rule from `moral_carryover.summary_measures` | `moral_labels_z-ai__glm-5.2.csv`, `label` (pairs filtered on `summary`) | +2.71 pp, p=0.0154 (35+/22−); across +1.60, p=0.125 |
| 4.5: shown minus placebo (the author's next myth) | same | same | within +0.8 [−1.7, 3.3], p=0.54; across −1.1 [−3.9, 1.5], p=0.67 |
| 4.5 / Figure 6 caption: within-player regression, shown generous vs fair −0.004, cautious +0.007 | `docs/research/statistics_audit_20261123/section45/reproduce.py` regression(), equal to `moral_carryover.carryover_models` (fe=agent, all settings) | same, `own_label`/`shown_label` built by `moral_carryover.decision_table` | −0.0042 [−0.021, 0.012]; +0.0070 [−0.031, 0.045]; 6,718 sends, 300 runs |
| 4.5: the author's own moral does not predict the author's next transfer | same regression, `own_label` terms | same | own generous +0.006, p=0.39; own cautious −0.023, p=0.30 |
| Figure 6 (`fig:moral-transfer`), pooled "read generous → send more" | `analyses/plot_moral_send_return_simple.py` main()/per_round() | same, `shown_label` | investor 0.746 / 0.678 / 0.596 (generous / fair / cautious), 260 runs |
| 4.5 and supplement: Gemini generous share 0.59 → 0.38 in all-Gemini populations | reproduce.py descriptive() | same, `label` | 95/160 → 61/160, pooled over task orders |
| Supplement `fig:morals`: generous 0.30 → 0.14, fair 0.64 → 0.80, cautious 0.06–0.09; cautious 11.5% / 6.0% / 0.1% | `moral_carryover.label_shares()` → `paper_figures_extra.py` pooled_shares()/supplement() | same | reproduced exactly |
| Methods / supplement / discussion: κ=0.53, 74.6% agreement | reproduce.py descriptive() | GLM vs DeepSeek on the **n5** corpus (`data/analysis/linguistic_20260923/`) | 6,354/8,519, κ=0.535 |
| Supplementary `fig:s-moral-transfer-frontier` (+0.003, −0.001) | reproduce.py regression() with the frontier dataset | `linguistic_frontier_20260930/moral_labels_z-ai__glm-5.2.csv` | **not rerun**: no v2 frontier labels |
| Supplementary `fig:moral-trajectories-send/return` | no source script in the repo; captions say five-replicate September data | — | **not rerun** |

The "rungs" and `noise_ceiling.csv` results in `docs/research/myth_predictors_20260930/judges/` are not cited anywhere in `overleaf-paper/overleaf-upload/*.tex`, and they use the n5 corpus. The field-level regressions below play their role here. The Welch/Holm interaction (`analyses/mixed_vs_average_interaction.py`) does not use moral labels, so the new labels cannot change it.

## Claim by claim

| Paper claim | Old (GLM-5.2) | v2 GLM | Verdict |
|---|---|---|---|
| Shown moral matched more than unseen, within family | +2.7 pp, p=0.015 | **+6.4 pp, p=1.3e-6** (50+/9−, 60 runs) | **changes**: stronger, and survives any Holm family |
| Same, across families | +1.6 pp, p=0.13 | +1.5 pp, p=0.36 | holds (no effect) |
| Shown vs placebo, within family | +0.8 [−1.7, 3.3], p=0.54 | +1.4 [−0.8, 3.8], p=0.34 | **holds**. The placebo also beats its own unseen baseline by +6.1 pp (p=0.0002), so the excess comes from shared play, not reading |
| Shown vs placebo, across families | −1.1 [−3.9, 1.5], p=0.67 | −0.9 [−4.5, 2.7], p=0.88 | holds |
| Pooled: readers of generous myths send more (generous / fair / cautious) | 0.746 / 0.678 / 0.596 | 0.741 / **0.727** / 0.622 | **changes**: generous ≈ fair now. Only cautious readers send less, and that gap is between players (bottom row of Figure 6 still overlaps) |
| Within player: shown generous vs fair (send) | −0.004 [−0.021, 0.012] | +0.001 [−0.023, 0.024] | holds |
| Within player: shown cautious vs fair (send) | +0.007 [−0.031, 0.045] | +0.009 [−0.014, 0.032] | holds |
| Author's own moral → own next send | gen +0.006 (p=0.39), caut −0.023 (p=0.30) | gen −0.007 (p=0.61), caut −0.011 (p=0.43) | holds |
| Returns, all four label terms | all p ≥ 0.24 | all p ≥ 0.22 | holds |
| Within player, **generous vs cautious** (the large contrast under v2; `regression_generous_vs_cautious.csv`) | shown send −0.011 (p=0.58), own send +0.028 (p=0.19); returns p ≥ 0.23 | shown send −0.008 [−0.033, 0.017] (p=0.51), own send +0.004 (p=0.78); returns p ≥ 0.19 | holds |
| Gemini generous share 0.59 → 0.38 (all-Gemini populations) | 0.59 → 0.38 (game→myth 0.53 → 0.20) | **1.00 → 1.00** (160/160 both rounds). `send` is "all" in 155/160 myths in round 1 and 160/160 in round 10; `conditionality` is "unconditional" 160/160 in both rounds. Only `return` narrows: "more than half" 31 → 0, "half" 129 → 160 | **reverses / disappears under v2**. The send recommendation never changes, and it matches Gemini's $5 sends, so "moral is a poor guide to its author's play" no longer holds for Gemini. The old drift may partly reflect a real narrowing to "return half", which v2 still counts as generous |
| Population shares, rounds 1 → 10 | gen 0.30 → 0.14, fair 0.64 → 0.80, caut 0.06–0.09 | gen 0.57 → 0.45, fair 0.08 → 0.14, caut 0.35–0.43 | **redefined**: generosity still declines, but into cautious and fair; fair is now rare |
| Cautious share GPT / Sonnet / Gemini (populations) | 11.5% / 6.0% / 0.1% | 64.3% / 34.5% / 0.4% | order holds, sizes redefined |
| Judge agreement | GLM vs DeepSeek, n5: 74.6%, κ=0.53 | GLM vs Qwen derived label, n10: 87.2%, κ=0.76; `send` field 85.9% (3,651 myths, mostly dyads, partial); calibration set κ=0.78 (`reliability_summary.md`) | needs new wording; different judges and corpus |

## Field-level checks (v2 GLM)

These test the `send` and `return` fields directly. They are more reliable than the derived label: calibration agreement with the leave-one-out majority is 0.91 for `send` and 0.83 for `return` (GLM, `reliability_summary.md`).

- **The recommended send amount does not move the reader's next send.**
  - Within player: +0.002 of the endowment per $1 the shown myth recommends, [−0.005, 0.009], 5,640 sends.
  - Same within the cleanest subset (8-agent myth→game, author not the current partner): +0.006 [−0.006, 0.018], 2,039 sends.
  - The player's own myth: +0.002 [−0.008, 0.011].
  - Pooled across players without player fixed effects: +0.037 per $1 [0.030, 0.044]. So the association sits between players, not within them, as the label analysis found.
- **Returns:** the shown myth's `return` field gives +0.024 return share per unit, [−0.004, 0.053], p=0.09. This is the only borderline estimate. The mapping is ad hoc: more_than_half 0.67, half 0.5, about_sent 0.33, less 0.17, none 0.
- **Placebo on the send field:**
  - The reader's next `send` field matches the shown myth's more than an unseen myth's (+3.8 pp, p=0.004).
  - It matches the author's *next* myth, which the reader never saw, even more: shown minus placebo is −5.3 pp [−8.6, −2.2] within family and −2.1 pp across families.
  - The placebo is one round later than the shown myth, so the round-matched difference-in-differences is the fairer comparison: −6.3 pp [−10.0, −2.8], p=0.003 within family; −2.3 pp, p=0.07 across.
  - So there is no sign that reading drives the match. It points to shared play and convergence over time instead.
- **No within-player field term is significant at raw p<0.05.** That covers investor and trustee, own and shown, and the send and return fields (`rerun/v2_glm/field_regression.csv`). The smallest p is 0.09, for the shown myth's return field. Every pooled (between-player) term is p<0.001.

## Caveats

1. **The labels mean something different now.** `derive_label` (`judge_fields.py:124`) maps send part/none, return less/none, or test-first to *cautious*, and only mirror/punish (or "send half") to *fair*. Shares and cautious percentages therefore cannot be compared with the old ones. "Be fair" is now the rarest category and is still the regression's reference level, which widens the CIs. The field regressions avoid that problem.
2. **Unlabelled myths.** v2 leaves 318 myths without a label (unclear or no recommendation). The shares above use labelled myths only. The placebo and regressions drop unlabelled pairs: 3,900 of 4,090 main pairs remain, and 6,476 of 6,718 sends.
3. **The moral-summary cosine placebo does not change.** The script keeps the old one-sentence summaries, which keeps the pair set and embeddings fixed, so `moral_cos` is the same under every label source.
4. **Qwen status.** The `n10__qwen__k0.csv` run had made 3,500 of 16,799 calls at 14:41 ($2.70 billed). At that pace it needs about 3 more hours. It will probably hit its $11.50 budget stop at roughly 90% of the myths. The partial columns in `rerun/claims_table.csv` (`v2_qwen_partial`, `v2_agree_partial`) cover dyads almost fully and populations hardly at all (coverage in `rerun/v2_qwen_partial/coverage.csv`). Their regressions agree with the null, but read nothing into their Gemini and population rows. When the CSV lands, rerun:
   - `python3 analyses/moral_judge_v2/rerun_moral_analyses.py --labels v2_qwen`
   - `python3 analyses/moral_judge_v2/rerun_moral_analyses.py --labels v2_agree`
   - `python3 analyses/moral_judge_v2/rerun_moral_analyses.py --summarize`
5. **Not covered:** frontier labels (no v2 run), and the 14,400 new November population myths. Their v2 labels exist, but the paper's moral analyses do not use them yet. Extending the analyses to them needs the `linguistic_full_20261210` decisions and pair tables.
6. **Text that needs updating:**
   - the `\CHECK` at `4_results.tex:48`
   - the 2.7 pp and Gemini sentences at `4_results.tex:139–141`
   - the κ sentence in `3_methods.tex:73` and `5_discussion.tex:49`
   - the supplement Myth morals paragraph and its judge description
   - Figure 6 and the label-share figure, regenerated for v2: `rerun/v2_glm/send_return_by_shown_moral.png` and `moral_label_shares_notitle.png`

Every p value above is raw and two-sided. Placebo p values use a Wilcoxon test over run means; regressions use run-clustered normal errors, as in the paper.
