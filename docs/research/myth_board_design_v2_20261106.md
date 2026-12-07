# Myth board condition, design v2 (2026-11-06)

## Decision 2026-11-07: run 10 board runs only

Ivar's call after reading the review-driven design below: **10 runs of the board condition, nothing else for now.**

- GPT-5 Nano, 8 agents, informed negative-only noise, 10 rounds, `september8_gpt` settings, as the baseline sets.
- 5 game→myth + 5 myth→game, seeds matched to baseline replicates 0-4 (`negative_only_reasoning_rerun_population_{game_myth,myth_game}_gpt_n5`), so each board run has a seed twin on disk.
- Comparison: these 10 vs the 20 existing partner-myth baselines (reps 0-9). No partner-myth rerun, no foreign-board control, no last-round arm, no game-only drift runs, no Sonnet cell, no replay probe.
- Still required code (the condition cannot run without it): a Nano myth template with the `{myth_board}` slot; the board injected into the game prompt once via the `memory_prompt` hook (not kept in memory, which stacks snapshots); per-replicate shuffle; one config set; a launcher asserting seeds equal the baseline twin.
- Cost: 1 smoke run + 10 runs ≈ $6 (≈ €6). Grant left €594 before this.
- Reads as a pilot: baseline spread ≈ 8 points, so only a difference of roughly 8-10 points or more is distinguishable with 5 per order. Baselines date from Sep/Oct, so a shift may also be provider drift; say so in the write-up.

The full review-driven design is kept below for when the pilot justifies more runs.

---

Revised after four independent reviews of v1 (two Codex gpt-6-astra at xhigh, two Claude Fable 5.1; one methodology and one implementation lens each). Raw reviews: scratchpad `codex_method_review.md`, `codex_impl_review.md`, and the two Fable reports in the session transcript. v1 is `board_design_v1.md` in the same scratchpad.

All four reviewers said **run with changes**; none said run as is. Two findings were unanimous blockers.

## What v1 got wrong

1. **"Keep the board in chat memory for that round" cannot be done.** Chat memory is a sliding window of the last 6 exchanges (`memory_capacity: 6`, config/experiments_noisy.yaml:1167; `Agent._truncate_messages`, src/agents.py:83-88), and under `memory_primary` both game and myth calls are remembered. A remembered board stays for the next 6 calls, so a round-r decision would see three or four overlapping boards (~60-72k tokens at round 10, each myth repeated up to 4 times). Verified on the rep05 twins: a round-5 game call already holds 14 messages. Cost would be ~4.1-4.6M extra input tokens per run, not 1.6M.
2. **The baseline template has no `{myth_board}` placeholder** and MythWriter refuses to run without one (src/myth_writer.py:181-182). `myth_board` is read from the game_params block, not the set (experiments/run_noisy_batch.py:351-352). The board template exists only in the generated frontier config (scripts/build_frontier_rerun_config.py:131-138).
3. **n=10 per order has ~20-35% power at a 5-point effect.** Baseline spread from the 20 Nano finals (mean of 8 agents' final balances): game only 25.25 (±0.44); game→myth 38.99 (±7.48); myth→game 45.33 (±8.85). Seed-paired correlation is only r≈0.29, so a paired difference has sd ≈ 8.5-11. The compound rule (≥7/10 pairs and mean ≥5, in both orders) has 19-22% power at δ=5.
4. **Historical baseline A is not exchangeable with new runs.** Two drift re-runs cannot detect a 5-8 point drift at sd 8.
5. **Neutral-prose padding is not inert** (register, no cooperation vocabulary), and the repo's filler pool is 13.5k characters against an 86k-character round-10 board.
6. **The design bundles audience, quantity, persistence and common knowledge.** Without a last-round-only board no persistence claim is possible; common knowledge is not identified by identical inputs at all.
7. Smaller: pooled n=10 medians are 39.75 / 47.0 (v1 said 39.5 / 47.5); arm A's prompt holds the partner myth only, the own myth comes from memory; one game call per agent per round, not two; the model pin is the alias `gpt-5-nano`, the snapshot `gpt-5-nano-2025-08-07` is only observed in `usage.response_model`; the word-adoption scripts assume one shown parent and same-run "unseen" nulls, which a board breaks.

## Design v2

**Question (narrowed).** Does replacing partner-only myth exchange with a shared archive that every agent reads change cooperation in GPT-5 Nano populations, and if so, is it the archive's history or just that everyone reads everyone?

Setup unchanged: GPT-5 Nano, 8 agents, informed negative-only noise, 10 rounds, reasoning high (`september8_gpt`), both task orders, seed-paired across arms (protocol seed = 202608250 + replicate; verified to reproduce all 20 baseline pairings and noise draws).

| Arm | Myth prompt | Game decision call | Runs (both orders) |
|---|---|---|---|
| A. Partner myth, **rerun now** | own last myth (memory) + last partner's myth | 3-round window, as today | 40 (reps 0-19) |
| B. Persistent board | all myths rounds 1..r−1, anonymous, shuffled per replicate × round | the same board **injected into the game prompt once**, not remembered (`memory_prompt` hook, src/agents.py:218-223; beside the stateless hook at src/simulation.py:794-799) | 40 |
| C. Foreign board (control) | a board of the same size built from the same rounds of a **different run** of the same order (seed-paired A twin, rep k+1 mod 20) | injected the same way | 40 |
| W. Last-round board | only the 8 myths of round r−1 | injected the same way | 40 |
| G. Game only, drift check | none | none | 4 |

Contrasts, all paired within seed and blocked by task order:
- B − C: group-specific information on the board, over and above "reading many myths of this register".
- B − W: persistence (history beyond the last round).
- W − A: audience and quantity (everyone's last myths vs one partner's).
- B − A: the whole package, descriptive.
- G: Nano game-only is locked at 25.00 (±0.44), so four runs detect provider drift sharply. Old A (reps 0-9) vs new A is the second drift check.

Why a foreign board instead of neutral prose: it matches tokens, count, register, cooperation vocabulary and the "many myths" cue, and differs only in whether the myths came from this population. It is the rewiring null the repo already uses for word transmission (scripts/analyze_meme_transmission_null.py). No filler corpus or tokenizer is needed. A small neutral-prose arm (5 per order) can be added as exploratory if Aron wants the pure context-length check.

**Primary outcome.** Mean final resources across the 8 agents per run (actual `balances`, = 25 + 10 × mean send at the population level). One observation per run. Pre-registered test: paired mean difference, order as block (40 pairs per contrast), two-sided paired t or seed permutation, 95% CI; smallest effect of interest ±5 points. On a null: CI within ±5 → "equivalent", CI straddles → "inconclusive", never "no effect". Power at δ=5 with 40 pairs: ~50-70%; at δ=8: >85%. Label the result a pilot if n stays at 10 per order.

**Secondary outcomes.** Mean send per decision over exposed rounds only (myth→game from round 2, game→myth from round 3); round the population leaves the zero lock (first population mean send > 0.5); uptake of content from non-partners and of content older than the memory window, normalised for exposure and tested against the foreign-board arm as placebo; within-round myth similarity and length as descriptive checks. Drop "sends to first-round partner".

**Mechanism probe, ~$5.** Replay ~200 logged game decisions from B runs with the injected board removed (exact `messages_sent`, as the self-anchor replay did) and re-sample. The send difference is the direct board→decision route.

**Code changes (ordered).**
1. src/myth_writer.py: new kinds `persistent_game`, `foreign_game`, `lastround_game` in `VALID_MYTH_BOARDS`; `board_seed` constructor argument (from `combo["replicate_id"]` in `build_noisy_protocol`, experiments/run_noisy_batch.py:519-526, not from run_metadata which is set after the run); shuffle `myth-board-v2|{board_seed}|{round}` for new kinds only; `_record_myth_exposure` records the kind and source run; `game_board_block(agent_id, turn, sim_data)`; foreign kind reads a frozen per-replicate source final (hash recorded). Legacy `persistent` behaviour and tests untouched.
2. src/simulation.py: when the writer's board is a `_game` kind and turn > 1, send `prompt + block`, pass `memory_prompt=prompt` on the first call and on the retry; store the exposure under `round_entry["board_in_game"]`; refuse forced defector responses (no `memory_prompt` path in `scripted_response`).
3. src/experiment_condition.py: record board kind, board_seed, source-run hash.
4. config/experiments_noisy.yaml: template `myth_writing_later_rounds_board_memory_primary` (= BOARD_TEMPLATE text, for comparability with the frontier pilot) and a last-round variant; game_params blocks `noisy8_crossmodel_negative_twotask_{board,foreign,lastround}_r3` = twotask_r3 + `myth_board`; sets for A-rerun, B, C, W, G inheriting the gpt_n5 anchors with `game_params_list`, `myth_prompt_arms` (new ids) and `replicate_ids` overridden; explicit snapshot model key `gpt-5-nano-2025-08-07` for new runs (src/llm_settings.py:124), declared in the comparison audit.
5. tests/test_myth_board.py: game `messages_sent` contains the board and the remembered prompt does not, both orders; round-10 request size; per-replicate shuffles differ; foreign board size equals the real board's at that round; legacy persistent unchanged.
6. scripts/run_nano_myth_board.py modelled on run_table1_n10_extension.py: plan asserts seeds **equal** the baseline twin and that `comparison_inputs` differ only in `game_params.myth_board` and the myth template; audit checks `usage.response_model`, board size per round, output tokens per call against baseline (output is 95% of cost; longer context may raise reasoning tokens); checkpointing is effectively off (`checkpoint_every: 10`), so a crash restarts the run.
7. Analyses: board-aware exposure extraction (`board_items`) and cross-run nulls for word adoption (analyses/linguistic_corpus.py:144-152, analyses/linguistic_uptake.py); budget as analysis work.
8. Dry run → pilot 2 runs per new arm, reading per-call input and output tokens → batch (≤8 workers; 64 simultaneous myth requests).

**Cost (Nano, $0.45 baseline per run from receipts, +$0.09 per injected-board run).**

| Stage | Runs | USD |
|---|---|---|
| Pilot (B, C, W) | 6 | 3.5 |
| A rerun | 40 | 18 |
| B persistent board | 40 | 22 |
| C foreign board | 40 | 22 |
| W last-round board | 40 | 20 |
| G game-only drift | 4 | 2 |
| Replay probe | — | 5 |
| **Total** | **170** | **≈ 93 (≈ €83)** |

Minimum defensible subset if budget must be cut: A rerun + B + C at n=20/order, plus G: ≈ $64. Dropping W removes any persistence claim.

**Optional, recommended by one reviewer:** a Sonnet 4.5 game→myth cell (headroom 19, sd 3.2, reads myths 60/60 in close reading, MDE ≈ 3.6 at n=10) with the bounded W board and foreign control: 10 W + 10 C + 10 A ≈ $55-65. Answers the objection "you tested the board on the one model that ignores myth text". Grand total with it ≈ $150-160, under the $200 gate; grant left €594 before this.

**Claim the result can support.** "An imposed synchronous shared archive of myths changes / does not change Nano population cooperation relative to partner exchange, and the change is / is not attributable to group-specific history rather than to reading many myths." Not: spontaneous coordination, durable culture, or common knowledge.

**Still open for the call with Aron:** n (20 per order recommended), whether to add the Sonnet cell, whether to keep W, placement in the arXiv version.
