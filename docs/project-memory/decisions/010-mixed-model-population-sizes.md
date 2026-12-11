# D010 — Test mixed models in dyads and populations

- Recorded / last verified: 2026-09-16 / 2026-09-18
- Decision status: dyad stage complete (three compositions, six replicates per cell); eight-agent contagion ladder complete (90/90, 2026-09-18).
- Scope: heterogeneous interactions at both population sizes; dyads Sonnet/GPT, Sonnet/Gemini, Gemini/GPT (complete); eight-agent ladder 1/2/4 Gemini among GPT and 1/2/4 GPT among Sonnet (complete).
- Decision authority: Ivar, authored instructions in the 2026-09-16 Codex session and the 2026-09-17 Claude session.
- Implementation status: per-agent pinned request plans and `agent_models` sets (commit `620ce8b3`); dyad launcher `scripts/run_mixed_model_dyads.py`; population launcher `scripts/run_mixed_model_populations.py` using the existing balanced rotation, so no cross-family pairing mode was built.

## Decision and rationale

The mixed-model experiment must include both fixed two-agent dyads and rotating
eight-agent populations. This supersedes the assistant proposal to run the dyad
comparison first and leave the 4+4 population as a later extension.

Current selected compositions are Sonnet/GPT and Sonnet/Gemini for dyads,
and four Sonnet plus four GPT or four Sonnet plus four Gemini for populations.
Use `game`, `game_myth`, and `myth_game`, with five replicate runs. Homogeneous
simulations are excluded. Existing Sonnet 4.5, GPT-5 Nano and Gemini 3.7 Flash
profiles are the contextual interpretation of the model names.

On September 17 Ivar explicitly selected cross-family-only game pairing.
Each eight-agent encounter must contain one Sonnet and one GPT/Gemini agent,
with partners rotating within the opposite-family group. Same-family game
encounters are excluded. This pairing restriction does not add calls.

Later on September 17 Ivar set the dyad replicate count to six per
composition/task-order cell so that each family sends first in three
replicates (Agent_1 sends in odd rounds; Sonnet is Agent_1 in replicates
0/2/4, the other family in 1/3/5), and chose to run the two-agent stage first
and look at its results before the eight-agent stage. The dyad stage is
therefore 2 compositions × 3 task orders × 6 replicates = 36 runs; the
eight-agent stage stays at 2 compositions × 3 task orders × 5 replicates = 30
runs, not yet scheduled. Total planned: 66 runs.

Everything except the models is copied from the September informed-noise
control cells (`negative_only_reasoning_rerun_dyad_*`, base game params, no
forced defectors): prompts, request profiles, noise, memory, seeds, retry
policy. The launcher proves this equality of comparison inputs before any
paid call. Replicate 5 uses protocol seed 202608250 + 5, which no September
run used.

**Explicit rationale:** game interaction between heterogeneous models from
different families. **Inferred design value:** the two population sizes answer different
questions. Dyads isolate direct cross-model coordination; populations test
whether mixed-model behavior persists across changing partners and locally
transmitted text. Treat that interpretation as inferred until the team states
the intended contrast.

## Evidence

- Primary source, 2026-09-17 authored instructions in the Claude session: "make it 6 runs per task order so that agent families can both have 3 replicates" and "Maybe we could just start with the 2-agent version and see what results that give us?"
- Run plan and per-provider budget: [mixed_model_run_plan_2026-09-17.md](../../research/mixed_model_run_plan_2026-09-17.md); implementation commit `620ce8b3`; smoke receipt `data/json/noise_experiments/mixed_model_dyads_20260917/smoke_receipt.json` (2/2 finals, each agent's calls carry its own provider's pinned settings).
- Primary source, 2026-09-17 authored reply in this Codex conversation: "yes cross-family only. how much would this cost?"
- Primary source: Ivar's authored correction in the 2026-09-16 Codex session: "the mixed model experiment should be for both 2-agent and 8-agent scenarios."
- Subsequent authored instruction in the same session: "if its just number of replicate runs, then just do 5"; for eight agents, "one variant with 4 claude sonnet models and 4 gpt models and one variant with 4 sonnet models and 4 gemini models." Earlier assistant records overinterpreted this as approval of homogeneous dyad controls.
- Composition correction: "the point of mixed model simulation is that it is game interaction between heterogenous models; models from different families; i.e. gpt and claude, claude and gemini". This supersedes the homogeneous dyad entries in earlier assistant matrices.
- Task-order correction in the same session: "what about just game, game_myth and myth_game?" The assistant had incorrectly carried a shared-prose arm from its earlier proposal into the selected design.
- Updated planning description: [mixed-model experiment](../../research/next_cooperation_experiments.md#5-does-shared-culture-bridge-models-with-incompatible-starting-policies).
- Current implementation boundary: [`run_simulation`](../../../src/simulation.py) creates one client and assigns the same model to every agent.

## Chronology and supersession

The September 14 design review proposed a 144-run dyad screen and described a
4+4 population as a later extension. This decision changes the required scope:
both population sizes belong in the mixed-model experiment. It does not revive
the rejected generic 270-run all-pair/task/noise sweep.

The subsequent five-replicate and Sonnet-mixture selection supersedes both the
216-run planning matrix and the assistant's later 48-run pilot suggestion.

Ivar then clarified that the three arms are the existing task orders `game`,
`game_myth` and `myth_game`. Shared prose was an assistant-introduced assumption,
not a user-selected treatment. At that stage the assistant still listed 120 runs.
The subsequent rejection of homogeneous dyads supersedes that matrix and its
claim of full user approval.

On September 17 the dyad stage was frozen and launched (36 runs) after the
six-replicate and dyads-first instructions; the earlier "five total
replicates, 60 runs" interpretation is superseded for dyads.

On 2026-09-18 Ivar added a third dyad composition, Gemini/GPT (18 runs,
same protocol), completed the same day. The dyad stage completed 54/54
validated finals on 2026-09-17/18
(`completion_receipt.json`, $14.70). Result summary and disclosures (one
format-failure resample, four interrupted-run resamples):
[results README](../../figures/mixed_model_dyads_20260917/README.md).

On 2026-09-18, after reviewing the dyad results, Ivar approved the assistant's
proposed eight-agent contagion ladder in place of the 4+4 cross-family-only
design ("just run this"). Six compositions under the unchanged September
population protocol (balanced rotating pairing, hidden names, co-player history
3, no defectors): 1, 2 or 4 Gemini agents among GPT agents and 1, 2 or 4 GPT
agents among Sonnet agents, the minority family in the lowest agent ids; task
orders game, game→myth, myth→game; five replicates; 90 runs. Preflight estimate
$103 at standard rates ($124 with allowance). **Explicit rationale (assistant,
accepted):** the dyads showed every family's sending tracks its partner, so the
population question is whether one agent's behaviour spreads through rotation;
1+7 isolates a single seed, the ladder shows scaling, and the unchanged
scheduler keeps models the only change from the September populations. This
supersedes the 4+4 cross-family-only plan of 2026-09-17; that design was never
implemented or run.

The ladder completed 90/90 validated finals on 2026-09-18 ($104.51; two
format-failure resamples, one 8-worker false start and one credit-exhaustion
interruption disclosed): [ladder README](../../figures/mixed_model_populations_20260918/README.md).

On 2026-09-22 the team meeting (Edward Hughes, Arabella Sinclair, Ivar;
computer-generated transcript, 00:29:11–00:32:09) reviewed the dyad and
ladder results. **Proposed (Edward), not launched:** repeat the mixed-model
dyads on the frontier models of D011, budget permitting, because the mixed
condition showed the strongest effect and has more headroom; an old-plus-new
mixture (Ivar's suggestion) was set aside. **Agreed:** the mixed-model figures
lead the paper; the current dyad figure duplicates Sonnet/Gemini and is to be
rebuilt as the six unique pairings; a per-model behaviour split of each dyad
(Arabella) and a linguistic/norm-alignment analysis of the mixed runs are the
next analyses. Source register: [sources/README.md](../sources/README.md).

On 2026-09-28 Ivar asked for "the mixed model simulation with the new frontier models,
with 2 gemini 3 gpt and 3 claude" (Claude session, user instruction). This executes a
frontier mixed run in a different shape from Edward's 2026-09-22 proposal (frontier
mixed **dyads**): one three-family eight-agent composition, Agent_1–2 Gemini 3.1 Pro,
Agent_3–5 GPT-6 Sol, Agent_6–8 Opus 5.5, each at its D011 frontier profile, unchanged
September population protocol, game / game→myth / myth→game × replicates 0–4. No
frontier mixed dyads were run. Launcher `scripts/run_frontier_mixed_populations.py`,
sets generated by `scripts/build_frontier_rerun_config.py`. The balanced schedule is
fixed per replicate; over five replicates the family-pair counts (Opus–Sol 63,
Gemini–Sol 43, Gemini–Opus 39, Opus–Opus 24, Sol–Sol 22, Gemini–Gemini 9) are close
to random pairing; the schedule does not depend on model assignment. **Result (descriptive, n=5; 15/15 audited finals, $31.03):** the mixed
population sits at the ceiling; the only visible shift is Opus 5.5 in game-only play
(send 4.79 vs 4.47 among its own kind). There is no sign of partner-specific sending (4.73 to other
families, 4.92 to Opus); Opus opens similarly and reaches $5 sooner (rounds 2–5: 4.80 vs
4.13). With a myth task the difference disappears. Because no frontier family defects, this design can show pull-up
but not contagion of defection. See
[the update README](../../figures/frontier_update_20260928/README.md).

On 2026-09-28, later the same day, Ivar made the 2026-09-18 trio the main frontier set
(D011) and asked for "the frontier dyads and the mixed frontier model with these models.
Use a mix of 2/3/3 for gemini 3.1 pro, Opus 5 and GPT 5.6 sol respectively" (Claude
session, user instruction). This covers Edward's email item (C), "a frontier models version
of Figure 7". **Configured (checked by Ivar before launch):**
- dyads: Opus 5/Sol, Opus 5/Gemini and Gemini/Sol, copying the September mixed-dyad design
  (the first-named family sends first in replicates 0/2/4, the reversed pair in 1/3/5); 3
  pairings × 3 task orders × 6 replicates = 54 runs;
- population: Agent_1–2 Gemini 3.1 Pro, Agent_3–5 Opus 5, Agent_6–8 GPT-5.6 Sol, balanced
  rotation, 3 task orders × 5 replicates = 15 runs;
- every agent at its D011 profile; launcher `scripts/run_frontier_main_mixed.py`
  (plan-time check of all non-model inputs against the September controls); output
  `frontier_mixed_main_20260928`; estimate $73.47 at standard rates.
The earlier 2/3/3 run with Opus 5.5 and GPT-6 Sol belongs to the frontier update set.
**Executed 2026-09-28 (Ivar's "go" after reviewing the config): 69/69 audited finals, $73.18**
(two dyads quarantined for a Gemini `RemoteDisconnected` and resampled under the same seeds;
a first 6-worker launch was cancelled to restart at 20 workers). **Result (descriptive,
n=5–6):** GPT-5.6 Sol sends more with either partner than among its own kind
(8-agent game-only send 4.73 vs 3.81); Gemini sends less only in game-only dyads (3.83 with
Sol, 4.15 with Opus 5, vs 4.88; its drop exceeds Sol's rise there, as in September); in
game-only dyads with Sol the outcome tracks the round-1 sender (partner first 74.4 ±0.7;
Sol first, opening $2.50–3, 56.2 ±5.1; first sender and seed block not separated), with no
such difference in the two-task orders; myth → game puts every mixed pair at 74.3–75.0. See [the results README](../../figures/frontier_main_mixed_20260928/README.md).

**2026-10-01 — Table 1 extended to n = 10 (Ivar: "run this", after a cost check; executed).**
216 runs add replicates 5–9 to the September single-model dyad and 8-agent controls
(no-defector condition only) and the contagion ladder, and 6–9 to the mixed dyads, so every
cell of `tab:mixed-vs-average` has 10 runs. Each `*ext` set equals its original except the
replicate id (plan-time check; seeds continue the original sequence); launcher
`scripts/run_table1_n10_extension.py`; audit 216/216, $179.25 at standard rates. Eight mixed
game→myth dyads were quarantined for a Gemini HTTP 503/timeout before an in-run retry and
resampled under the same seed; one 8-agent Sonnet run was rerun after a role-key error.
**Result:** 16 of 27 cells differ from the composition-weighted mean of their parts at
uncorrected Welch p < 0.05 (11 after Holm), against 13 / 7 at n = 5–6; the direction of every
claim is unchanged (game-only mixes with GPT below their parts, mixes with a myth channel
above). Word adoption and moral carryover reproduce at n = 10 (`september_n10` dataset). See
[the n = 10 README](../../figures/mixed_vs_average_n10_20261001/README.md).

**2026-12-10 — Mixed-vs-average and interaction tests extended to all 18 compositions (Ivar: "ok can we run this now?", no API spend).**
`analyses/mixed_vs_average_full.py` pools the 180 dyads from `mixed_vs_average_n10_20261001/`
with all 540 eight-agent population runs from `population_ladder_full_20261127/` (the 3 dyads
plus all 15 mixed two-family populations, n = 10 per cell, 720 runs total) using the unchanged
Welch contrast and Holm adjustment.
**Result:** across all 54 cells, 39/54 differ at uncorrected Welch p < 0.05 (27/54 after Holm);
in the 36 myth cells, 34/36 exceed the weighted mean of their parts (25 uncorrected, 16 Holm).
For the myth-minus-game-only interaction (36 cells), 28/36 are positive and 7/36 are
Holm-significant: 3 positive (`Gemini + GPT` dyad in both myth orders and `1 Gemini + 7 GPT`
`myth→game`) and 4 negative (`Gemini + Sonnet` `myth→game` splits, where game-only mixes already
sit near ceiling while `8 Sonnet` rises in `myth→game`). See
[the full-ladder mixed-vs-average README](../../figures/mixed_vs_average_full_20261210/README.md).

**2026-12-10 — Word adoption, placebo, markers, style drift, and PCA/768-d convergence extended to all 15 populations (Ivar: "ok yeah do it all please.", no API spend).**
`analyses/linguistic_full_ladder.py` pools the 300 myth-bearing runs of `september_n10` with the
180 myth-bearing November completion runs from `../nips-worktrees/fig3-population-completion`
(480 myth runs total, 31,200 myths, 31,199 valid ≥20 words; local `all-mpnet-base-v2`; moral-judge
round-1 scatter omitted since the 180 November runs lack moral labels).
**Result:** word adoption beats unseen myths in all 5 settings (1.34–2.41×, Holm p ≤ 5.3e-46; 8-agent
other-family 278/300 runs) and beats the future-myth placebo in all 5 settings (1.13–1.26×, Holm
p ≤ 2.2e-5; 8-agent other-family 232/300); all 12 size × child × marker pairs show positive specific
uptake (p ≤ 0.004); style classifier held-out accuracy 1.000; and in 768-d cosine space, all 3 family
pairs (now including `Sonnet–Gemini` at 8 agents, n = 50 mixed runs per pair) end closer in mixed
runs than single-model runs at round 10 across both task orders. See
[the full linguistic README](../../figures/linguistic_analysis_full_20261210/README.md) and
[the full convergence-map README](../../figures/myth_convergence_map_full_20261210/README.md).

**2026-12-11 — Holm multiple-testing adjustment omitted from paper-facing tables and figures (Ivar: "yes, do it all please and push to git", no API spend).**
`analyses/mixed_vs_average_full.py`, `analyses/linguistic_full_ladder.py`, `analyses/linguistic_uptake.py`,
`analyses/plot_word_adoption_panel.py`, `analyses/plot_no_self_line_dyads.py`, and
`analyses/no_self_line_word_sources.py` were updated to report 95% confidence intervals and
uncorrected two-sided p-values (Welch / paired Wilcoxon) in paper-facing LaTeX tables, READMEs,
and figure annotations instead of Holm-adjusted p-values; legacy `holm()` helpers remain intact
for audit/reproduction compatibility. Outputs and provenance manifests under
`docs/figures/mixed_vs_average_full_20261210/`, `docs/figures/linguistic_analysis_full_20261210/`,
`docs/figures/myth_convergence_map_full_20261210/`, and `docs/research/no_self_line_dyads_20261127/`
were regenerated: mixed-vs-average has 39/54 cells (25/36 myth cells) at uncorrected Welch `p < 0.05`,
interaction has 22/36 cells (17 positive, 5 negative in `Gemini + Sonnet` `myth→game`), word adoption
has uncorrected `p ≤ 2.70e-11` vs. unseen and `p ≤ 2.16e-5` vs. placebo, and no-self-line dyad
word-sources has uncorrected `p ≤ 0.002`. Overleaf `.tex` prose/captions still require matching
edits on Overleaf (the live manuscript is hosted there).

## Unresolved / next evidence

Which family's myth text moved which agent in the mixed myth conditions is
not separated; the lone-GPT-among-Sonnets cooperation (game-only) and the
dose threshold for Gemini seeding are n=5 descriptive results. Same-family
encounters occur by design (balanced scheduler) and are recorded per game.
Any use of existing homogeneous
population controls requires explicit compatibility checks; the selected
population arms alone do not isolate a mixing effect from model composition.
Only final full-state JSONs will count as completed runs.
