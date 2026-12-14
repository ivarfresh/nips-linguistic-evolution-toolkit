# No-memory Opus 5 + GPT-5.6 Sol dyads (2026-12-14)

**Question.** With memory, agents lean on their own history. Does that crowd out the
myths? If so, removing memory should make agents (1) borrow more words from the partner's
myth and (2) act more in line with their myth's moral on the next move.

**Answer: no on both counts.** Without memory, partner-specific word borrowing *falls*
(5.0 → 1.4 points above chance), and the moral → next-move link is no stronger. The morals
themselves change: they shift from "return more than half" to "return half".

## Design

18 runs, $7.92 (`run_receipt.json`). Each run is the exact twin of one 2026-09-28
main-frontier mixed dyad (same replicate, same noise draws, same model settings). Only memory
changes:

- no chat memory: every call is the system prompt plus one user message;
- game prompts state last round's sent / received / returned and the balance;
- myth prompt: the partner's previous myth plus a one-line summary of the agent's previous
  game round. The agent's own previous myth and "use your previous myth as inspiration" are
  removed;
- game calls in myth orders still show the agent's own latest myth and the partner's myth,
  so a moral can reach the next send.

3 task orders × 6 replicates; Opus sends first in replicates 0/2/4, Sol in 1/3/5.
Config: `scripts/build_frontier_stateless_dyads_config.py`; launcher:
`scripts/run_frontier_stateless_dyads.py`. The launcher checks that each run differs from its
twin only in those settings.

## Results (n = 6 runs per task order; mean (±std) over runs)

**Play barely moves.** Sends sit near the $5 ceiling in both versions.

| task order | mean send, memory | mean send, no memory |
|---|---|---|
| game only | 4.12 (±0.92) | 3.88 (±0.30) |
| game → myth | 4.59 (±0.23) | 4.79 (±0.14) |
| myth → game | 5.00 (±0.00) | 4.79 (±0.21) |

**Figures** (`analyses/frontier_stateless_dyads_figures.py`): `docs/figures/frontier_stateless_dyads_20261214/resources_boxplots.png`
(final resources per agent, one dot per run) and `send_per_round.png` (send fraction per round, mean ± 1 sd).
Resources, mean (±std): game only 66.2 (±9.2) → 63.8 (±3.0); game → myth 70.9 (±2.3) → 72.9 (±1.4);
myth → game 75.0 (±0.0) → 72.9 (±2.1). Round by round, game-only play without memory opens at a full send and
sags to about 0.65 by rounds 5–8; with memory it climbs from 0.77 to 0.90. Both myth orders sit at or near
the ceiling either way. Round 1 of game only is the same prompt in both versions, so its gap (0.77 vs 1.00)
is sampling noise and a reminder of how wide n = 6 is.

Returns (`return_per_round.png`, returned / received) tell the same story. In game only without memory, the return
share slides from 0.45 in round 1 to 0.32 in rounds 7–8, right at the one-third line where the sender only breaks
even; with memory it holds around 0.37–0.45. So without memory and without myths both sides cool off together.
In the myth orders returns hold flat in both versions, a little lower without memory (about 0.45 vs 0.48–0.50).

**Game only at n = 20 per version** (14 more replicates each, $2.41; `analyses/frontier_stateless_game_only_n20.py`,
figures in `docs/figures/frontier_stateless_game_only_n20_20261214/`, plain and `_by_opener`). Opus sends first in 10 runs, Sol in 10.

| resources per agent | Opus sent first | Sol sent first | all |
|---|---|---|---|
| with memory | 72.0 (±3.7) | 61.4 (±9.2) | 66.7 (±8.7) |
| no memory | 61.5 (±3.1) | 61.0 (±5.0) | 61.2 (±4.1) |

- No memory ends lower in 15 of 20 twin pairs (paired Wilcoxon p = 0.027).
- Without memory, sends fall from 0.85 of the maximum in rounds 1–3 to 0.67 in rounds 8–10 (p = 0.001), and returns
  slide toward the break-even third. With memory, sends hold (0.81 → 0.85, p = 0.18).
- With memory, the first move sets the level for the whole game: Opus-opened games end 10.6 higher than Sol-opened
  ones (Mann-Whitney p = 0.037), and both players send more in them. Without memory, who opens makes no difference
  (0.5, p = 0.85). Every game drifts down to the same level.
- Round 1 gets the identical prompt in both versions, yet Sol-opened round-1 sends differ by chance (0.68 vs 0.86).
  So the round-1 level is noisy even at n = 10.

**Word borrowing falls** (12 myth runs per version, `word_sources_vs_memory.py`, method of
`analyses/no_self_line_word_sources.py`). Each figure is the share of a new myth's content
words, averaged per run.

| source of a new myth's words | memory | no memory |
|---|---|---|
| own previous myth only | 0.180 (±0.066) | 0.132 (±0.012) |
| partner's myth only | 0.114 (±0.049) | 0.098 (±0.009) |
| chance (an unseen myth by the same model) | 0.064 (±0.009) | 0.084 (±0.005) |
| **partner, above chance** | **0.050 (±0.044)** | **0.014 (±0.007)** |

Partner borrowing above chance is lower without memory in 11 of 12 twin pairs (paired
Wilcoxon p = 0.003). It stays above chance in every run, so some transmission survives. Two
things drive the drop. With memory the partner's myths stay in context for three rounds,
which means repeated exposure. Without memory, myths drift toward a shared vocabulary (the
chance line rises from 0.064 to 0.084). So memory looks like the channel that carries
partner words, not a competitor.

**Morals shift from "more than half" to "half"** (moral judge v2, Qwen and DeepSeek; 240 myths
per version, `moral_vs_memory.py`).

| share of myths whose moral says "return more than half" | memory | no memory | twins lower | paired Wilcoxon |
|---|---|---|---|---|
| Qwen | 0.61 (±0.35) | 0.29 (±0.15) | 9/12 | p = 0.006 |
| DeepSeek | 0.64 (±0.38) | 0.37 (±0.17) | 9/12 | p = 0.020 |

Both models shift (Qwen: Opus 0.70 → 0.32, Sol 0.52 → 0.27). Actual returns move much less:
on average 0.45–0.49 of the amount received with memory, 0.38–0.45 without.

**The moral → next-move link is not stronger.** Here "within agent" means comparing an
agent's myths with its own next moves, not across agents. The send-moral → next-send link is
similar in both versions (pooled Spearman 0.38–0.55). The within-agent version goes up under
DeepSeek (0.06 → 0.36) but down under Qwen (0.47 → 0.17), so the judges disagree. The
return-moral → next-return link weakens without memory (pooled 0.43–0.48 → 0.15–0.21).
Next-move spread is tiny either way (sd 0.04–0.07 of the maximum), because play is at the
ceiling. That caps how much any moral can predict.

## Caveats

- n = 12 dyads with myths per version. Paired with the twins, but small.
- GLM, the main judge in earlier v2 work, was rate-limited upstream on its pinned provider
  (Baidu, HTTP 429) during this run. The moral results above use Qwen + DeepSeek only. GLM
  labels will be added when the provider recovers. The cache makes the rerun free for
  anything already scored.
- In game → myth order, the no-memory myth prompt summarises the previous round's game, not
  the one just played.
- Game prompts in the no-memory runs print unrounded floats (e.g. "6.110000000000001"). The
  same formatting exists in the with-memory runs' balance line.
- Judge inputs and outputs: `data/analysis/moral_judge_v2_20261211/frontier_{memory,stateless}_dyad_myths*.csv`
  (built by `analyses/frontier_stateless_20261214/build_frontier_memory_myths.py`).
