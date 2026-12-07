# Paper Narrative Distillation & Appendix Trim Audit (2026-12-05)

Prepared ahead of the early-w/c-7-Dec manuscript alignment meeting with Ed and Aron (pre-arXiv target: 2026-12-20).

## 1. Main Narrative (one-sentence bullets)

1. **Why it matters:** As LLM agents from different developers increasingly interact and exchange text, cooperation depends on both communication and group composition—neither of which single-agent evaluations capture.
2. **Setup:** Agents from three model families (mid-tier: Sonnet 4.5, GPT-5 Nano, Gemini 3.7 Flash; frontier: Opus 5, GPT-5.6 Sol, Gemini 3.1 Pro) play a ten-round noisy repeated trust game in single-model and mixed dyads and eight-agent populations, with or without writing and exchanging short "myths" about how to play.
3. **Myths lift cooperation (4.1):** Adding the myth task raises cooperation wherever models start below the ceiling—most dramatically in GPT-5 Nano, which otherwise sends almost nothing—with the largest gain when agents write before playing.
4. **Composition matters, and myths offset withholders (4.2):** Without myths, a withholding model drags mixed groups down because cooperative partners send less to it; with myths, mixed groups largely overcome this drag and typically outperform the average of their single-model parts.
5. **Frontier models show the same pattern below ceiling (4.3):** Frontier models start closer to full cooperation, leaving less headroom, yet myths still raise cooperation wherever models fall short of the ceiling (including mixed dyads and populations with scripted defectors).
6. **Mechanism — both writing and reading causally drive cooperation *(replaces deleted 4.4)*:** Separating the channels shows that writing without reading *and* reading partner myths without writing each produce roughly the full cooperation lift, and injecting cooperative myths into game-only agents raises cooperation where length-matched filler and uncooperative myths do not.
7. **Language transmits, while coarse moral labels miss behavior (4.5):** Agents measurably adopt vocabulary from the myths they read—even across model families and above a future-myth placebo—whereas coarse LLM-judged myth morals do not predict an agent's next move once past play is controlled *(moral labels tentatively kept in 4.5 pending Aron's re-check of judge reliability)*.
8. **Takeaway:** Cooperation is not a fixed property of an individual model—it shifts substantially with both the text agents write/read and the partner models they meet (including making agents more exploitable by defectors), so multi-agent evaluations must test both.

## 2. Key Narrative Tweaks (added as Overleaf `%` comments)

- **2.1 Flip the mechanism framing to match new causal results:** The October draft (`0_abstract.tex`, `1_introduction.tex`, `4_results.tex`, `5_discussion.tex`) still tells the old story that myths mainly act as a plan for their author and partner myths pass words rather than cooperative behavior. The completed **Write-only vs. Read-only** decomposition (154/154 runs, `docs/research/write_read_decomposition_20261128/REPORT.md`) and **noise-1 myth-injection** rerun (80/80 runs, `docs/research/myth_injection_noise1_20261127/`) refute that claim: reading partner myths *alone* reproduces the full cooperation lift across mixed groups, and injecting cooperative myths lifts cooperation while filler and low-cooperation myths do not. Replace deleted Section 4.4 with a concise **Write-only / Read-only + Injection** subsection, and reframe Section 4.5 around *vocabulary transmits across rounds whereas coarse moral labels miss what drives play*.
- **2.2 Moral labels in Section 4.5 (status):** Tentatively keeping moral labels in Section 4.5, pending Aron's re-check of the low inter-judge agreement ($\kappa = 0.53$, $0.30$ on Gemini) flagged by reviewers.
- **2.3 Unify the safety hook (Section 5.1):** Pair the two concrete multi-agent safety takeaways tightly: (a) text channels rapidly shift collective behavior in heterogeneous groups—for better or worse, including making agents send more to scripted defectors (higher exploitability), and (b) coarse thematic/moral classification does not reliably track those behavioral shifts, so monitoring and safety evaluations must test realistic partners and text channels.

## 3. Appendix Trim Plan (marked in Overleaf with red `[PLACEHOLDER: consider removing]`)

### Marked for removal (biggest space savers)
- **Moral-judge appendix figures (`supplementary_results.tex`):** `fig:morals`, `fig:moral-trajectories-send`, `fig:moral-trajectories-return` (8 listed bugs + stale `n=5` data), and `fig:s-moral-transfer-frontier`. *(Keep the short text summary if moral labels remain in 4.5.)*
- **5 of 6 mixed-group figures + 3 redundant/stale tables (`supplementary_results.tex`):** `fig:s-mixed-2-send`, `fig:s-mixed-2-return`, `fig:s-mixed-8-return` (stale 9-panel), `fig:s-ladder-split` (stale 9-panel), `fig:s-mixed-8-send` (redundant with Fig. 3 final resources), `tab:s-ladder-send` (stale 4+4), `tab:mixed-vs-average-p` (fold significance into `tab:mixed-vs-average`), and `tab:s-interaction` (cut unless Holm interaction stays in 4.2).
- **All 6 frontier figures (`supplementary_results.tex`):** `fig:s-frontier-single`, `fig:s-frontier-pop`, `fig:s-frontier-update` (empty placeholder panel), `fig:s-frontier-first-sender`, `fig:s-frontier-defector`, and `fig:s-frontier-defector-send` (`tab:s-frontier` and `tab:s-frontier-defectors`/`tab:s-frontier-exploit` already report all values).
- **Mid-tier forced-defection figures (`supplementary_results.tex`):** `fig:s-defect-dyad`, `fig:s-defect-pop`, `fig:s-defect-pop-all` (and consider cutting the whole subsection or keeping only `tab:s-defect`, since mid-tier defectors are not in main Results).
- **Extra language figures & redundant tables (`supplementary_results.tex`):** `fig:s-meaning` (duplicates Fig. 5a on the left), `fig:s-myth-map-dyads`, `fig:s-myth-time-map`, `tab:s-corpus` (fold into 1 sentence), and `tab:word-adoption` (keep only `tab:word-adoption-pooled`, or vice versa).
- **Self-inspiration figure (`supplementary_results.tex`):** `fig:s-no-self-line` (keep the 1-paragraph summary without a full-width figure).
- **Example myths (`supplementary_results.tex`):** `sec:s-myth-texts` (6 full 200-word verbatim myths ≈ 2 pages; cut to at most 2 examples or move full texts to the code/data repo).
- **Dead judge rubrics (`supplementary_prompts.tex`):** `Play rules and stated amount`, `Endorsed or narrated amount`, and `Rationale coding` (dead once Section 4.4 is removed); also mark the 85-line `Moral label` rubric to consider moving to the code repo.

### Compress / merge
- **Noise robustness (`fig:s-no-noise`, `fig:s-uninformed`, `fig:s-noise-2`):** Merge 3 full-width figures into 1 compact table or 1 multi-panel figure; drop leftover `% TODO(sEMj, symmetric noise)`.
- **Injection ablation (`fig:s-ablation-2`, `fig:s-ablation-8`, `tab:s-ablation`):** Merge dyads + populations into 1 figure (or promote alongside Write/Read decomposition and keep only the updated table in the appendix).
- **Protocol text (`appendix_simulation_protocol.tex`):** Trim paragraphs that repeat Section 3.2–3.4 verbatim; keep `tab:protocol-corpus` (updated) and `tab:protocol-models`.

### Keep (lean, essential appendix)
1. Simulation protocol (`tab:protocol-corpus`, `tab:protocol-models`, non-redundant mechanics/admissibility).
2. Verbatim core prompts (System, Game, Myth prompts only).
3. Noise robustness (1 compact table/figure).
4. Mixed-group stats (`tab:mixed-vs-average` updated to 15 compositions, + `fig:s-adaptation`).
5. Frontier summary & defector exploitability (`tab:s-frontier` + `tab:s-frontier-defectors`/`tab:s-frontier-exploit`).
6. Mechanism ablations (Write/Read full breakdown + updated Injection ablation + 1-paragraph no-self-line summary).
7. Word adoption (`tab:word-adoption-pooled`) + short moral-judge summary paragraph (if kept in 4.5).
8. Use of AI tools (trimmed to active models/judges; remove AAMAS-specific policy sentence for arXiv).
