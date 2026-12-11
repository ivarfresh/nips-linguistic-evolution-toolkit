# D015 — Narrow the reviewer follow-up

- Recorded / last verified: 2026-11-27 / 2026-12-11
- Decision status: agreed revision scope; write-without-reading, read-without-writing, and R2-start onset sensitivity runs completed and audited (154/154).
- Scope: retain two new myth conditions and use existing evidence for the other reviewer points. Skip other unrun controls for this revision.
- Decision authority: Ivar's 2026-11-27 conversation, relaying Edward Hughes's recommendation and directing manuscript TODOs; team meeting 2026-11-27 (Ivar, Aron, Edward) per Gemini-written notes; Ivar's 2026-11-28 approval of the 7-composition matched-onset strict-3-myth design and 2026-11-29 approval of the 6-run Sonnet+GPT R2-start sensitivity check.
- Implementation status: manuscript TODOs synced to Overleaf in Git revision `97b991f`. Both new conditions plus the R2-start sensitivity check implemented, executed, and merged to `main` in PR #56 (`84e8dd436`, 154/154 audited finals, `$59.42`), with publication-ready figures under `docs/research/write_read_decomposition_20261128/` and added to Overleaf supplementary material (`1e634f7`); main-text Section 4.4 rewrite pending.

## Decision and rationale

**Explicit.** Ed recommended conditions where agents write without reading and read without writing. Ivar kept those two in scope and asked to mark where existing results belong in the manuscript. **Inferred.** Together the two conditions help distinguish the effects of authoring text and seeing a live partner's text in the bundled myth task.

## Evidence

- [Overleaf manuscript](https://www.overleaf.com/project/6aa7e70288731d4b17434525), Git revision `97b991f`. TODOs appear in Methods, Results, Limitations, and the supplementary results.
- [Fixed-text transplant reruns](../../research/slide678_rerun_2026-09-16.md) supply inherited text to game-only agents. The live-partner read-only condition would change the source and timing of the text.
- [Corrected symmetric-noise runs](../../corrected_v2_confirmatory_overview_2026-08-13.md), [dyad regression audit](../../research/statistics_audit_20261123/section44/REPORT.txt), [founding-myth edit replay](../../research/myth_replay_probe_20261001/README.md), and [self-inspiration ablation](../../research/self_anchor_replay_20261002/README.md) give existing evidence or inputs for reanalysis.
- [Team meeting notes, 2026-11-27](https://docs.google.com/document/d/17hQG5LqDBCbwG1QmMimmTdB53ieSpe2MLPH8hNk4W2o/edit) (Gemini-written notes; not quotation authority) list the two conditions under agreed decisions and the symmetric-noise and neutral-writing-prompt controls under shelved ones. Ivar's agenda email of the same day proposed skipping symmetric noise (the existing Sonnet 4.5 symmetric runs had reasoning off, the main results have it on) and the memory-length ablation; the notes record no decision on the memory-length ablation.

## Chronology and supersession

The November 23 review discussion identified several possible controls. On November 27, Ivar narrowed the new-condition scope to the two writing and reading controls. The November 23 statistics audit still governs the interpretation of the existing estimates. The paper was withdrawn from AAMAS on November 24 (emails), so the scope now applies to the arXiv version, which the November 27 meeting notes target for before Christmas. The same notes record the agreement to delete Section 4.4 and to restrict the self-inspiration-sentence ablation to dyads ([D007](007-prompt-regimes.md)).

**2026-12-11 — read-only redesign proposed by Ed, accepted by Ivar.** In the team meeting ([Gemini notes and transcript](https://docs.google.com/document/d/1GHTAxWgRW_SFmJzPksfhGpr8_uLaj1T0aAZbaNo0XNY/edit), 00:18–00:28, computer-generated transcript), Edward called the yoked read-only condition "a transfer condition … a bit unfair", because the borrowed myths were conditioned on another run's play. He proposed instead that each agent write one round-zero myth that is reinserted unchanged in every later round, in both task orders ("does the writing of new myths subsequently have any kind of beneficial effect"). He expected lower cooperation than the normal condition, and suggested AWS Bedrock for the retired Sonnet 4.5. Ivar agreed in the meeting and on 2026-12-11 asked to run it. Implementation status: Sonnet 4.5 route verified ([D004](004-model-request-profiles.md)); the frozen-myth condition is not yet built or costed.

## Unresolved / next evidence

- Completed (2026-11-28/29): 154/154 audited finals (`148` main suite across 7 compositions + `6` Sonnet+GPT `myth→game` R2-start sensitivity runs confirming `64.4` SD `4.9` vs R1-start `66.0`) and publication-ready figures under `docs/research/write_read_decomposition_20261128/`. See [write_read_decomposition_20261128/REPORT.md](../../research/write_read_decomposition_20261128/REPORT.md).
- Remaining: integrate write/read decomposition and noise-1 injection findings into main-text Section 4.4 and Discussion.
