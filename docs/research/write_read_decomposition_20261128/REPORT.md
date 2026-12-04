# Write-Without-Reading & Read-Without-Writing Decomposition (2026-11-28, D015)

- **Branch / commit:** `runs/write-read-decomposition-20261128` (`6eb5b72be` for main 148 runs; `787dea7be` for 6-run Option-1 R2-start sensitivity check, worktree off `origin/main` with Vertex AI Gemini 3.7 Flash & `model_matches` guards).
- **Completion & audit:** **154 / 154** completed final full-state JSONs audited (`148/148` main suite + `6/6` R2-start sensitivity check).
- **Actual standard-rate cost:** **`$59.42`** (`$58.31` main suite + `$1.11` R2-start check; `anthropic $40.41`, `openai $17.10`, `vertex $1.91`).
- **Receipts, tables & figures:** `data/json/noise_experiments/write_read_decomposition_20261128/completion_receipt_all.json`, `completion_receipt_r2start.json`, [summary_table.csv](summary_table.csv), [per_run.csv](per_run.csv), [fig_write_read_dyads_boxplots.png](fig_write_read_dyads_boxplots.png) (`.pdf`/`.svg`), [fig_write_read_populations_boxplots.png](fig_write_read_populations_boxplots.png) (`.pdf`/`.svg`), and [fig_write_read_mechanism_and_r2start.png](fig_write_read_mechanism_and_r2start.png) (`.pdf`/`.svg`).

## Protocol

- **Baseline protocol:** Informed negative-only uniform `$1` communication noise (`applies_to: both`), no defectors, no punishment, `memory_primary`, paired `noise_seed` / `pairing_seed` matched replicate-for-replicate to the Table 1 / Figure 1–2 baseline finals.
- **Arm 1 (`Write-without-reading`):** Identical 2-task protocol (`memory_capacity = 6`, `myth→game` and `game→myth`) with `partner_myth_visibility = "none"`, dropping the partner-myth block from Rounds 2–10 (`myth_writing_later_rounds_directive_memory_primary_no_partner`). Audited to confirm zero occurrences of the partner-myth header across all `messages_sent`.
- **Arm 2 (`Read-without-writing`):** `task_order = ["game"]`, `memory_capacity = 3`, `game_prompt_addition_key = "myth_decision_link_shown"`, and frozen partner myths yoked from the exact matched Table 1 baseline replicate (`config/yoked_myths_write_read_20261128.json`, 74 verified schedules).
  - **Matched onset:** Round 1 start for `myth→game` (`1,2,3,3,3,3,3,3,3,3` yoked myths in context); bare Round 1 and Round 2 start for `game→myth` (`0,1,2,3,3,3,3,3,3,3` yoked myths in context).
  - **Strict 3-myth cap:** Strips the yoked-myth prefix from the oldest retained game prompt once 3 prior games are stored, matching Write-only's exact 3-game, 3-myth steady-state context window. Audited round-by-round across every agent in all 74 Read-only finals.
  - **Cross-model partner routing:** In mixed dyads (`Sonnet+GPT`, `Gemini+GPT`), each agent reads the other model's yoked myths; in 8-agent populations (`4 GPT + 4 Sonnet`, `1 Gemini + 7 GPT`, `8 GPT`), each agent slot reads the exact partner myth from its matched baseline pairing.
  - **Gemini routing:** All Gemini 3.7 Flash agents ran via Vertex AI (`provider: vertex`) and passed `model_matches("gemini-3.7-flash", response_model)` on every call.

## Results Summary (Mean Final Resources per Agent)

Baselines are the Table 1 `n = 10` means; `p` values below are paired two-sided t-tests on the exact matched replicates (`n = 6` for mixed dyads with 3/3 first-sender balance; `n = 5` for single-model dyads and 8-agent populations).

| Composition | Order | `n` | Game (`n=10`) | **Write-only** (SD) | **Read-only** (SD) | Full (`n=10`) | `Read − Game` (matched `p`) | `Write − Game` (matched `p`) | `Read − Write` (`p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini + GPT (dyad)** | `myth→game` | 6 | `31.2` | `73.7` (`1.6`) | **`75.0`** (`0.0`) | `73.5` | `+43.3` (`<0.0001`) | `+42.0` (`<0.0001`) | `+1.4` (`0.093`) |
| **Gemini + GPT (dyad)** | `game→myth` | 6 | `31.2` | `67.7` (`5.6`) | **`72.7`** (`3.0`) | `69.6` | `+41.0` (`0.00001`) | `+36.0` (`0.00021`) | `+5.0` (`0.073`) |
| **Sonnet + GPT (dyad)** | `myth→game` | 6 | `30.7` | `63.0` (`8.1`) | **`66.0`** (`5.3`) | `63.2` | `+34.0` (`0.00009`) | `+31.0` (`0.00016`) | `+2.9` (`0.500`) |
| **Sonnet + GPT (dyad)** | `game→myth` | 6 | `30.7` | `63.1` (`6.7`) | **`58.5`** (`7.8`) | `56.5` | `+26.5` (`0.00095`) | `+31.1` (`0.00012`) | `-4.6` (`0.167`) |
| **GPT + GPT (dyad)** | `myth→game` | 5 | `26.0` | `58.8` (`12.8`) | **`58.2`** (`14.1`) | `62.9` | `+33.2` (`0.0063`) | `+33.8` (`0.0042`) | `-0.6` (`0.946`) |
| **GPT + GPT (dyad)** | `game→myth` | 5 | `26.0` | `47.6` (`5.0`) | **`53.5`** (`6.9`) | `53.5` | `+28.5` (`0.00075`) | `+22.6` (`0.00053`) | `+5.9` (`0.110`) |
| **Sonnet + Sonnet (dyad)** | `myth→game` | 5 | `52.9` | `66.5` (`4.4`) | **`60.5`** (`6.2`) | `57.8` | `+10.1` (`0.089`) | `+16.1` (`0.0032`) | `-6.0` (`0.163`) |
| **Sonnet + Sonnet (dyad)** | `game→myth` | 5 | `52.9` | `53.2` (`2.0`) | **`56.6`** (`3.2`) | `56.3` | `+6.2` (`0.0068`) | `+2.8` (`0.165`) | `+3.4` (`0.051`) |
| **1 Gemini + 7 GPT (8-agent)** | `myth→game` | 5 | `26.1` | `60.5` (`6.2`) | **`64.9`** (`4.7`) | `59.1` | `+38.8` (`0.00005`) | `+34.4` (`0.00024`) | `+4.4` (`0.213`) |
| **1 Gemini + 7 GPT (8-agent)** | `game→myth` | 5 | `26.1` | `43.7` (`7.7`) | **`48.4`** (`8.2`) | `47.9` | `+22.3` (`0.0037`) | `+17.6` (`0.0076`) | `+4.6` (`0.414`) |
| **4 GPT + 4 Sonnet (8-agent)** | `myth→game` | 5 | `38.9` | `63.8` (`7.2`) | **`64.9`** (`2.3`) | `63.8` | `+24.9` (`0.00052`) | `+23.8` (`0.0029`) | `+1.1` (`0.719`) |
| **4 GPT + 4 Sonnet (8-agent)** | `game→myth` | 5 | `38.9` | `57.8` (`3.6`) | **`56.7`** (`5.7`) | `54.0` | `+16.7` (`0.0017`) | `+17.9` (`0.0018`) | `-1.2` (`0.471`) |
| **8 GPT (8-agent)** | `myth→game` | 5 | `25.2` | `44.1` (`8.6`) | **`35.2`** (`4.2`) | `45.3` | `+10.3` (`0.0057`) | `+19.1` (`0.0078`) | `-8.9` (`0.130`) |
| **8 GPT (8-agent)** | `game→myth` | 5 | `25.2` | `33.5` (`8.8`) | **`31.9`** (`9.5`) | `39.0` | `+6.9` (`0.180`) | `+8.5` (`0.097`) | `-1.6` (`0.835`) |

## Key Takeaways

1. **Reading partner myths alone (zero myth writing, strict 3-myth parity) strongly raises cooperation in 14/14 cells** (statistically significant at `p < 0.01` in 12/14 cells, even at `n = 5–6`), and matches or exceeds the full bundled condition across all mixed dyads (`Gemini+GPT` `75.0`/`72.7`, `Sonnet+GPT` `66.0`/`58.5`) and mixed 8-agent populations (`1 Gemini + 7 GPT` `64.9`/`48.4`, `4 GPT + 4 Sonnet` `64.9`/`56.7`). This directly refutes the earlier claim that partner myths transmit only language without changing cooperative behavior.
2. **Writing without reading is also causally active across nearly all cells** (`+18` to `+42` points in mixed groups and `GPT+GPT` dyads; stronger than Read-only in `8 GPT` `myth→game` `44.1` vs `35.2` and `Sonnet+Sonnet` `myth→game` `66.5` vs `60.5`).
3. **Behavioral shift in GPT-5 Nano:** In `Gemini+GPT` Read-only (`myth→game`), GPT-5 Nano sends `$5.00` on every turn and returns `50%`; in `game→myth`, after an unprimed Round 1, reading Gemini's Round 1 myth lifts GPT-5 Nano's Round 2 send straight to `$5.00` (vs. `$2.50` in Write-only). In 8-agent populations (`myth→game`), GPT-5 Nano sends `$3.87` in `1 Gemini + 7 GPT` Read-only and `$4.05` in `4 GPT + 4 Sonnet` Read-only, compared to `$1.02` in `8 GPT` Read-only.
4. **Option-1 (`R2`-start) onset timing sensitivity check (`Sonnet + GPT`, `myth→game`, `n = 6`, `$1.11`):** Starting yoked `myth→game` partner myths on Baseline Full's exact partner-myth arrival clock (`0, 1, 2, 3, 3…`, bare Round 1) yields **`64.4` (SD `4.9`)** — **`+32.4`** over matched Game-only (`p = 0.00011`) and statistically indistinguishable from R1-start Read-only (`66.0`, diff `-1.5`, `p = 0.49`), Write-only (`63.0`, diff `+1.4`, `p = 0.72`), and Full (`63.2` / matched `60.1`, `p = 0.32`). Even when GPT-5 Nano sends first in a bare Round 1 (`reps 1, 3, 5`), mean final resources reach **`60.8`** (vs. `68.0` when Sonnet sends first; GPT mean send **`$3.90`**). This confirms the strong Read-only effect is **not** an artifact of showing partner myths in Round 1. Note that in mixed groups (`1 Gemini + 7 GPT`, `4 GPT + 4 Sonnet`), live cooperative play by the Gemini/Sonnet partners also reinforces cooperation alongside the yoked myths.
