# Claude Sonnet 4.5 through Amazon Bedrock: replay check (2026-12-11)

**Question.** Anthropic retired Claude Sonnet 4.5 on its own API on 2026-11-30. Can new
Sonnet 4.5 runs (Ed's frozen-myth read-only ablation, meeting 2026-12-11) use another host and
still count as the same condition as our recorded Sonnet 4.5 runs?

**Answer.** Yes, as far as this check can tell. Sonnet 4.5 served by Amazon Bedrock, reached
through OpenRouter, makes the same game decisions and writes myths that a classifier cannot tell
apart from the recorded ones. The gap between recorded and Bedrock answers is no larger than
the gap between two Bedrock answers to the same prompt.

## Route

- Amazon Bedrock serves the same snapshot (`anthropic.claude-sonnet-4-5-20250929-v1:0`) until
  end of life on 2027-04-08 (Legacy since 2026-10-08, extended-access pricing from 2027-01-08;
  [AWS model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-5.html)).
- AWS does not let new customers start using a Legacy model, and no AWS account available to
  us had used it. OpenRouter's only host for `anthropic/claude-sonnet-4.5` is Amazon Bedrock,
  on OpenRouter's account, so we go through OpenRouter.
- The request plan pins the host: `llm_settings` with `provider: openrouter`,
  `upstream: amazon-bedrock`. It sends `provider: {only: [amazon-bedrock], allow_fallbacks: false,
  require_parameters: true}`, and a call fails if another host or model answers
  (`src/llm_settings.py`, `check_response_model` in `src/utils.py`).
- Settings match every recorded Sonnet 4.5 call in `data/json/noise_experiments` (16 sets):
  thinking on with an 8,192-token budget (`reasoning.max_tokens: 8192`), output cap 64,000,
  temperature omitted (provider default).
- **Correction (same day, Codex review).** One setting did not match in this replay: `top_p`.
  OpenRouter sent 1; the old runs used Anthropic's default, 0.99 since
  [2025-05-22](https://platform.claude.com/docs/en/release-notes/overview). The results below are
  for `top_p=1`. The profile now sends 0.99 explicitly; it has not been replayed at that value.

## Method

`scripts/retired_model_route_replay.py`. It samples 100 recorded calls (seed 20261211) from the
four main Sonnet 4.5 sets (September reasoning rerun, Table 1 n=10, mixed dyads, mixed
populations): 40 round-1 founding myths (myth→game), 30 later myths (round ≥ 3) and 30 game
decisions, one call per agent and run. Each call is resent twice with its exact recorded
`messages_sent`, through the production path (`create_llm_client` + `call_llm` with the
pinned plan). Two Bedrock answers per prompt give the sampling-noise floor.

## Result

All 200 calls were answered by `Amazon Bedrock` as `anthropic/claude-sonnet-4.5`, finished
normally, with no refusals or empty answers. Spend was $3.00. Counting every attempt (477,
including retries), the only failures were 277 OpenRouter credit holds (HTTP 402); no attempt came
from another host or model.

| | Recorded (Anthropic API) | Bedrock | Bedrock, 2nd sample |
|---|---|---|---|
| Game decision, $ (n=30; 18 sends, 12 returns pooled) | 3.34 (±1.46) | 3.23 (±1.48) | |
| Myth length, words (n=70) | 207.70 (±6.29) | 207.64 (±6.18) | 206.61 (±5.94) |

| Same prompt, two answers | Recorded vs Bedrock | Bedrock vs Bedrock |
|---|---|---|
| Absolute game-decision gap, $ | 0.14 (±0.21) | 0.27 (±0.91) |
| Identical game decision | 18/30 | 20/30 |
| Myth classifier, sentence embeddings | 0.56 | 0.51 |
| Myth classifier, words | 0.54 | 0.61 |
| Mean cosine similarity of paired myths | 0.80 | 0.79 |

Classifier: 5-fold logistic regression grouped by prompt, as in the Vertex check
(`scripts/gemini_route_report.py`); 0.50 means the two sets cannot be told apart.

**Limits.** 30 game prompts and 70 myths is a small sample. It rules out a large shift, not a
small one. Sampling is random at the default temperature, so the check compares distributions,
not identical text. "Same model" rests on the snapshot id and on this behavioural match. Nobody
can show byte-level identity across hosts.

**Operational note.** OpenRouter reserves the cost of the full 64,000-token cap (about $0.96)
for each call in flight. With a low credit balance, most parallel calls fail with HTTP 402
`in_flight_budget_exhausted`. Those failures are not provider problems; resume with fewer
workers or add credits.

Files: `prompts.json` (sampled calls), `responses.jsonl` (every answer, including the 402
failures that were retried), `summary.json`.
