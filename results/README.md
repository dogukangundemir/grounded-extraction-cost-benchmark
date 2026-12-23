# Schema of results.json

`python run.py` writes `results.json`, the short tables in `summary.md` and `time_per_question.png`.
`python run.py --quick` writes the same content with the prefix `quick_`.

An *estimate* is `{value, low, high, n}`: the statistic, its 95% interval over questions and the
number of questions. Shares also hold `count` and use the Wilson interval. Token F1, differences and
savings use a percentile bootstrap interval; with fewer than five questions its `low` and `high` are
null. Shares and savings are fractions (a negative saving is a loss). Times are in seconds unless
the name says otherwise.

| Key | Content |
|---|---|
| `environment` | processor name, cores, threads, load, seconds waited for the load to drop, Python and package versions |
| `assets` | repository, revision, licence and size of the files selected by `run.py --download` |
| `settings` | planned counts, paragraphs, seed, output token limit |
| `speed_check` | milliseconds per forward pass for each thread count, chosen threads (see below) |
| `plan` | final counts with the times they are based on (see below); `reduced` marks a smaller study than planned |
| `quality.free`, `quality.constrained` | one estimate per metric |
| `quality.constrained_minus_free` | mean paired difference per metric |
| `failures.free`, `failures.constrained` | number of questions per outcome: `valid_answer`, `answered_without_search`, `not_valid_json`, `wrong_schema`, `cut_off` |
| `retrieval_hit_with_question_as_query` | hit rate at 3 without the model's query |
| `timing.conditions` | per layout and cache setting: total time, reused and generation share, means |
| `timing.relative_saving.<layout>` | median paired saving in total and in input time |
| `timing.reuse_by_step.<layout>` | cached runs: mean prompt and reused tokens for the search call and for the answer |
| `layout_outputs.<layout>` | timing questions: number of questions, distinct search calls, distinct passage lists and one estimate per metric |
| `cost_model` | measured and fitted prices per token (see below) |
| `quality_runs` | per question and mode: raw outputs, source paragraph, retrieved paragraphs in rank order, `source_rank` (1 to 3, or null), `failure` (null for a valid answer, otherwise the outcome as in `failures`) and scores |
| `timing_runs` | per run: question number, condition, token counts, times, the same counts per request, and the outputs, paragraphs, `failure` and scores as in `quality_runs` |
| `checks` | acceptance checks with measured values; `all_passed` combines them, except `machine_idle` |

`machine_idle` is false if the one-minute load average before the run was above 1. The times of
such a run must not be used, and the summary and the figure title say so; validity, token counts and
logits are not affected. A full run first waits up to two minutes for the load to drop.
`runtime_seconds` starts after this wait.

Plan: one loop per layout with an empty cache predicts the time per timing question. The timing
questions may use 75% of the remaining time. The free runs of the timing questions, plus the constrained
run where the mask changes the output, then predict the time per further quality question;
`budget_met` applies `safety_factor` to that prediction. The constrained quality runs of the timing
questions are the cached stable-first timing runs, and the checks count them once.
`masked_outputs_completed` also counts free outputs reused as constrained ones (two per question).

If `distinct_search_calls` is below `questions`, the model wrote the same search call for different
questions, and the check `search_calls_follow_questions` fails for the run. The times of that layout
then describe a loop that does not follow the question, and the cost model predicts it too easily,
because the held-out runs resemble the fitted ones.

Cost model: `measured_..._milliseconds_per_token` are total seconds divided by total tokens of the
fitted requests. `models.without_fixed_time` and `models.with_fixed_time` hold the fitted prices, the
price ratio and the median relative held-out error per request, per run and per run for each layout.
The ratio is null, with the reason in `ratio_withheld_because`, if fewer than six questions were
fitted, if a price is not positive, or if the fitted output price is off the measured one by more
than `price_tolerance`. `fit_output_token_spread` is the standard deviation of the output lengths
that the input lengths do not explain; below 2 tokens `error` replaces `models`.

The first output token comes from the last prompt pass and is timed as input, so n output tokens
cover n - 1 generation passes. This shifts the prices per token by a few percent.

`model_seconds` is input processing plus generation; `total_seconds` also includes the search.

Speed check (median times after a prompt of `context_tokens` tokens). The study uses the smallest
thread counts within 5% of the fastest:

- `one_token_ms_by_threads`: forward pass over one token.
- `block_ms_by_threads`: forward pass over `block_tokens` prompt tokens.
- `new_mask_state_ms`: time to compute the token mask for a state that was not seen before.

Metrics:

- `valid_call`, `valid_answer`: share of all questions with a valid object. An invalid call
  ends the loop, so it also counts as an invalid answer.
- `cut_off`: share of all questions with an output that reached the length limit.
- `retrieval_hit`: share of all questions whose source paragraph is among the three results.
- `answered`, `exact_match`, `token_f1`, `correct_citation`: answerable questions only;
  a refusal or an invalid output scores 0.
- `token_f1_given_hit`: the same F1, limited to questions with a retrieval hit (in the
  difference: a hit in both modes).
- `correct_abstention`: unanswerable questions only; needs a valid refusal.
