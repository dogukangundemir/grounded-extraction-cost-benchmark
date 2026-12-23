# Measured results

The cache saved 28% of the time per question in the stable first layout (median 9.82 s without and 7.35 s with the cache) and saved 21% of the time per question in the variable first layout (median 10.48 s without and 8.35 s with the cache).
Per question, it reused on average 1056 of 1454 input tokens (73%) in stable first and 562 of 1438 input tokens (39%) in variable first.
Forced output gave a valid answer to 48 of 48 questions and free output to 13 of 48, where the model answered 35 questions without the search call; token F1 was 0.079 with forced and 0.035 with free output (paired difference: 0.044 [0.000, 0.101]).

**Reduced to fit the time limit: 48 of 50 planned quality questions and 12 of 12 planned timing questions.**

AMD EPYC 7B12, load average 0.7 before the run, 48 quality and 12 timing questions.

| Layout | Cache | Median time (quartiles) | Mean input | Mean generation | Input tokens reused |
|---|---|---|---|---|---|
| stable first | off | 9.82 s (9.07 to 10.31) | 5.02 s | 4.83 s | 0% |
| stable first | on | 7.35 s (6.38 to 7.68) | 1.86 s | 5.17 s | 73% |
| variable first | off | 10.48 s (9.68 to 11.54) | 5.13 s | 5.48 s | 0% |
| variable first | on | 8.35 s (7.89 to 8.79) | 3.24 s | 5.24 s | 39% |

| Layout, cache on | Loop step | Prompt tokens | Reused |
|---|---|---|---|
| stable first | search call | 538 | 501 |
| stable first | answer | 916 | 554 |
| variable first | search call | 538 | 5 |
| variable first | answer | 900 | 556 |

Outputs on the timing questions. Fewer distinct search calls than questions mean that the model did not follow the question.

| Layout | Distinct search calls | Retrieval hit | Valid answer | Token F1 |
|---|---|---|---|---|
| stable first | 12 of 12 | 8 of 12 [0.39, 0.86] | 12 of 12 [0.76, 1.00] | 0.167 [0.028, 0.333] |
| variable first | 12 of 12 | 7 of 12 [0.32, 0.81] | 12 of 12 [0.76, 1.00] | 0.111 [0.000, 0.278] |

| Metric | Free | Constrained | Difference |
|---|---|---|---|
| valid call | 13 of 48 [0.17, 0.41] | 48 of 48 [0.93, 1.00] | 0.729 [0.604, 0.854] |
| valid answer | 13 of 48 [0.17, 0.41] | 48 of 48 [0.93, 1.00] | 0.729 [0.604, 0.854] |
| retrieval hit | 9 of 48 [0.10, 0.32] | 37 of 48 [0.63, 0.87] | 0.583 [0.438, 0.729] |
| exact match | 0 of 24 [0.00, 0.14] | 0 of 24 [0.00, 0.14] | no differing pairs (n = 24) |
| token f1 | 0.035 [0.000, 0.090] | 0.079 [0.021, 0.149] | 0.044 [0.000, 0.101] |
| token f1 given hit | 0.208 (n = 4, no interval) | 0.090 [0.024, 0.170] | no differing pairs (n = 4) |
| correct citation | 1 of 24 [0.01, 0.20] | 2 of 24 [0.02, 0.26] | 0.042 [0.000, 0.125] |
| correct abstention | 2 of 24 [0.02, 0.26] | 10 of 24 [0.24, 0.61] | 0.333 [0.167, 0.542] |

Outcome of each question. Forced output rules out a skipped search call and a wrong format, but not a wrong answer.

| Outcome | Free | Constrained |
|---|---|---|
| valid answer | 13 | 48 |
| answered without search | 35 | 0 |
| not valid json | 0 | 0 |
| wrong schema | 0 | 0 |
| cut off | 0 | 0 |

- Retrieval hit with the question itself as the query: 44 of 48 [0.80, 0.97].
- Share of time saved by the cache, stable first: 0.284 [0.223, 0.354]; input only: 0.626 [0.561, 0.681].
- Share of time saved by the cache, variable first: 0.207 [0.143, 0.258]; input only: 0.357 [0.315, 0.421].
- Measured directly on the 6 fitted questions: 3.70 ms per processed input token, 117.2 ms per output token.
- Cost model without fixed time: 3.08 ms per processed input token, 131.2 ms per output token, 0.00 s per request, price ratio 42.5, median held-out error 4.2% per run (stable first 3.5%, variable first 4.9%).
- Cost model with fixed time: 3.07 ms per processed input token, 128.9 ms per output token, 0.06 s per request, price ratio 42.0, median held-out error 4.2% per run (stable first 3.6%, variable first 4.8%).
