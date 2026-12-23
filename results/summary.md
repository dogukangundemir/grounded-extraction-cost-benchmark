# Measured results

**The machine was busy (load average 4.8); do not use the times.**

11th Gen Intel(R) Core(TM) i5-11600K @ 3.90GHz, load average 4.8 before the run, 32 quality and 10 timing questions.

| Layout | Cache | Median time (quartiles) | Input | Generation | Input tokens reused |
|---|---|---|---|---|---|
| stable first | off | 8.70 s (8.22 to 9.11) | 4.58 s | 4.16 s | 0% |
| stable first | on | 5.65 s (5.07 to 6.10) | 1.54 s | 4.02 s | 73% |
| variable first | off | 9.01 s (8.41 to 9.34) | 4.52 s | 4.36 s | 0% |
| variable first | on | 7.40 s (7.06 to 7.90) | 2.96 s | 4.47 s | 39% |

| Layout, cache on | Loop step | Prompt tokens | Reused |
|---|---|---|---|
| stable first | search call | 536 | 501 |
| stable first | answer | 908 | 552 |
| variable first | search call | 536 | 5 |
| variable first | answer | 897 | 553 |

Outputs on the timing questions. Fewer distinct search calls than questions mean that the model did not follow the question.

| Layout | Distinct search calls | Retrieval hit | Valid answer | Token F1 |
|---|---|---|---|---|
| stable first | 10 of 10 | 7 of 10 [0.40, 0.89] | 10 of 10 [0.72, 1.00] | 0.200 [0.033, 0.367] |
| variable first | 10 of 10 | 6 of 10 [0.31, 0.83] | 10 of 10 [0.72, 1.00] | 0.133 [0.000, 0.333] |

| Metric | Free | Constrained | Difference |
|---|---|---|---|
| valid call | 12 of 32 [0.23, 0.55] | 32 of 32 [0.89, 1.00] | 0.625 [0.469, 0.781] |
| valid answer | 12 of 32 [0.23, 0.55] | 32 of 32 [0.89, 1.00] | 0.625 [0.469, 0.781] |
| retrieval hit | 9 of 32 [0.16, 0.45] | 25 of 32 [0.61, 0.89] | 0.500 [0.344, 0.688] |
| exact match | 0 of 16 [0.00, 0.19] | 0 of 16 [0.00, 0.19] | 0.000 [0.000, 0.000] |
| token f1 | 0.052 [0.000, 0.125] | 0.119 [0.031, 0.217] | 0.067 [0.000, 0.150] |
| token f1 given hit | 0.208 (n = 4, no interval) | 0.127 [0.033, 0.231] | 0.000 (n = 4, no interval) |
| correct citation | 1 of 16 [0.01, 0.28] | 2 of 16 [0.03, 0.36] | 0.062 [0.000, 0.188] |
| correct abstention | 2 of 16 [0.03, 0.36] | 6 of 16 [0.18, 0.61] | 0.250 [0.062, 0.500] |

- Retrieval hit with the question itself as the query: 30 of 32 [0.80, 0.98].
- Share of time saved by the cache, stable first: 0.366 [0.337, 0.395]; input only: 0.659 [0.626, 0.692].
- Share of time saved by the cache, variable first: 0.159 [0.122, 0.230]; input only: 0.338 [0.313, 0.374].
- Measured directly on the 5 fitted questions: 3.25 ms per processed input token, 97.1 ms per output token.
- Cost model without fixed time: 2.95 ms per processed input token, 103.8 ms per output token, 0.00 s per request, price ratio withheld (fewer than 6 questions were fitted), median held-out error 2.3% per run (stable first 2.0%, variable first 2.8%).
- Cost model with fixed time: 2.91 ms per processed input token, 99.2 ms per output token, 0.13 s per request, price ratio withheld (fewer than 6 questions were fitted), median held-out error 2.4% per run (stable first 2.3%, variable first 3.0%).
