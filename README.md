# Grounded Extraction Cost Benchmark

A small language model answers questions over Wikipedia paragraphs. It calls a search tool, reads
three passages and returns a typed answer with its source, or says that there is none. This
repository measures how much time prefix caching saves in this loop, how much of that depends on the
prompt layout, and whether forcing valid output changes answer quality. No GPU is used.

## Results
Measured on an AMD EPYC 7B12 with four cores (as reported by the virtual machine) and a load average of 0.7 before the run (12 timing and 48 quality questions):

- **The cache made each question faster.** The median saving per question was 28% [22%, 35%] with the
  instructions first (median time 9.82 s without and 7.35 s with the cache) and 21% [14%, 26%] with the
  question first (10.48 s and 8.35 s).
- **The layout decides what is reused between questions.** For the search call, 501 of 538 prompt tokens came
  from the cache with the instructions first and 5 of 538 with the question first. In the answer step, both
  layouts reused about 555 tokens of the same loop.
- **Forced output was valid for 48 of 48 questions, free output for 13 of 48,** because the free model answered
  35 questions without searching. No free output was broken JSON, so this shows a skipped step, not a format
  error. The question repeated at the end of the prompt may contribute to it; this was not tested.
- **The answers stayed poor in both modes.** Token F1 was 0.079 forced and 0.035 free, and the interval of the
  difference includes zero. With the search enforced, the right paragraph was found for 37 instead of 9 of 48
  questions, and 10 instead of 2 of 24 unanswerable questions were refused.

The cache did not change the output: all 24 pairs of runs gave identical tokens, with a largest logit difference
of 3.1e-5 (tolerance 1e-3). Token counts were exact for all 211 requests, and the study took 819 s.

`python run.py` writes all tables to [`results/summary.md`](results/summary.md) and all data to
`results/results.json`:

| Question | Shown in the summary |
|---|---|
| How much time does the cache save? | median time per condition, and the paired share of time saved |
| How much depends on the layout? | tokens reused in each step of the loop, per layout |
| Does forced valid output change quality? | each metric in both modes, the paired difference, and why runs failed |
| Are errors due to search or to the model? | retrieval hits, and token F1 given a hit |
| What does an output token cost? | measured price, two fitted cost models and their errors |

![Mean time per question, input processing and generation](results/time_per_question.png)

How to read them:
- **Check for a load warning.** If other programs kept the processor busy, the summary and the figure
  say so. The times must then not be used; token counts and validity remain usable.
- **Compare times within a layout.** The two layouts can lead to different queries, passages and
  output lengths, so their total times do not isolate the effect of the layout.
- **The mask does more than fix the format.** In free mode the model often skipped the search and answered
  at once. The mask forces the search call, so differences between the modes include this effect.
- **Valid output is not correct output.** Exact match, token F1, citation and abstention show quality.
- **The price ratio can be withheld.** It is given only if at least six questions were fitted and the
  fitted output price is within 20% of generation time divided by output tokens.

## How it works
1. **Search.** 300 paragraphs of SQuAD 2.0 are embedded and stored in Qdrant (in-process).
2. **Tool loop.** The model writes a search call. The program validates it, runs the search and appends
   the top three passages. The model then writes `{answerable, answer, passage_id}`, without retries.
3. **Output modes.** *Free* output is only validated afterwards. *Constrained* output uses a token mask
   that blocks every token that would leave the schema. Both modes get the same prompt; quality is measured with the
   instructions first.
4. **Layouts and cache.** The question comes after the instructions (*stable first*) or before them
   (*variable first*). The cache keeps the key-value states of the last sequence and reuses the
   longest common prefix.

The timing runs come first, in random order. The speed on these questions sets the number of quality
questions.

## Deviations from the plan
- The run used four physical cores instead of the planned six and 48 instead of 50 quality questions.
- The question is repeated at the end of both layouts, because the small model did not follow a
  question that it saw only before the instructions.
- Each condition is timed once per question, not repeatedly. The time goes into more questions.
- The constrained quality runs of the timing questions are taken from the timing runs. For the others, a
  free run that the mask would not change counts for both modes (9 of the 48 questions); the timing
  questions test this.
- The planned cost model (input and output tokens) is reported beside one with a fixed time per request.
- Shares have Wilson intervals, because a bootstrap interval has no width if all answers agree.

## How to reproduce
```
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt   # exact versions of the direct dependencies
pip install -e . --no-deps
python run.py --download   # once: pinned revisions into assets/, needs a network
pytest                     # one tokenizer test is skipped without assets/
python run.py              # full study, offline; waits up to two minutes for the load to drop
python run.py --quick      # short run, writes separate files
```
The full study is planned to stay under 15 minutes after the wait. `results/README.md` explains the entries.

## Limits
- One small model, one processor, one dataset, few questions. The plan is 50 quality and 12 timing
  questions; a slow machine gets fewer, and the summary then says so.
- Only paragraphs of at most 700 characters are used. "Unanswerable" refers to the source paragraph only.
- The mask allows one spelling of the JSON object, so it is stricter than the schema.
- An output token cost about 32 times as much as an input token when measured directly and about 42 times in
  the fitted model, so the ratio is only a range. Measured and fitted prices are 3.70 and 3.08 ms per input token
  and 117 and 131 ms per output token; the median held-out error of the model is 4.2% per run.
- The price ratio depends on how well one-token steps and long inputs use several threads on this
  processor; `speed_check` in the results shows both. Timings are not prices of a commercial service.

## Sources
- `HuggingFaceTB/SmolLM2-360M-Instruct`, revision `a10cc15`, Apache 2.0
- `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a24`, Apache 2.0
- `rajpurkar/squad_v2`, revision `3ffb306`, CC BY-SA 4.0; code: MIT
