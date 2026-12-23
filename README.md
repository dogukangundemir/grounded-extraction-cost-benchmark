# Grounded Extraction Cost Benchmark

A small language model answers questions over Wikipedia paragraphs. It calls a search tool, reads
three passages and returns a typed answer with its source, or says that there is none. This
repository measures how much time prefix caching saves in this loop, how much of that depends on the
prompt layout, and whether forcing valid output changes answer quality. No GPU is used.

## Results
`python run.py` writes the tables to [`results/summary.md`](results/summary.md) and all data to
`results/results.json`. This page repeats no numbers; the summary shows:

| Question | Shown in the summary |
|---|---|
| How much time does the cache save? | median time per condition, and the paired share of time saved |
| How much depends on the layout? | tokens reused in each step of the loop, per layout |
| Does forced valid output change quality? | each metric in both modes, and the paired difference |
| Are errors due to search or to the model? | retrieval hits, and token F1 given a hit |
| What does an output token cost? | measured price, two fitted cost models and their errors |

![Mean time per question, input processing and generation](results/time_per_question.png)

How to read them:
- **Check for a load warning.** If other programs kept the processor busy, the summary and the figure
  say so. The times must then not be used; token counts and validity remain usable.
- **Compare times within a layout.** The two layouts can lead to different queries, passages and
  output lengths, so their total times do not isolate the effect of the layout.
- **Valid output is not correct output.** The mask fixes the format; the other metrics show quality.
- **The price ratio can be withheld.** It is given only if at least six questions were fitted and the
  fitted output price is within 20% of generation time divided by output tokens.

## How it works
1. **Search.** 300 paragraphs of SQuAD 2.0 are embedded and stored in Qdrant (in-process).
2. **Tool loop.** The model writes a search call. The program validates it, runs the search and appends
   the top three passages. The model then writes `{answerable, answer, passage_id}`, without retries.
3. **Output modes.** *Free* output is only validated afterwards. *Constrained* output uses a token mask
   that blocks every token that would leave the schema. Both modes get the same prompt.
4. **Layouts and cache.** The question comes after the instructions (*stable first*) or before them
   (*variable first*). The cache keeps the key-value states of the last sequence and reuses the
   longest common prefix.

The timing runs come first, in random order. Their speed sets the number of quality questions.

## Deviations from the plan
- The question is repeated at the end of both layouts, because the small model did not follow a
  question that it saw only before the instructions.
- Each condition is timed once per question, not repeatedly. The time goes into more questions.
- The constrained quality runs of the timing questions are taken from the timing runs.
- The planned cost model (input and output tokens) is reported beside one with a fixed time per request.
- Shares have Wilson intervals, because a bootstrap interval has no width if all answers agree.

## How to reproduce
```
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python run.py --download   # once: pinned revisions into assets/, needs a network
pytest                     # one tokenizer test is skipped without assets/
python run.py              # full study, offline; waits up to two minutes for the load to drop
python run.py --quick      # short run, writes separate files
```
The full study is planned to stay under 15 minutes. `results/README.md` explains all entries.

## Limits
- One small model, one processor, one dataset, few questions. The plan is 50 quality and 12 timing
  questions; a slow machine gets fewer, and the summary gives the counts.
- Only paragraphs of at most 700 characters are used. "Unanswerable" refers to the source paragraph only.
- The mask allows one spelling of the JSON object, so it is stricter than the schema.
- The price ratio depends on how well one-token steps and long inputs use several threads on this
  processor; `speed_check` in the results shows both. Timings are not prices of a commercial service.

## Sources
- `HuggingFaceTB/SmolLM2-360M-Instruct`, revision `a10cc15`, Apache 2.0
- `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a24`, Apache 2.0
- `rajpurkar/squad_v2`, revision `3ffb306`, CC BY-SA 4.0; code: MIT
