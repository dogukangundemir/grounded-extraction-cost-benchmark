"""The study: size planning, quality runs, timing runs, checks and summaries."""

import random
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from grounded_extraction import retrieval
from grounded_extraction.engine import PrefixCache
from grounded_extraction.loop import OUTPUT_LIMIT, Assistant, Layout, Trace
from grounded_extraction.metrics import (
    estimate,
    exact_match,
    fit_cost,
    independent_spread,
    proportion,
    token_f1,
)
from grounded_extraction.retrieval import Question

MODES = {"free": False, "constrained": True}
STEPS = ("search_call", "answer")
COUNTERS = ("processed_tokens", "reused_tokens", "output_tokens", "input_seconds", "output_seconds")
FRACTIONAL_METRICS = {"token_f1", "token_f1_given_hit"}
COST_MODELS = {"without_fixed_time": False, "with_fixed_time": True}
FEWEST_FIT_QUESTIONS = 6
PRICE_TOLERANCE = 0.2
LOGIT_TOLERANCE = 1e-3
TIME_LIMIT = 900.0
TIMING_SHARE = 0.65
SAFETY_FACTOR = 1.25
CLOSING_SECONDS = 20.0


@dataclass(frozen=True)
class Settings:
    """Size of the study. The question counts may be reduced by the timing checks."""

    quality_questions: int = 50
    timing_questions: int = 12
    paragraphs: int = 300
    seed: int = 2026


def plan_timing(question_seconds: float, settings: Settings, available: float) -> int:
    """Return the even number of timing questions that fit into `TIMING_SHARE` of the time."""
    affordable = int(TIMING_SHARE * available / question_seconds)
    return max(2, min(settings.timing_questions, affordable - affordable % 2))


def plan_quality(
    run_seconds: float, timing_questions: int, settings: Settings, available: float
) -> tuple[int, float]:
    """Return the even number of quality questions that fit and the predicted seconds.

    A question needs one run per output mode. The constrained run of a timing question exists
    already, so all timing questions are always part of the quality questions.
    """
    runs = int((available - CLOSING_SECONDS) / (SAFETY_FACTOR * run_seconds))
    affordable = (runs + timing_questions) // 2
    count = min(settings.quality_questions, affordable - affordable % 2)
    count = max(timing_questions, count)
    return count, (2 * count - timing_questions) * run_seconds


def schedule(questions: int, seed: int) -> list[tuple[int, Layout, bool]]:
    """Return every (question, layout, cached) run once, in random order.

    A question meets the cache of a layout only once, so its own text is never reused.
    """
    runs = list(product(range(questions), Layout, (False, True)))
    random.Random(seed).shuffle(runs)
    return runs


def score(question: Question, trace: Trace) -> dict[str, float | None]:
    """Score one trace; a metric is None where it does not apply to the question."""
    reply, known = trace.answer, bool(question.answers)
    answered = reply is not None and reply.answerable
    hit = question.paragraph_id in {passage.id for passage in trace.passages}
    cited = answered and trace.passages[reply.passage_id - 1].id == question.paragraph_id
    f1 = token_f1(reply.answer, question.answers) if known and answered else 0.0
    row = {
        "valid_call": trace.call is not None,
        "valid_answer": reply is not None,
        "cut_off": any(not generation.finished for generation in trace.generations),
        "retrieval_hit": hit,
        "answered": answered if known else None,
        "exact_match": answered and exact_match(reply.answer, question.answers) if known else None,
        "token_f1": f1 if known else None,
        "token_f1_given_hit": f1 if known and hit else None,
        "correct_citation": cited if known else None,
        "correct_abstention": None if known else reply is not None and not answered,
    }
    return {name: None if value is None else float(value) for name, value in row.items()}


def describe(question: Question, trace: Trace) -> dict:
    """Return the outputs, the retrieved paragraphs and the scores of one run."""
    found, source = [passage.id for passage in trace.passages], question.paragraph_id
    return {
        "question_id": question.id,
        "outputs": trace.outputs,
        "source_paragraph": source,
        "retrieved_paragraphs": found,
        "source_rank": found.index(source) + 1 if source in found else None,
        "scores": score(question, trace),
        "trace": trace,
    }


def run_quality(
    assistant: Assistant, questions: list[Question], timing: list[dict], cache: PrefixCache
) -> list[dict]:
    """Answer every question in both output modes with the cache on.

    The constrained runs of the timing questions are taken from the cached stable-first runs.
    """
    known = {
        row["question"]: row["trace"]
        for row in timing
        if row["cached"] and row["layout"] == Layout.STABLE_FIRST
    }
    rows = []
    for (number, question), (mode, constrained) in product(enumerate(questions), MODES.items()):
        trace = known.get(number) if constrained else None
        if trace is None:
            trace = assistant.answer(question.text, Layout.STABLE_FIRST, constrained, cache)
        rows.append({"mode": mode} | describe(question, trace))
    return rows


def summarise_scores(table: pd.DataFrame) -> dict:
    """Estimate every metric: Wilson intervals for shares and bootstrap intervals for F1."""
    return {
        metric: (estimate if metric in FRACTIONAL_METRICS else proportion)(table[metric].dropna())
        for metric in table
    }


def summarise_quality(rows: list[dict]) -> dict:
    """Estimate every metric per mode and the paired difference between the modes."""
    tables = {
        mode: pd.DataFrame([row["scores"] for row in rows if row["mode"] == mode], dtype=float)
        for mode in MODES
    }
    difference = tables["constrained"] - tables["free"]
    return {mode: summarise_scores(table) for mode, table in tables.items()} | {
        "constrained_minus_free": {
            metric: estimate(difference[metric].dropna()) for metric in difference
        }
    }


def run_timing(
    assistant: Assistant,
    questions: list[Question],
    caches: dict[Layout, PrefixCache],
    seed: int,
) -> list[dict]:
    """Time the constrained loop for each layout with the cache on and off."""
    rows = []
    for run in schedule(len(questions), seed):
        question, layout, cached = run
        cache = caches[layout] if cached else None
        trace = assistant.answer(questions[question].text, layout, True, cache)
        row = dict(zip(("question", "layout", "cached"), run, strict=True))
        row |= {name: trace.total(name) for name in COUNTERS}
        row["model_seconds"] = row["input_seconds"] + row["output_seconds"]
        row["total_seconds"] = row["model_seconds"] + trace.search_seconds
        row["requests"] = [
            {name: getattr(generation, name) for name in COUNTERS}
            for generation in trace.generations
        ]
        rows.append(row | describe(questions[question], trace))
    return rows


def summarise_layouts(rows: list[dict]) -> dict:
    """Compare the outputs of both layouts on the timing questions.

    The uncached run of each question is enough, because the checks compare the cached outputs.
    Fewer distinct search calls than questions show that the model did not follow the question.
    """
    result = {}
    for layout in Layout:
        runs = [row for row in rows if row["layout"] == layout and not row["cached"]]
        scores = pd.DataFrame([row["scores"] for row in runs], dtype=float)
        result[str(layout)] = {
            "questions": len(runs),
            "distinct_search_calls": len({row["outputs"][0] for row in runs}),
            "distinct_passage_lists": len({tuple(row["retrieved_paragraphs"]) for row in runs}),
            "scores": summarise_scores(scores),
        }
    return result


def calls_follow_questions(layouts: dict) -> bool:
    """Return whether every layout has a different search call for each timing question."""
    return all(item["distinct_search_calls"] == item["questions"] for item in layouts.values())


def summarise_timing(frame: pd.DataFrame) -> dict:
    """Summarise each condition and the paired saving of the cache for each layout."""
    conditions, saving = [], {}
    for (layout, cached), group in frame.groupby(["layout", "cached"]):
        means = {f"mean_{name}": float(group[name].mean()) for name in COUNTERS}
        reused, processed = means["mean_reused_tokens"], means["mean_processed_tokens"]
        low, median, high = group["total_seconds"].quantile([0.25, 0.5, 0.75])
        model_seconds = means["mean_input_seconds"] + means["mean_output_seconds"]
        means["mean_total_seconds"] = float(group["total_seconds"].mean())
        means["generation_share"] = means["mean_output_seconds"] / model_seconds
        summary = {"layout": str(layout), "cached": bool(cached), "runs": len(group)}
        summary |= {"median_seconds": median, "quartile_1_seconds": low, "quartile_3_seconds": high}
        conditions.append(summary | {"reused_share": reused / (reused + processed)} | means)
    for layout, column in product(Layout, ("total_seconds", "input_seconds")):
        group = frame[frame["layout"] == layout]
        means = group.pivot_table(index="question", columns="cached", values=column)
        relative = estimate(1.0 - means[True] / means[False], np.median)
        saving.setdefault(str(layout), {})[column] = relative
    return {"conditions": conditions, "relative_saving": saving}


def summarise_reuse(rows: list[dict]) -> dict:
    """Return mean prompt and reused tokens of the cached runs for each layout and loop step.

    Reuse in the first step comes from the previous question, reuse in the second step mostly
    from the first step of the same question.
    """
    result = {}
    for layout in Layout:
        runs = [row["requests"] for row in rows if row["layout"] == layout and row["cached"]]
        result[str(layout)] = {}
        for number, step in enumerate(STEPS):
            requests = [run[number] for run in runs if len(run) > number]
            if requests:
                reused = float(np.mean([item["reused_tokens"] for item in requests]))
                processed = float(np.mean([item["processed_tokens"] for item in requests]))
                result[str(layout)][step] = {
                    "mean_prompt_tokens": reused + processed,
                    "mean_reused_tokens": reused,
                }
    return result


def ratio_objection(a: float, b: float, measured_b: float, questions: int) -> str | None:
    """Return why the price ratio b / a must be withheld, or None if it can be reported."""
    if questions < FEWEST_FIT_QUESTIONS:
        return f"fewer than {FEWEST_FIT_QUESTIONS} questions were fitted"
    if a <= 0 or b <= 0:
        return "a fitted price is not positive"
    if abs(b - measured_b) > PRICE_TOLERANCE * measured_b:
        return f"the fitted output price is more than {PRICE_TOLERANCE:.0%} off the measured one"
    return None


def evaluate_cost_model(rows: list[dict]) -> dict:
    """Fit on the requests of the first half of the questions and predict the second half.

    The model is fitted without and with a fixed time per request. A low held-out error does not
    prove the prices, so the output price is also compared with output seconds / output tokens.
    The search call and the answer are separate requests with different lengths. The error is
    given per request and per run, where a run is the sum of its requests. It is also given per
    layout, because a layout with equal outputs for all questions is easier to predict.
    """
    frame = pd.DataFrame(
        [
            {"run": run, "question": row["question"], "layout": str(row["layout"])} | request
            for run, row in enumerate(rows)
            for request in row["requests"]
        ]
    )
    frame["seconds"] = frame["input_seconds"] + frame["output_seconds"]
    first_half = frame["question"] < frame["question"].nunique() // 2
    fitting, held_out = frame[first_half], frame[~first_half]
    tokens = [fitting["processed_tokens"], fitting["output_tokens"]]
    questions, totals = fitting["question"].nunique(), fitting[list(COUNTERS)].sum()
    measured_a = float(totals["input_seconds"] / totals["processed_tokens"])
    measured_b = float(totals["output_seconds"] / totals["output_tokens"])
    result = {
        "fit_questions": questions,
        "fit_requests": len(fitting),
        "held_out_requests": len(held_out),
        "fit_output_token_spread": independent_spread(*tokens),
        "measured_input_milliseconds_per_token": 1000 * measured_a,
        "measured_output_milliseconds_per_token": 1000 * measured_b,
        "price_tolerance": PRICE_TOLERANCE,
    }

    def median_error(table: pd.DataFrame) -> float:
        return float(((table["predicted"] - table["seconds"]).abs() / table["seconds"]).median())

    fitted = {}
    for name, fixed_time in COST_MODELS.items():
        try:
            a, b, fixed = fit_cost(*tokens, fitting["seconds"], fixed_time)
        except ValueError as error:
            return result | {"error": str(error)}
        predicted = a * held_out["processed_tokens"] + b * held_out["output_tokens"] + fixed
        pairs = held_out[["layout", "run", "seconds"]].assign(predicted=predicted)
        runs = pairs.groupby(["layout", "run"])[["seconds", "predicted"]].sum()
        objection = ratio_objection(a, b, measured_b, questions)
        fitted[name] = {
            "input_milliseconds_per_token": 1000 * a,
            "output_milliseconds_per_token": 1000 * b,
            "fixed_seconds_per_request": fixed,
            "output_to_input_price_ratio": None if objection else b / a,
            "ratio_withheld_because": objection,
            "held_out_median_relative_error_per_request": median_error(pairs),
            "held_out_median_relative_error_per_run": median_error(runs),
            "held_out_median_relative_error_per_run_by_layout": {
                layout: median_error(group) for layout, group in runs.groupby(level="layout")
            },
        }
    return result | {"models": fitted}


def check_runs(quality: list[dict], timing: list[dict]) -> dict:
    """Check cached against uncached runs, the token accounting and the masked outputs."""
    uncached = {(row["question"], row["layout"]): row for row in timing if not row["cached"]}
    identical, gaps = True, []
    for row in (row for row in timing if row["cached"]):
        reference = uncached[row["question"], row["layout"]]
        left, right = row["trace"].generations, reference["trace"].generations
        identical &= [item.tokens for item in left] == [item.tokens for item in right]
        same_prompts = 1 + (left[0].tokens == right[0].tokens)
        pairs = list(zip(left, right, strict=False))[:same_prompts]
        gaps += [float(np.abs(a.first_logits - b.first_logits).max()) for a, b in pairs]
    distinct = list({id(row["trace"]): row for row in quality + timing}.values())
    requests = [item for row in distinct for item in row["trace"].generations]
    traces = [row["trace"] for row in distinct if row.get("mode") != "free"]
    masked = [
        (generation.finished, parsed is not None)
        for trace in traces
        for generation, parsed in zip(trace.generations, (trace.call, trace.answer), strict=False)
    ]
    completed = [valid for finished, valid in masked if finished]
    return {
        "generated_tokens_identical": identical,
        "compared_requests": len(gaps),
        "largest_logit_difference": max(gaps),
        "logit_tolerance": LOGIT_TOLERANCE,
        "logits_within_tolerance": max(gaps) <= LOGIT_TOLERANCE,
        "requests": len(requests),
        "token_accounting_exact": all(
            item.processed_tokens + item.reused_tokens == item.prompt_tokens for item in requests
        ),
        "masked_outputs_completed": len(completed),
        "masked_outputs_cut_off": len(masked) - len(completed),
        "completed_masked_outputs_all_valid": all(completed),
    }


def run_experiment(assets: Path, settings: Settings, started: float) -> dict:
    """Run the complete study and return the content of the results file.

    `started` is the `perf_counter` value from which the time limit counts. The warm-up of the
    caches sets the number of timing questions. The timing runs then set the number of quality
    questions; this uses their times only, before any quality metric is summarised.
    """
    results = {"assets": retrieval.check_assets(assets)}
    results["settings"] = asdict(settings) | {"output_token_limit": OUTPUT_LIMIT}
    frame = pd.read_parquet(assets / retrieval.DATASET / retrieval.VALIDATION_FILE)
    passages, (warm_up, *questions) = retrieval.select_subset(
        frame, settings.paragraphs, settings.quality_questions + 1, settings.seed
    )
    index = retrieval.PassageIndex(assets / retrieval.EMBEDDER, passages)
    assistant = Assistant.load(assets / retrieval.LANGUAGE_MODEL, index.search)

    results["speed_check"] = assistant.calibrate(warm_up.text)
    print(f"speed_check\n{pd.Series(results['speed_check'], dtype=object).to_string()}", flush=True)

    caches, warm_up_started = {layout: PrefixCache() for layout in Layout}, perf_counter()
    for layout, cache in caches.items():
        assistant.answer(warm_up.text, layout, True, cache)
    question_seconds = 2 * (perf_counter() - warm_up_started)
    timing_available = TIME_LIMIT - (perf_counter() - started)
    timing_count = plan_timing(question_seconds, settings, timing_available)
    print(f"{timing_count} timing questions, about {question_seconds:.0f} s each", flush=True)
    timing = run_timing(assistant, questions[:timing_count], caches, settings.seed)

    timing_frame = pd.DataFrame(timing)
    usual = timing_frame["cached"] & (timing_frame["layout"] == Layout.STABLE_FIRST)
    run_seconds = float(timing_frame.loc[usual, "total_seconds"].mean())
    available = TIME_LIMIT - (perf_counter() - started)
    count, predicted = plan_quality(run_seconds, timing_count, settings, available)
    results["plan"] = {
        "timing_seconds_available": timing_available,
        "timing_seconds_per_question_predicted": question_seconds,
        "timing_questions": timing_count,
        "quality_seconds_available": available,
        "quality_seconds_per_run": run_seconds,
        "quality_seconds_predicted": predicted,
        "quality_questions": count,
        "safety_factor": SAFETY_FACTOR,
        "budget_met": SAFETY_FACTOR * predicted + CLOSING_SECONDS <= available,
        "reduced": (count, timing_count)
        != (settings.quality_questions, settings.timing_questions),
    }
    print(f"{count} quality questions, about {predicted:.0f} s in total", flush=True)
    questions = questions[:count]
    quality = run_quality(assistant, questions, timing, caches[Layout.STABLE_FIRST])

    checks = check_runs(quality, timing)
    for row in quality + timing:
        del row["trace"]
    hits = [q.paragraph_id in {found.id for found in index.search(q.text)} for q in questions]
    results["quality"] = summarise_quality(quality)
    results["retrieval_hit_with_question_as_query"] = proportion(hits)
    results["timing"] = summarise_timing(timing_frame)
    results["timing"]["reuse_by_step"] = summarise_reuse(timing)
    results["layout_outputs"] = summarise_layouts(timing)
    checks["search_calls_follow_questions"] = calls_follow_questions(results["layout_outputs"])
    results["cost_model"] = evaluate_cost_model(timing)
    results |= {"quality_runs": quality, "timing_runs": timing}
    checks["runtime_seconds"] = perf_counter() - started
    checks["runtime_within_limit"] = checks["runtime_seconds"] < TIME_LIMIT
    checks["all_passed"] = all(value for value in checks.values() if isinstance(value, bool))
    return results | {"checks": checks}
