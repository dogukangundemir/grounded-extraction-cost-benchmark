"""Metrics, cost model, sampling and planning against hand-computed or library references."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from grounded_extraction.engine import Generation
from grounded_extraction.experiment import (
    Settings,
    calls_follow_questions,
    check_runs,
    evaluate_cost_model,
    plan_quality,
    plan_timing,
    schedule,
    score,
    summarise_layouts,
    summarise_reuse,
    summarise_timing,
)
from grounded_extraction.loop import Layout, Trace
from grounded_extraction.metrics import estimate, exact_match, fit_cost, proportion, token_f1
from grounded_extraction.report import SUMMARY_METRICS, summary_text
from grounded_extraction.retrieval import Passage, Question, select_subset
from grounded_extraction.structured import GroundedAnswer, SearchCall


def test_answer_metrics_by_hand() -> None:
    assert exact_match("The Danube!", ["Rhine", "danube"]) == 1.0
    assert exact_match("Danube river", ["Danube"]) == 0.0
    assert token_f1("the Danube river", ["Danube"]) == pytest.approx(2 / 3)
    assert token_f1("red red blue", ["red green", "x"]) == pytest.approx(2 / 5)


def test_bootstrap_interval_agrees_with_scipy() -> None:
    values = np.random.default_rng(4).normal(10, 2, size=41)
    ours = estimate(values)
    reference = stats.bootstrap((values,), np.mean, method="percentile").confidence_interval
    assert ours["value"] == pytest.approx(values.mean())
    assert (ours["low"], ours["high"]) == pytest.approx(tuple(reference), abs=0.06)


@pytest.mark.parametrize(("count", "n"), [(0, 8), (3, 8), (8, 8), (20, 50)])
def test_share_interval_agrees_with_scipy(count, n) -> None:
    ours = proportion([1.0] * count + [0.0] * (n - count))
    reference = stats.binomtest(count, n).proportion_ci(method="wilson")
    assert (ours["count"], ours["n"], ours["value"]) == (count, n, count / n)
    assert (ours["low"], ours["high"]) == pytest.approx(tuple(reference), abs=1e-9)


def test_cost_fit_by_hand() -> None:
    """100 more input tokens cost 0.2 s and 10 more output tokens cost 0.5 s, so a = 0.002,
    b = 0.05 and the fixed part is 0.8 - 0.2 - 0.5 = 0.1 s."""
    fixed = zip((100, 10, 0.8), (200, 10, 1.0), (100, 20, 1.3), strict=True)
    assert fit_cost(*fixed, fixed_time=True) == pytest.approx((0.002, 0.05, 0.1))
    plain = zip((100, 10, 0.7), (200, 10, 0.9), (100, 20, 1.2), strict=True)
    assert fit_cost(*plain, fixed_time=False) == pytest.approx((0.002, 0.05, 0.0))


def _timed(question: int, requests: list[tuple[int, int, float, float]]) -> dict:
    names = ("processed_tokens", "output_tokens", "input_seconds", "output_seconds")
    rows = [dict(zip(names, request, strict=True)) | {"reused_tokens": 0} for request in requests]
    return {"question": question, "layout": Layout.STABLE_FIRST, "requests": rows}


def _cost_example(questions: int = 12) -> dict:
    """2 ms per input token and 50 ms per output token; one held-out request is 0.7 s slower."""
    first = [(100, 10, 0.2, 0.5), (200, 10, 0.4, 0.5), (100, 20, 0.2, 1.0)]
    second = [(100, 10, 0.9, 0.5), (200, 10, 0.4, 0.5)]
    half = questions // 2
    return evaluate_cost_model([_timed(i, first if i < half else second) for i in range(questions)])


def test_cost_model_by_hand() -> None:
    result = _cost_example()
    assert (result["fit_requests"], result["held_out_requests"]) == (18, 12)
    assert result["measured_output_milliseconds_per_token"] == pytest.approx(50)
    assert set(result["models"]) == {"without_fixed_time", "with_fixed_time"}
    for model in result["models"].values():
        assert model["output_to_input_price_ratio"] == pytest.approx(25)
        assert model["ratio_withheld_because"] is None
        assert model["held_out_median_relative_error_per_request"] == pytest.approx(0.25)
        assert model["held_out_median_relative_error_per_run"] == pytest.approx(0.7 / 2.3)
        by_layout = model["held_out_median_relative_error_per_run_by_layout"]
        assert by_layout == {"stable_first": pytest.approx(0.7 / 2.3)}


def test_price_ratio_is_withheld_if_the_fixed_term_absorbs_output_cost() -> None:
    """Each output takes 1 s + 20 ms per token: 95 ms per token on average, but the fit gives
    b = 20 ms with a fixed time and 0.62 / 11 s = 56 ms without it."""
    requests = [(100, 10, 0.2, 1.2), (200, 10, 0.4, 1.2), (100, 20, 0.2, 1.4)]
    result = evaluate_cost_model([_timed(i, requests) for i in range(12)])
    assert result["measured_output_milliseconds_per_token"] == pytest.approx(95)
    plain, fixed = (result["models"][name] for name in ("without_fixed_time", "with_fixed_time"))
    assert plain["output_milliseconds_per_token"] == pytest.approx(620 / 11)
    assert fixed["output_milliseconds_per_token"] == pytest.approx(20)
    for model in (plain, fixed):
        assert model["output_to_input_price_ratio"] is None
        assert "off the measured one" in model["ratio_withheld_because"]


def test_price_ratio_is_withheld_for_few_questions() -> None:
    for model in _cost_example(questions=10)["models"].values():
        assert model["output_to_input_price_ratio"] is None
        assert model["ratio_withheld_because"] == "fewer than 6 questions were fitted"


def test_reuse_is_split_by_loop_step() -> None:
    def row(cached: bool, *reused: int) -> dict:
        requests = [{"processed_tokens": 100 - count, "reused_tokens": count} for count in reused]
        return {"layout": Layout.STABLE_FIRST, "cached": cached, "requests": requests}

    summary = summarise_reuse([row(True, 80, 50), row(True, 90), row(False, 0, 0)])
    assert summary["stable_first"] == {
        "search_call": {"mean_prompt_tokens": 100.0, "mean_reused_tokens": 85.0},
        "answer": {"mean_prompt_tokens": 100.0, "mean_reused_tokens": 50.0},
    }


def test_layout_summary_exposes_repeated_search_calls() -> None:
    """In the variable-first layout both questions get the same call and the same passages."""
    rows = []
    for layout, calls in ((Layout.STABLE_FIRST, "ab"), (Layout.VARIABLE_FIRST, "aa")):
        for question, call in enumerate(calls):
            row = {"layout": layout, "outputs": [call, "answer"]}
            row |= {"retrieved_paragraphs": [call], "scores": {"token_f1": float(question)}}
            rows += [row | {"cached": False}, row | {"cached": True, "outputs": ["unused"]}]
    layouts = summarise_layouts(rows)
    stable, variable = layouts.values()
    assert calls_follow_questions({"stable_first": stable})
    assert not calls_follow_questions(layouts)
    assert (stable["questions"], stable["distinct_search_calls"]) == (2, 2)
    assert (variable["questions"], variable["distinct_search_calls"]) == (2, 1)
    assert (stable["distinct_passage_lists"], variable["distinct_passage_lists"]) == (2, 1)
    assert variable["scores"]["token_f1"] == {"value": 0.5, "low": None, "high": None, "n": 2}


@pytest.mark.parametrize(
    "requests",
    [
        [(1214, 38, 12.1), (371, 38, 8.1), (1374, 40, 13.7), (933, 40, 12.1)],
        [(100, 10, 1.0), (200, 20, 2.1), (300, 30, 2.9)],
    ],
    ids=["two-token spread", "output follows input"],
)
def test_cost_model_reports_an_error_without_independent_output_lengths(requests) -> None:
    timed = [(*request, 1.0) for request in requests]
    result = evaluate_cost_model([_timed(0, timed), _timed(1, timed)])
    assert "error" in result and "models" not in result
    assert result["fit_output_token_spread"] < 2.0


def test_schedule_holds_every_condition_once_in_a_reproducible_random_order() -> None:
    runs = schedule(3, seed=1)
    assert len(set(runs)) == len(runs) == 3 * 4
    assert runs == schedule(3, seed=1) != sorted(runs)


def test_timing_plan_uses_its_share_of_the_time() -> None:
    """65% of 800 s are 520 s."""
    assert plan_timing(40.0, Settings(), 800) == 12
    assert plan_timing(50.0, Settings(), 800) == 10
    assert plan_timing(70.0, Settings(), 800) == 6
    assert plan_timing(1000.0, Settings(), 800) == 2


def test_quality_plan_counts_existing_runs_and_keeps_a_safety_margin() -> None:
    """(520 - 20) / 1.25 = 400 s allow 80 runs of 5 s; with 12 existing runs that is 46 pairs."""
    assert plan_quality(5.0, 12, Settings(), 520) == (46, pytest.approx(80 * 5.0))
    assert plan_quality(4.0, 12, Settings(), 520) == (50, pytest.approx(88 * 4.0))
    assert plan_quality(100.0, 12, Settings(), 520) == (12, pytest.approx(12 * 100.0))


@pytest.mark.parametrize("idle", [True, False])
def test_summary_shows_the_measured_values_and_flags_a_busy_machine(idle) -> None:
    value = {"value": 0.25, "low": 0.1, "high": 0.4, "n": 8}
    condition = {"layout": "stable_first", "cached": True, "reused_share": 0.75}
    condition |= {"median_seconds": 4.0, "quartile_1_seconds": 3.0, "quartile_3_seconds": 5.0}
    condition |= {"mean_input_seconds": 1.0, "mean_output_seconds": 3.0}
    saving = {"stable_first": {"total_seconds": value, "input_seconds": value}}
    modes = ("free", "constrained", "constrained_minus_free")
    layout = {"questions": 4, "distinct_search_calls": 1}
    layout["scores"] = dict.fromkeys(SUMMARY_METRICS, value | {"low": None, "high": None, "n": 4})
    reuse = {"search_call": {"mean_prompt_tokens": 540.0, "mean_reused_tokens": 501.0}}
    text = summary_text(
        {
            "environment": {"processor": "Example", "load_average_before_the_run": 0.2},
            "plan": {"quality_questions": 8, "timing_questions": 4},
            "checks": {"machine_idle": idle},
            "timing": {
                "conditions": [condition],
                "relative_saving": saving,
                "reuse_by_step": {"stable_first": reuse},
            },
            "layout_outputs": {"variable_first": layout},
            "retrieval_hit_with_question_as_query": value | {"count": 2},
            "quality": {mode: dict.fromkeys(SUMMARY_METRICS, value) for mode in modes},
            "cost_model": _cost_example() if idle else {"error": "a reason"},
        }
    )
    assert "| stable first | on | 4.00 s (3.00 to 5.00) | 1.00 s | 3.00 s | 75% |" in text
    assert "| stable first | search call | 540 | 501 |" in text
    assert text.count("0.250 [0.100, 0.400]") == 3 * len(SUMMARY_METRICS) + 2
    assert "as the query: 2 of 8 [0.10, 0.40]." in text
    assert "| variable first | 1 of 4 | 0.250 (n = 4, no interval) |" in text
    prices = "2.00 ms per processed input token, 50.0 ms per output token"
    fit = "price ratio 25.0, median held-out error 30.4% per run"
    assert (text.count(prices), text.count(fit)) == ((3, 2) if idle else (0, 0))
    assert ("no result, because a reason" in text) != idle
    assert ("machine was busy" in text) != idle


def _trace(tokens: list[int], shift: float, finished: bool = True) -> Trace:
    """Two requests of ten prompt tokens each, with a valid call and a valid refusal."""
    request = Generation(
        tokens=tokens,
        finished=finished,
        prompt_tokens=10,
        processed_tokens=4,
        reused_tokens=6,
        output_tokens=len(tokens) + finished,
        input_seconds=1.0,
        output_seconds=1.0,
        first_logits=np.array([1.0, 2.0 + shift]),
    )
    call = SearchCall(tool="search", query="x")
    refusal = GroundedAnswer(answerable=False, answer="", passage_id=None)
    return Trace(generations=[request, request], call=call, answer=refusal)


def test_checks_accept_equal_runs_and_report_differences() -> None:
    def check(cached: Trace) -> dict:
        row = {"question": 0, "layout": Layout.STABLE_FIRST}
        plain = row | {"cached": False, "trace": _trace([1, 2], 0.0)}
        return check_runs([], [plain, row | {"cached": True, "trace": cached}])

    good = check(_trace([1, 2], 0.0005))
    assert good["generated_tokens_identical"] and good["compared_requests"] == 2
    assert good["largest_logit_difference"] == pytest.approx(0.0005)
    assert good["logits_within_tolerance"] and good["token_accounting_exact"]
    assert good["masked_outputs_completed"] == 4 and good["completed_masked_outputs_all_valid"]
    bad = check(_trace([1, 3], 0.5, finished=False))
    assert not bad["generated_tokens_identical"] and not bad["logits_within_tolerance"]
    assert bad["compared_requests"] == 1 and bad["masked_outputs_cut_off"] == 2


def test_timing_summary_by_hand() -> None:
    names = ["question", "layout", "cached", "processed_tokens", "reused_tokens"]
    names += ["output_tokens", "input_seconds", "output_seconds", "total_seconds"]
    rows = [
        (0, layout, cached, 25 if cached else 100, 75 if cached else 0, 10, reading, 3.0, total)
        for layout in Layout
        for cached, reading, total in ((False, 2.0, 5.0), (True, 1.0, 4.0))
    ]
    summary = summarise_timing(pd.DataFrame(rows, columns=names))
    plain, cached = summary["conditions"][:2]
    assert (plain["reused_share"], cached["reused_share"]) == (0.0, 0.75)
    assert (plain["generation_share"], cached["generation_share"]) == (0.6, 0.75)
    assert plain["median_seconds"] == plain["mean_total_seconds"] == 5.0
    saving = summary["relative_saving"]["stable_first"]
    assert saving["total_seconds"]["value"] == pytest.approx(0.2)
    assert saving["input_seconds"]["value"] == pytest.approx(0.5)
    assert saving["input_seconds"]["low"] is None


def test_scores_separate_search_and_model_errors() -> None:
    found = {
        "call": SearchCall(tool="search", query="x"),
        "passages": [Passage(name, "") for name in ("p1", "p2", "p3")],
    }
    reply = GroundedAnswer(answerable=True, answer="the Danube", passage_id=2)
    refusal = GroundedAnswer(answerable=False, answer="", passage_id=None)
    known, unknown = Question("1", "?", ("Danube",), "p2"), Question("2", "?", (), "p9")

    good = score(known, Trace(**found, answer=reply))
    assert good["exact_match"] == good["correct_citation"] == good["retrieval_hit"] == 1.0
    assert good["correct_abstention"] is None
    refused = score(known, Trace(**found, answer=refusal))
    assert refused["valid_answer"] == 1.0 and refused["token_f1"] == refused["answered"] == 0.0
    abstained = score(unknown, Trace(**found, answer=refusal))
    assert abstained["correct_abstention"] == 1.0 and abstained["retrieval_hit"] == 0.0
    failed = score(unknown, Trace())
    assert failed["valid_call"] == failed["valid_answer"] == failed["correct_abstention"] == 0.0


def test_subset_is_balanced_deterministic_and_uses_each_paragraph_once() -> None:
    rows = [
        {
            "id": f"{number}-{texts}",
            "context": f"paragraph {number}",
            "question": " question ",
            "answers": {"text": np.array(texts, dtype=object)},
        }
        for number in range(30)
        for texts in (["yes", "yes"], [])
    ]
    passages, questions = select_subset(pd.DataFrame(rows), 20, 10, seed=5)
    assert (passages, questions) == select_subset(pd.DataFrame(rows), 20, 10, seed=5)
    assert [question.answers for question in questions] == [("yes",), ()] * 5
    texts = {passage.id: passage.text for passage in passages}
    sources = [texts[question.paragraph_id] for question in questions]
    assert sources == [f"paragraph {question.id.split('-')[0]}" for question in questions]
    assert len(set(sources)) == 10
