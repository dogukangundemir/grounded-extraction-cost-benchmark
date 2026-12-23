"""Environment description, summary tables and figure."""

import platform
import re
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import psutil
import torch
from matplotlib.figure import Figure

PACKAGES = ("torch", "transformers", "tokenizers", "sentence-transformers", "qdrant-client")
IDLE_LOAD = 1.0
SUMMARY_METRICS = (
    "valid_call",
    "valid_answer",
    "retrieval_hit",
    "exact_match",
    "token_f1",
    "token_f1_given_hit",
    "correct_citation",
    "correct_abstention",
)


def environment() -> dict:
    """Describe the machine and the main package versions."""
    source = Path("/proc/cpuinfo")
    text = source.read_text(encoding="utf-8") if source.exists() else ""
    name = re.search(r"^model name\s*:\s*(.+)$", text, flags=re.MULTILINE)
    return {
        "processor": name[1].strip() if name else platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "largest_thread_count": torch.get_num_threads(),
        "load_average_before_the_run": psutil.getloadavg()[0],
        "python": platform.python_version(),
        "packages": {package: version(package) for package in PACKAGES},
    }


def _estimate_text(item: dict) -> str:
    if item["value"] is None:
        return "not available"
    if "count" in item:
        return f"{item['count']} of {item['n']} [{item['low']:.2f}, {item['high']:.2f}]"
    if item["low"] is None:
        return f"{item['value']:.3f} (n = {item['n']}, no interval)"
    return f"{item['value']:.3f} [{item['low']:.3f}, {item['high']:.3f}]"


def _cost_lines(cost: dict) -> list[str]:
    if "error" in cost:
        return [f"- Cost model: no result, because {cost['error']}."]
    lines = [
        f"- Measured directly on the {cost['fit_questions']} fitted questions: "
        f"{cost['measured_input_milliseconds_per_token']:.2f} ms per processed input token, "
        f"{cost['measured_output_milliseconds_per_token']:.1f} ms per output token."
    ]
    for name, model in cost["models"].items():
        ratio = model["output_to_input_price_ratio"]
        shown = f"withheld ({model['ratio_withheld_because']})" if ratio is None else f"{ratio:.1f}"
        by_layout = ", ".join(
            f"{layout.replace('_', ' ')} {error:.1%}"
            for layout, error in model["held_out_median_relative_error_per_run_by_layout"].items()
        )
        lines.append(
            f"- Cost model {name.replace('_', ' ')}: "
            f"{model['input_milliseconds_per_token']:.2f} ms per processed input token, "
            f"{model['output_milliseconds_per_token']:.1f} ms per output token, "
            f"{model['fixed_seconds_per_request']:.2f} s per request, price ratio {shown}, "
            f"median held-out error {model['held_out_median_relative_error_per_run']:.1%} "
            f"per run ({by_layout})."
        )
    return lines


def summary_text(results: dict) -> str:
    """Return the main results as Markdown tables."""
    load, plan = results["environment"]["load_average_before_the_run"], results["plan"]
    lines = ["# Measured results", ""]
    if not results["checks"]["machine_idle"]:
        lines += [f"**The machine was busy (load average {load:.1f}); do not use the times.**", ""]
    lines += [
        f"{results['environment']['processor']}, load average {load:.1f} before the run, "
        f"{plan['quality_questions']} quality and {plan['timing_questions']} timing questions.",
        "",
        "| Layout | Cache | Median time (quartiles) | Input | Generation | Input tokens reused |",
        "|---|---|---|---|---|---|",
    ]
    for row in results["timing"]["conditions"]:
        quartiles = f"{row['quartile_1_seconds']:.2f} to {row['quartile_3_seconds']:.2f}"
        lines.append(
            f"| {row['layout'].replace('_', ' ')} | {'on' if row['cached'] else 'off'} "
            f"| {row['median_seconds']:.2f} s ({quartiles}) | {row['mean_input_seconds']:.2f} s "
            f"| {row['mean_output_seconds']:.2f} s | {row['reused_share']:.0%} |"
        )
    lines += ["", "| Layout, cache on | Loop step | Prompt tokens | Reused |", "|---|---|---|---|"]
    for layout, steps in results["timing"]["reuse_by_step"].items():
        for step, item in steps.items():
            lines.append(
                f"| {layout.replace('_', ' ')} | {step.replace('_', ' ')} "
                f"| {item['mean_prompt_tokens']:.0f} | {item['mean_reused_tokens']:.0f} |"
            )
    lines += [
        "",
        "Outputs on the timing questions. Fewer distinct search calls than questions mean that the "
        "model did not follow the question.",
        "",
        "| Layout | Distinct search calls | Retrieval hit | Valid answer | Token F1 |",
        "|---|---|---|---|---|",
    ]
    for layout, item in results["layout_outputs"].items():
        names = ("retrieval_hit", "valid_answer", "token_f1")
        cells = " | ".join(_estimate_text(item["scores"][name]) for name in names)
        calls = f"{item['distinct_search_calls']} of {item['questions']}"
        lines.append(f"| {layout.replace('_', ' ')} | {calls} | {cells} |")
    lines += ["", "| Metric | Free | Constrained | Difference |", "|---|---|---|---|"]
    modes = [results["quality"][name] for name in ("free", "constrained", "constrained_minus_free")]
    for metric in SUMMARY_METRICS:
        cells = " | ".join(_estimate_text(mode[metric]) for mode in modes)
        lines.append(f"| {metric.replace('_', ' ')} | {cells} |")
    search_only = _estimate_text(results["retrieval_hit_with_question_as_query"])
    lines += ["", f"- Retrieval hit with the question itself as the query: {search_only}."]
    for layout, saving in results["timing"]["relative_saving"].items():
        total, reading = (_estimate_text(saving[k]) for k in ("total_seconds", "input_seconds"))
        name = layout.replace("_", " ")
        lines.append(f"- Share of time saved by the cache, {name}: {total}; input only: {reading}.")
    return "\n".join([*lines, *_cost_lines(results["cost_model"]), ""])


def plot_time(runs: pd.DataFrame, path: Path, idle: bool) -> None:
    """Draw the mean time per question by phase; the title marks a run on a busy machine."""
    figure = Figure(figsize=(8, 4.2))
    axes = figure.subplots()
    groups = runs.groupby(["layout", "cached"])
    means = groups[["input_seconds", "output_seconds"]].mean()
    x, reading, writing = range(len(means)), means["input_seconds"], means["output_seconds"]
    axes.bar(x, reading, width=0.6, color="#33658a", label="input processing (mean)")
    axes.bar(x, writing, 0.6, bottom=reading, color="#f6ae2d", label="generation (mean)")
    axes.scatter(
        groups.ngroup(), runs["model_seconds"], s=9, color="black", alpha=0.45, label="single runs"
    )
    names = [f"{a.replace('_', ' ')}\ncache {'on' if b else 'off'}" for a, b in means.index]
    axes.set_xticks(x, names)
    axes.set_ylabel("seconds per question")
    warning = "" if idle else "\nBusy machine: do not use these times"
    axes.set_title(f"Language model time per question{warning}")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    figure.savefig(path, dpi=150, bbox_inches="tight")
