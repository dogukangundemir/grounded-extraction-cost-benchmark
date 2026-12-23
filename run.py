"""Reproduce every result: `python run.py`, or `python run.py --quick` for a short run."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter, sleep

os.environ["TOKENIZERS_PARALLELISM"] = "false"
if "--download" not in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"

import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

from grounded_extraction.experiment import Settings, run_experiment  # noqa: E402
from grounded_extraction.report import (  # noqa: E402
    IDLE_LOAD,
    environment,
    plot_time,
    summary_text,
)
from grounded_extraction.retrieval import download_assets  # noqa: E402

ROOT = Path(__file__).resolve().parent
LONGEST_WAIT = 120.0


def wait_for_idle() -> None:
    """Wait at most `LONGEST_WAIT` seconds for the load of earlier programs to drop."""
    started = perf_counter()
    while psutil.getloadavg()[0] > IDLE_LOAD and perf_counter() - started < LONGEST_WAIT:
        sleep(2)


def main() -> int:
    """Run the study, write the results and return 1 if a check failed."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--quick", action="store_true", help="short run with few questions")
    parser.add_argument("--download", action="store_true", help="only download the assets")
    options = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    if options.download:
        download_assets(ROOT / "assets")
        return 0
    usable = len(os.sched_getaffinity(0))
    torch.set_num_threads(min(psutil.cpu_count(logical=False) or usable, usable))
    short = Settings(quality_questions=6, timing_questions=2)
    settings = short if options.quick else Settings()
    waiting_since = perf_counter()
    if not options.quick:
        wait_for_idle()
    started = perf_counter()
    machine = environment() | {"seconds_waited_for_idle": started - waiting_since}
    load = machine["load_average_before_the_run"]
    if load > IDLE_LOAD:
        print(f"WARNING: load average {load:.1f}; the times will be marked unusable", flush=True)
    results = {"environment": machine} | run_experiment(ROOT / "assets", settings, started)
    results["checks"]["machine_idle"] = load <= IDLE_LOAD

    prefix = "quick_" if options.quick else ""
    text, summary = json.dumps(results, indent=2, ensure_ascii=False), summary_text(results)
    (ROOT / "results" / f"{prefix}results.json").write_text(text + "\n", encoding="utf-8")
    (ROOT / "results" / f"{prefix}summary.md").write_text(summary, encoding="utf-8")
    timing_runs = pd.DataFrame(results["timing_runs"])
    figure = ROOT / "results" / f"{prefix}time_per_question.png"
    plot_time(timing_runs, figure, idle=results["checks"]["machine_idle"])
    print(f"{summary}\n{pd.Series(results['checks'], dtype=object).to_string()}")
    return 0 if results["checks"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
