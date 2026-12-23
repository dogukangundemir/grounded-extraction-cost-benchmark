"""Answer metrics, intervals and the linear cost model."""

import re
import string
from collections import Counter
from collections.abc import Callable, Sequence
from math import sqrt
from statistics import NormalDist

import numpy as np

RESAMPLES = 10_000
SMALLEST_SAMPLE = 5
SMALLEST_SPREAD = 2.0


def normalise(text: str) -> str:
    """Lower-case and drop punctuation, articles and extra spaces (SQuAD convention)."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(prediction: str, references: Sequence[str]) -> float:
    """Return 1.0 if the prediction equals any reference after normalisation."""
    return float(normalise(prediction) in map(normalise, references))


def token_f1(prediction: str, references: Sequence[str]) -> float:
    """Return the best token F1 over all references."""

    def score(reference: str) -> float:
        left, right = normalise(prediction).split(), normalise(reference).split()
        if not left or not right:
            return float(left == right)
        return 2 * (Counter(left) & Counter(right)).total() / (len(left) + len(right))

    return max(map(score, references))


def estimate(values: Sequence[float], statistic: Callable[..., np.ndarray] = np.mean) -> dict:
    """Return the statistic with its 95% percentile bootstrap interval.

    Fewer than `SMALLEST_SAMPLE` values get no interval, because it would look too certain.
    """
    data = np.asarray(values, dtype=float)
    result = {"value": None, "low": None, "high": None, "n": int(data.size)}
    if data.size:
        result["value"] = float(statistic(data))
    if data.size >= SMALLEST_SAMPLE:
        picks = np.random.default_rng(0).integers(data.size, size=(RESAMPLES, data.size))
        low, high = np.percentile(statistic(data[picks], axis=1), [2.5, 97.5])
        result |= {"low": float(low), "high": float(high)}
    return result


def proportion(values: Sequence[float]) -> dict:
    """Return the share of ones with its count and its 95% Wilson interval.

    Unlike a bootstrap interval, it keeps a width if all values are equal.
    """
    n, count = len(values), int(sum(values))
    if not n:
        return {"value": None, "low": None, "high": None, "n": 0, "count": 0}
    share, z = count / n, NormalDist().inv_cdf(0.975)
    centre = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    margin = z * sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    low, high = max(0.0, centre - margin), min(1.0, centre + margin)
    return {"value": share, "low": low, "high": high, "n": n, "count": count}


def independent_spread(processed: Sequence[float], output: Sequence[float]) -> float:
    """Return the standard deviation of the output tokens that input tokens do not explain."""
    lengths = np.asarray(output, dtype=float)
    inputs = np.column_stack([processed, np.ones(len(lengths))]).astype(float)
    return float(np.std(lengths - inputs @ np.linalg.lstsq(inputs, lengths, rcond=None)[0]))


def fit_cost(
    processed: Sequence[float],
    output: Sequence[float],
    seconds: Sequence[float],
    fixed_time: bool,
) -> tuple[float, float, float]:
    """Fit seconds = a x processed input tokens + b x output tokens + c by least squares.

    Without `fixed_time`, c is zero. Raises ValueError if the output lengths vary too little to
    give b a meaning.
    """
    if independent_spread(processed, output) < SMALLEST_SPREAD:
        raise ValueError("the output lengths vary too little to price an output token")
    columns = [processed, output] + [np.ones(len(processed))] * fixed_time
    design = np.column_stack(columns).astype(float)
    solution, _, rank, _ = np.linalg.lstsq(design, np.asarray(seconds, float), rcond=None)
    if rank < len(columns):
        raise ValueError("the runs do not separate the terms of the cost model")
    a, b, c = [*map(float, solution), 0.0][:3]
    return a, b, c
