"""Greedy generation with a reusable prefix of key-value states, token counts and a speed check."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from transformers import DynamicCache, PreTrainedModel

from grounded_extraction.structured import START, TokenMask

PROFILE_STEPS = 8
PROFILE_BLOCK = 128


@dataclass(frozen=True)
class Threads:
    """Processor threads for reading a prompt and for one-token steps."""

    prompt: int
    step: int


@dataclass(frozen=True)
class Generation:
    """Result of one request. `output_tokens` includes the stop token if it was produced."""

    tokens: list[int]
    finished: bool
    prompt_tokens: int
    processed_tokens: int
    reused_tokens: int
    output_tokens: int
    input_seconds: float
    output_seconds: float
    first_logits: np.ndarray


def common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    """Return the number of leading tokens that both sequences share."""
    pairs = enumerate(zip(left, right, strict=False))
    return next((i for i, (a, b) in pairs if a != b), min(len(left), len(right)))


class PrefixCache:
    """Key-value states of the most recent token sequence (one slot)."""

    def __init__(self) -> None:
        self.tokens: list[int] = []
        self.states = DynamicCache()

    def keep_prefix(self, prompt: Sequence[int]) -> None:
        """Drop states after the common prefix. The last prompt token is always processed
        again, because its logits are needed."""
        keep = min(common_prefix_length(self.tokens, prompt), len(prompt) - 1)
        if keep < len(self.tokens):
            self.states.crop(keep - len(self.tokens))
        del self.tokens[keep:]


def _forward(model: PreTrainedModel, tokens: list[int], cache: PrefixCache) -> torch.Tensor:
    batch = torch.tensor([tokens])
    output = model(batch, cache=cache.states, use_cache=True, logits_to_keep=1)
    cache.tokens.extend(tokens)
    return output.logits[0, -1]


@torch.inference_mode()
def generate(
    model: PreTrainedModel,
    prompt: list[int],
    stop_token: int,
    limit: int,
    cache: PrefixCache | None = None,
    mask: TokenMask | None = None,
    threads: Threads | None = None,
) -> Generation:
    """Generate greedily until the stop token or `limit`; without `cache` nothing is reused."""
    if threads:
        torch.set_num_threads(threads.prompt)
    started = perf_counter()
    cache = cache if cache is not None else PrefixCache()
    cache.keep_prefix(prompt)
    reused = int(cache.states.get_seq_length())
    fresh = prompt[len(cache.tokens) :]
    first_logits = logits = _forward(model, fresh, cache)
    prompt_done = perf_counter()
    if threads:
        torch.set_num_threads(threads.step)

    tokens: list[int] = []
    finished, state = False, START
    while len(tokens) < limit:
        if tokens:
            logits = _forward(model, tokens[-1:], cache)
        if mask:
            blocked, following = mask.step(state)
            logits = logits.masked_fill(torch.from_numpy(blocked), -torch.inf)
        token = int(logits.argmax())
        if token == stop_token:
            finished = True
            break
        tokens.append(token)
        state = int(following[token]) if mask else state
    return Generation(
        tokens=tokens,
        finished=finished,
        prompt_tokens=len(prompt),
        processed_tokens=len(fresh),
        reused_tokens=reused,
        output_tokens=len(tokens) + finished,
        input_seconds=prompt_done - started,
        output_seconds=perf_counter() - prompt_done,
        first_logits=first_logits.numpy(),
    )


def choose_threads(block_ms: dict[int, float], step_ms: dict[int, float]) -> Threads:
    """Return the smallest thread counts that are within 5% of the fastest measured time."""

    def smallest(times: dict[int, float]) -> int:
        fastest = min(times.values())
        return min(count for count, time in times.items() if time <= 1.05 * fastest)

    return Threads(prompt=smallest(block_ms), step=smallest(step_ms))


@torch.inference_mode()
def profile(model: PreTrainedModel, prompt: list[int]) -> tuple[Threads, dict]:
    """Time forward passes after `prompt` and choose the thread counts."""
    cores, cache = torch.get_num_threads(), PrefixCache()
    counts = sorted({count for count in (1, 2, 3, 4, cores) if count <= cores})

    def forward_ms(length: int, threads: int, repeats: int) -> float:
        torch.set_num_threads(threads)
        seconds = []
        for _ in range(repeats + 1):
            cache.keep_prefix(prompt)
            started = perf_counter()
            _forward(model, prompt[-length:], cache)
            seconds.append(perf_counter() - started)
        return 1000 * float(np.median(seconds[1:]))

    _forward(model, prompt[:-1], cache)
    steps = {count: forward_ms(1, count, PROFILE_STEPS) for count in counts}
    blocks = {count: forward_ms(PROFILE_BLOCK, count, 3) for count in counts}
    threads = choose_threads(blocks, steps)
    return threads, {
        "context_tokens": len(prompt),
        "threads": asdict(threads),
        "one_token_ms_by_threads": steps,
        "block_tokens": PROFILE_BLOCK,
        "block_ms_by_threads": blocks,
    }
