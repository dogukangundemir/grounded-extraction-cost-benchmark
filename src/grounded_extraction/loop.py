"""Prompts, the tool dispatcher and the two-step tool loop."""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, PreTrainedModel

from grounded_extraction.engine import Generation, PrefixCache, Threads, generate, profile
from grounded_extraction.retrieval import Passage
from grounded_extraction.structured import (
    START,
    GroundedAnswer,
    SearchCall,
    TokenMask,
    answer_automaton,
    parse,
    search_call_automaton,
    token_bytes,
)

STOP = "<|im_end|>"
REPLY = "<|im_start|>assistant\n"
OUTPUT_LIMIT = 64
INSTRUCTIONS = (Path(__file__).parent / "instructions.txt").read_text(encoding="utf-8").strip()
Encode = Callable[[str], list[int]]
Search = Callable[[str], list[Passage]]


class Layout(StrEnum):
    """Position of the first copy of the question: after or before the instructions."""

    STABLE_FIRST = "stable_first"
    VARIABLE_FIRST = "variable_first"


@dataclass
class Trace:
    """Everything that happened for one question."""

    generations: list[Generation] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    call: SearchCall | None = None
    passages: list[Passage] = field(default_factory=list)
    answer: GroundedAnswer | None = None
    search_seconds: float = 0.0

    def total(self, name: str) -> float:
        """Sum one numeric field over all requests."""
        return sum(getattr(generation, name) for generation in self.generations)

    @property
    def seconds(self) -> float:
        """Time of the model and the search."""
        return self.total("input_seconds") + self.total("output_seconds") + self.search_seconds


def dispatch(text: str, search: Search) -> tuple[SearchCall | None, list[Passage]]:
    """Validate a tool call and run it; an invalid call never reaches the tool."""
    call = parse(SearchCall, text)
    return (call, search(call.query)) if call else (None, [])


def first_prompt(encode: Encode, question: str, layout: Layout) -> list[int]:
    """Build the prompt for the search call. Both layouts hold the same tokens.

    The instructions file holds complete chat turns, so the examples look like a real loop.
    The question appears twice and always ends the prompt, because a small model does not follow
    a question that it only sees before the instructions. The layouts differ in the first copy.
    """
    stable = encode(f"{INSTRUCTIONS}\n")
    variable = encode(f"<|im_start|>user\nQuestion: {question}{STOP}\n")
    parts = stable + variable if layout == Layout.STABLE_FIRST else variable + stable
    return parts + variable + encode(REPLY)


def search_result(passages: list[Passage]) -> str:
    """Return the text that follows the generated call and opens the second reply."""
    listing = "\n".join(f"[{i}] {passage.text}" for i, passage in enumerate(passages, start=1))
    return f"{STOP}\n<|im_start|>user\nPassages:\n{listing}{STOP}\n{REPLY}"


class Assistant:
    """Language model, tokenizer, token masks and search tool."""

    def __init__(
        self, model: PreTrainedModel, tokenizer: Tokenizer, search: Search, limit: int
    ) -> None:
        self._model, self._tokenizer, self._search = model, tokenizer, search
        self._limit, self._stop = limit, tokenizer.token_to_id(STOP)
        self._threads: Threads | None = None
        tokens = token_bytes(tokenizer.get_vocab(), set(tokenizer.get_added_tokens_decoder()))
        self._call_mask = TokenMask(search_call_automaton(), tokens, self._stop)
        self._answer_mask = TokenMask(answer_automaton(), tokens, self._stop)

    @classmethod
    def load(cls, path: Path, search: Search) -> "Assistant":
        """Load the weights from local safetensors files in 32-bit precision."""
        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True
        )
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        return cls(model.float().eval(), tokenizer, search, OUTPUT_LIMIT)

    def calibrate(self, question: str) -> dict:
        """Choose the thread counts for all later requests and return the speed check."""
        prompt = first_prompt(self._encode, question, Layout.STABLE_FIRST)
        self._threads, report = profile(self._model, prompt)
        states = range(START, START + 32)
        started = perf_counter()
        for state in states:
            self._call_mask.step(state)
        return report | {"new_mask_state_ms": 1000 * (perf_counter() - started) / len(states)}

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def _request(
        self, trace: Trace, prompt: list[int], cache: PrefixCache | None, mask: TokenMask | None
    ) -> str:
        """Run one request; an output cut off by the length limit is returned as empty text."""
        generation = generate(
            self._model, prompt, self._stop, self._limit, cache, mask, self._threads
        )
        text = self._tokenizer.decode(generation.tokens, skip_special_tokens=False)
        trace.generations.append(generation)
        trace.outputs.append(text)
        return text if generation.finished else ""

    def answer(
        self, question: str, layout: Layout, constrained: bool, cache: PrefixCache | None
    ) -> Trace:
        """Run the loop once. An invalid search call ends it without an answer."""
        trace = Trace()
        prompt = first_prompt(self._encode, question, layout)
        text = self._request(trace, prompt, cache, self._call_mask if constrained else None)
        started = perf_counter()
        trace.call, trace.passages = dispatch(text, self._search)
        trace.search_seconds = perf_counter() - started
        if trace.call:
            prompt += trace.generations[0].tokens + self._encode(search_result(trace.passages))
            text = self._request(trace, prompt, cache, self._answer_mask if constrained else None)
            trace.answer = parse(GroundedAnswer, text)
        return trace

    def unchanged_by_masks(self, free: Trace) -> bool:
        """Return whether the masks allow every token of a complete free run.

        The most likely token is then never blocked, so a constrained run gives the same tokens.
        """
        if free.answer is None:
            return False
        call, answer = (generation.tokens for generation in free.generations)
        return self._call_mask.allows(call) and self._answer_mask.allows(answer)
