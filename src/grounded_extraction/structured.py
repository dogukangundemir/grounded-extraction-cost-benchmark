"""Output schemas and the token mask that restricts generation to them.

The mask accepts one canonical spelling of each schema: fixed key order, fixed spacing and
the escapes for quote and backslash only. Every text it accepts is valid.
"""

from collections.abc import Mapping, Sequence
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

MAX_TEXT = 120
DEAD, START = 0, 1


class SearchCall(BaseModel):
    """Request of the model to run the search tool."""

    model_config = ConfigDict(extra="forbid", strict=True)
    tool: Literal["search"]
    query: str = Field(min_length=1, max_length=MAX_TEXT)


class GroundedAnswer(BaseModel):
    """Final answer; `passage_id` is the number of the passage in the search result."""

    model_config = ConfigDict(extra="forbid", strict=True)
    answerable: bool
    answer: str = Field(max_length=MAX_TEXT)
    passage_id: Literal[1, 2, 3] | None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.answerable == (self.answer != "") == (self.passage_id is not None):
            raise ValueError("answer and passage_id must be given exactly if answerable is true")
        return self


def parse[Schema: BaseModel](schema: type[Schema], text: str) -> Schema | None:
    """Return the validated object, or None if the whole text is not a valid instance."""
    try:
        return schema.model_validate_json(text)
    except ValidationError:
        return None


class ByteAutomaton:
    """Deterministic automaton over bytes; state 0 rejects and state 1 is the start."""

    def __init__(self) -> None:
        self.rows = [np.zeros(256, dtype=np.int16) for _ in (DEAD, START)]
        self.accepting: set[int] = set()

    def _new(self) -> int:
        self.rows.append(np.zeros(256, dtype=np.int16))
        return len(self.rows) - 1

    def literal(self, state: int, text: str) -> int:
        """Add fixed text after `state`, sharing transitions that already exist."""
        for byte in text.encode():
            if self.rows[state][byte] == DEAD:
                self.rows[state][byte] = self._new()
            state = int(self.rows[state][byte])
        return state

    def text(self, state: int) -> int:
        """Add 1 to `MAX_TEXT` JSON string characters and the closing quote."""
        closed = self._new()
        for count in range(MAX_TEXT):
            following, escape = self._new(), self._new()
            self.rows[escape][[ord('"'), ord("\\")]] = following
            tails = [following]
            for _ in range(3):
                tails.append(self._new())
                self.rows[tails[-1]][0x80:0xC0] = tails[-2]
            row = self.rows[state]
            row[0x20:0x7F] = following
            row[ord('"')] = closed if count else DEAD
            row[ord("\\")] = escape
            row[0xC2:0xE0] = tails[1]
            row[0xE1:0xED] = row[0xEE:0xF0] = tails[2]
            row[0xF1:0xF4] = tails[3]
            state = following
        self.rows[state][ord('"')] = closed
        return closed


def search_call_automaton() -> ByteAutomaton:
    """Automaton for the canonical spelling of `SearchCall`."""
    automaton = ByteAutomaton()
    state = automaton.text(automaton.literal(START, '{"tool": "search", "query": "'))
    automaton.accepting.add(automaton.literal(state, "}"))
    return automaton


def answer_automaton() -> ByteAutomaton:
    """Automaton for the canonical spelling of `GroundedAnswer`."""
    automaton = ByteAutomaton()
    refusal = '{"answerable": false, "answer": "", "passage_id": null}'
    state = automaton.text(automaton.literal(START, '{"answerable": true, "answer": "'))
    endings = [automaton.literal(state, f', "passage_id": {number}}}') for number in (1, 2, 3)]
    automaton.accepting.update(endings, [automaton.literal(START, refusal)])
    return automaton


def token_bytes(vocabulary: Mapping[str, int], special: set[int]) -> list[bytes | None]:
    """Map token ids to raw bytes for a byte-level vocabulary; special tokens map to None."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in printable]
    decode = {chr(byte): byte for byte in printable}
    decode |= {chr(256 + index): byte for index, byte in enumerate(others)}
    result: list[bytes | None] = [None] * (max(vocabulary.values()) + 1)
    for token, index in vocabulary.items():
        if index not in special:
            result[index] = bytes(decode[character] for character in token)
    return result


class TokenMask:
    """For each automaton state, the tokens that keep the output inside the schema."""

    def __init__(
        self, automaton: ByteAutomaton, tokens: Sequence[bytes | None], stop_token: int
    ) -> None:
        self._table = np.stack(automaton.rows)
        self._accepting, self._stop = automaton.accepting, stop_token
        self._lengths = np.array([len(token or b"") for token in tokens])
        self._order = np.argsort(-self._lengths, kind="stable")
        self._columns = [
            np.array([tokens[i][position] for i in self._order[: (self._lengths > position).sum()]])
            for position in range(self._lengths.max())
        ]
        self._memory: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def step(self, state: int) -> tuple[np.ndarray, np.ndarray]:
        """Return, for every token, whether it is blocked in `state` and the state after it."""
        if state not in self._memory:
            ordered = np.full(len(self._order), state, dtype=np.int16)
            for column in self._columns:
                ordered[: len(column)] = self._table[ordered[: len(column)], column]
            following = np.empty_like(ordered)
            following[self._order] = ordered
            blocked = (following == DEAD) | (self._lengths == 0)
            blocked[self._stop] = state not in self._accepting
            self._memory[state] = blocked, following
        return self._memory[state]

    def allows(self, tokens: Sequence[int]) -> bool:
        """Return whether no token of a complete output, nor its end, would be blocked."""
        state = START
        for token in tokens:
            blocked, following = self.step(state)
            if blocked[token]:
                return False
            state = int(following[token])
        return state in self._accepting
