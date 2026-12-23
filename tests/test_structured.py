"""The mask is compared with JSON Schema validation and a byte-by-byte reference walk."""

import json
import random
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from tokenizers import Tokenizer

from grounded_extraction import structured
from grounded_extraction.structured import START, GroundedAnswer, SearchCall, TokenMask, parse

PIECES = [b'{"', b'": "', b'", "', b'"}', b"true", b"false", b'"answer', b"able", b" the", b"\xc3"]
VOCABULARY = [bytes([value]) for value in range(256)] + PIECES + [None]
STOP = len(VOCABULARY) - 1
ASSETS = Path(__file__).resolve().parents[1] / "assets"
TOKENIZER = ASSETS / "HuggingFaceTB--SmolLM2-360M-Instruct/tokenizer.json"
BOTH = pytest.mark.parametrize(
    ("schema", "automaton"),
    [
        (SearchCall, structured.search_call_automaton()),
        (GroundedAnswer, structured.answer_automaton()),
    ],
)


@BOTH
def test_random_masked_outputs_satisfy_the_schema(schema, automaton) -> None:
    mask = TokenMask(automaton, VOCABULARY, STOP)
    rng = random.Random(1)
    for _ in range(100):
        state, output = START, b""
        while True:
            blocked, following = mask.step(state)
            token = rng.choice(np.flatnonzero(~blocked).tolist())
            if token == STOP:
                break
            output += VOCABULARY[token]
            state = int(following[token])
        text = output.decode("utf-8")
        jsonschema.validate(json.loads(text), schema.model_json_schema())
        assert parse(schema, text) is not None


@BOTH
def test_vectorised_walk_equals_byte_by_byte_walk(schema, automaton) -> None:
    mask = TokenMask(automaton, VOCABULARY, STOP)
    for state in range(1, 60):
        blocked, following = mask.step(state)
        for index, token in enumerate(VOCABULARY[:-1]):
            reached = state
            for byte in token:
                reached = automaton.rows[reached][byte]
            assert following[index] == reached and blocked[index] == (reached == 0)
        assert blocked[STOP] == (state not in automaton.accepting)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ((True, 'Zürich "東京" \\', 3), True),
        ((True, "x" * 120, 1), True),
        ((False, "", None), True),
        ((True, "", 1), False),
        ((True, "x", None), False),
        ((True, "x", 4), False),
        ((True, "x" * 121, 1), False),
        ((False, "x", None), False),
    ],
)
def test_mask_and_validator_agree(reply, expected) -> None:
    names = ("answerable", "answer", "passage_id")
    text = json.dumps(dict(zip(names, reply, strict=True)), ensure_ascii=False)
    automaton, state = structured.answer_automaton(), START
    for byte in text.encode():
        state = automaton.rows[state][byte]
    assert (state in automaton.accepting) == expected
    assert TokenMask(automaton, VOCABULARY, STOP).allows(list(text.encode())) == expected
    assert (parse(GroundedAnswer, text) is not None) == expected


@pytest.mark.skipif(not TOKENIZER.exists(), reason="the tokenizer file is not downloaded")
def test_token_bytes_match_the_real_tokenizer() -> None:
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    special = set(tokenizer.get_added_tokens_decoder())
    table = structured.token_bytes(tokenizer.get_vocab(), special)
    text = '{"answer": "Zürich, 東京\n in 1984"} — naïve'
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert b"".join(table[index] for index in ids) == text.encode()
