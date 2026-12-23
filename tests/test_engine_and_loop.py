"""A tiny random model checks the engine against plain recomputation and runs the whole loop."""

import copy
import json
import os.path
import random
import re

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM

from grounded_extraction.engine import (
    PrefixCache,
    Threads,
    choose_threads,
    common_prefix_length,
    generate,
    profile,
)
from grounded_extraction.loop import INSTRUCTIONS, Assistant, Layout, dispatch, first_prompt
from grounded_extraction.retrieval import Passage
from grounded_extraction.structured import GroundedAnswer, SearchCall, parse

PASSAGES = [Passage(f"p{i}", f"Text number {i}.") for i in range(3)]


@pytest.fixture(scope="module")
def model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    sizes = {"vocab_size": 258, "hidden_size": 32, "intermediate_size": 64}
    heads = {"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2}
    config = LlamaConfig(**sizes, **heads, max_position_embeddings=8192)
    return LlamaForCausalLM(config).double().eval()


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    built = Tokenizer(models.BPE({character: i for i, character in enumerate(alphabet)}, []))
    built.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    built.decoder = decoders.ByteLevel()
    built.add_special_tokens(["<|im_start|>", "<|im_end|>"])
    return built


def test_prefix_matcher_equals_the_standard_library() -> None:
    rng = random.Random(0)
    for _ in range(500):
        left, right = ([rng.randrange(2) for _ in range(rng.randrange(9))] for _ in range(2))
        assert common_prefix_length(left, right) == len(os.path.commonprefix([left, right]))


@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float64, 1e-5), (torch.float32, 1e-3)])
def test_cached_generation_equals_full_recomputation(model, dtype, tolerance) -> None:
    """The reference is the library's plain attention without any cache.

    The study runs in 32-bit precision. The softmax of the reference does so even for the 64-bit
    model, hence the tolerance in that case.
    """
    model = copy.deepcopy(model).to(dtype)
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    rng = random.Random(3)
    base = [rng.randrange(256) for _ in range(40)]
    cache, previous = PrefixCache(), []
    for prompt in (base, base + [5, 6, 7], base[:25] + [9] * 10, base[:25], [250, 1], base):
        sequence, logits = list(prompt), []
        for _ in range(8):
            with torch.inference_mode():
                output = reference(torch.tensor([sequence]), use_cache=False)
            logits.append(output.logits[0, -1].numpy())
            sequence.append(int(logits[-1].argmax()))
        result = generate(model, prompt, stop_token=-1, limit=8, cache=cache)
        assert prompt + result.tokens == sequence
        assert not result.finished and result.output_tokens == 8
        assert result.first_logits.dtype == logits[0].dtype == str(dtype).removeprefix("torch.")
        np.testing.assert_allclose(result.first_logits, logits[0], rtol=0, atol=tolerance)
        shared = len(os.path.commonprefix([previous, prompt]))
        assert result.reused_tokens == min(shared, len(prompt) - 1)
        assert result.processed_tokens == len(prompt) - result.reused_tokens
        previous = sequence[:-1]


def test_thread_choice_ignores_gains_below_five_percent() -> None:
    blocks = {1: 400.0, 2: 220.0, 4: 130.0, 6: 100.0}
    steps = {1: 40.0, 2: 30.9, 4: 30.0, 6: 45.0}
    assert choose_threads(blocks, steps) == Threads(prompt=6, step=2)


def test_speed_check_chooses_threads_from_its_reported_times(model) -> None:
    before = torch.get_num_threads()
    try:
        threads, report = profile(model, list(range(3, 203)))
    finally:
        torch.set_num_threads(before)
    blocks, steps = report["block_ms_by_threads"], report["one_token_ms_by_threads"]
    assert min(*blocks.values(), *steps.values()) > 0
    assert threads == choose_threads(blocks, steps)


def test_example_replies_are_chat_turns_in_the_canonical_form() -> None:
    replies = re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", INSTRUCTIONS, re.DOTALL)
    assert len(replies) == 6
    for reply, schema in zip(replies, (SearchCall, GroundedAnswer) * 3, strict=True):
        assert parse(schema, reply) is not None
        assert json.dumps(json.loads(reply)) == reply
    assert [json.loads(reply)["passage_id"] for reply in replies[1::2]] == [1, 3, None]


def test_dispatcher_runs_valid_calls_and_rejects_invalid_ones() -> None:
    received: list[str] = []

    def search(query: str) -> list[Passage]:
        received.append(query)
        return PASSAGES

    for text in (
        "",
        "search for rivers",
        '{"tool": "delete", "query": "x"}',
        '{"tool": "search"}',
        '{"tool": "search", "query": ""}',
        '{"tool": "search", "query": 5}',
        '{"tool": "search", "query": "x", "limit": 9}',
        '{"tool": "search", "query": "x"} Done.',
    ):
        assert dispatch(text, search) == (None, [])
    assert received == []
    call, passages = dispatch('{"query": "a \\"b\\"", "tool": "search"}', search)
    assert call is not None and passages == PASSAGES and received == ['a "b"']


def test_layouts_hold_the_same_tokens_and_differ_in_shared_prefix() -> None:
    def pair(layout: Layout) -> list[list[int]]:
        return [first_prompt(lambda text: list(text.encode()), q, layout) for q in ("Who?", "Why?")]

    stable, variable = pair(Layout.STABLE_FIRST), pair(Layout.VARIABLE_FIRST)
    assert sorted(stable[0]) == sorted(variable[0])
    assert common_prefix_length(*stable) > 0.9 * len(stable[0])
    assert common_prefix_length(*variable) < 0.1 * len(variable[0])
    for prompt in (stable[0], variable[0]):
        text = bytes(prompt).decode()
        assert text.count("Question: Who?") == 2
        assert text.endswith("Question: Who?<|im_end|>\n<|im_start|>assistant\n")
    assert bytes(variable[0]).startswith(b"<|im_start|>user\nQuestion: Who?")


@pytest.mark.parametrize("layout", list(Layout))
def test_masked_loop_is_valid_even_for_an_untrained_model(model, tokenizer, layout) -> None:
    assistant = Assistant(model, tokenizer, lambda query: PASSAGES, limit=600)
    cache = PrefixCache()
    for question in ("Who?", "Where was it?"):
        cached = assistant.answer(question, layout, True, cache)
        plain = assistant.answer(question, layout, True, None)
        assert cached.call is not None and cached.answer is not None
        assert cached.outputs == plain.outputs
        assert cached.total("reused_tokens") > plain.total("reused_tokens") == 0
        assert cached.total("prompt_tokens") == plain.total("processed_tokens")
        assert assistant.unchanged_by_masks(plain)
        free = assistant.answer(question, layout, False, None)
        assert free.answer is None and not assistant.unchanged_by_masks(free)


def test_output_cut_off_by_the_limit_is_a_failure(model, tokenizer) -> None:
    assistant = Assistant(model, tokenizer, lambda query: PASSAGES, limit=5)
    trace = assistant.answer("Who?", Layout.STABLE_FIRST, True, None)
    assert trace.call is None and trace.answer is None and len(trace.generations) == 1
