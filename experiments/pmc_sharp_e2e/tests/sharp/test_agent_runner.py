"""LocalRunner against vab_colab_batch.generate, call by call. torch and transformers are replaced
by recording fakes, so the check runs on CPU without a model: both code paths must make the same
loading calls, the same chat-template call, the same `model.generate` call and the same decode
call (PREREG sec. 3: "line-by-line mirror"). The real-model check is `python -m e2e.agent
equivalence`. SHARP is loaded through e2e.sharp_bridge (never e2e.pmc_bridge)."""

from __future__ import annotations

import contextlib
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from e2e import agent, config
from e2e.sharp_bridge import generate as sharp_generate
from e2e.sharp_bridge import vab, vab_colab_batch

PROMPT = "You are an expert in composing functions.\nUser query: show me a dog\n"
RAW_TEXT = "  [search_images(query='a dog')]\n"
PROMPT_TOKENS = 41
EOS = 11
SYNC = ("mps.synchronize",)
GENERATE_ENTER = ("inference_mode", "enter")
GENERATE_EXIT = ("inference_mode", "exit")

Calls = list[tuple[Any, ...]]


class FakeIds:
    """The input_ids tensor as the code under test uses it: a shape and `.to(device)`."""

    def __init__(self, calls: Calls, n_tokens: int) -> None:
        self._calls = calls
        self.shape = (1, n_tokens)

    def to(self, device: str) -> FakeIds:
        self._calls.append(("ids.to", device))
        return self


class FakeEncoding:
    def __init__(self, input_ids: FakeIds) -> None:
        self.input_ids = input_ids


class FakeTokenizer:
    eos_token_id = EOS

    def __init__(self, calls: Calls, as_encoding: bool) -> None:
        self._calls = calls
        self._as_encoding = as_encoding

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        self._calls.append(("apply_chat_template", messages, kwargs))
        ids = FakeIds(self._calls, PROMPT_TOKENS)
        return FakeEncoding(ids) if self._as_encoding else ids

    def decode(self, tokens: np.ndarray, **kwargs: Any) -> str:
        self._calls.append(("decode", len(tokens), kwargs))
        return RAW_TEXT


class FakeModel:
    def __init__(self, calls: Calls, n_new_tokens: int) -> None:
        self._calls = calls
        self._n_new_tokens = n_new_tokens

    def eval(self) -> None:
        self._calls.append(("model.eval",))

    def generate(self, ids: FakeIds, **kwargs: Any) -> np.ndarray:
        self._calls.append(("model.generate", ids.shape, kwargs))
        return np.zeros((1, ids.shape[1] + self._n_new_tokens), dtype=int)


def install_fakes(
    monkeypatch: pytest.MonkeyPatch, *, as_encoding: bool = True, n_new_tokens: int = 9
) -> Calls:
    """Fake `torch` and `transformers` in sys.modules; returns the shared call log."""
    calls: Calls = []
    tokenizer, model = FakeTokenizer(calls, as_encoding), FakeModel(calls, n_new_tokens)

    @contextlib.contextmanager
    def inference_mode() -> Iterator[None]:
        calls.append(GENERATE_ENTER)
        yield
        calls.append(GENERATE_EXIT)

    torch = types.ModuleType("torch")
    torch.float16, torch.float32 = "float16", "float32"
    torch.inference_mode = inference_mode
    torch.mps = types.SimpleNamespace(synchronize=lambda: calls.append(SYNC))

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: Any) -> FakeTokenizer:
            calls.append(("AutoTokenizer.from_pretrained", repo, kwargs))
            return tokenizer

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: Any) -> FakeModel:
            calls.append(("AutoModelForCausalLM.from_pretrained", repo, kwargs))
            return model

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModelForCausalLM
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return calls


def without_sync(calls: Calls) -> Calls:
    return [call for call in calls if call != SYNC]


@pytest.mark.parametrize("as_encoding", [True, False], ids=["batch-encoding", "plain-tensor"])
@pytest.mark.parametrize("device", ["mps", "cpu"])
@pytest.mark.parametrize("arm", sorted(config.BACKBONES))
def test_local_runner_makes_the_same_calls_as_vab_colab_batch_generate(
    arm: str, device: str, as_encoding: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHARP_SLU_DEVICE", device)

    sharp_calls = install_fakes(monkeypatch, as_encoding=as_encoding)
    prompts = [{"utt_id": "u", "prompt": PROMPT, "prompt_hash": vab.prompt_hash(PROMPT)}]
    sharp_generate(prompts, arm, str(tmp_path / "out.jsonl"), max_new_tokens=config.MAX_NEW_TOKENS)
    sharp_rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]

    local_calls = install_fakes(monkeypatch, as_encoding=as_encoding)
    generation = agent.LocalRunner(arm).generate(PROMPT)

    assert without_sync(local_calls) == sharp_calls
    assert [row["output"] for row in sharp_rows] == [generation.output]
    assert generation.output == RAW_TEXT.strip()


@pytest.mark.parametrize("arm, thinking_off", [("qwen35_08b", True), ("llama3b", False)])
def test_the_calls_have_the_documented_shape(
    arm: str, thinking_off: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHARP_SLU_DEVICE", "mps")
    calls = install_fakes(monkeypatch)
    agent.LocalRunner(arm).generate(PROMPT)

    repo = vab_colab_batch.MODELS[arm]
    template_kwargs = {"add_generation_prompt": True, "return_tensors": "pt"}
    if thinking_off:
        template_kwargs["enable_thinking"] = False
    assert without_sync(calls) == [
        ("AutoTokenizer.from_pretrained", repo, {}),
        (
            "AutoModelForCausalLM.from_pretrained",
            repo,
            {"torch_dtype": "float16", "device_map": "mps"},
        ),
        ("model.eval",),
        ("apply_chat_template", [{"role": "user", "content": PROMPT}], template_kwargs),
        ("ids.to", "mps"),
        GENERATE_ENTER,
        (
            "model.generate",
            (1, PROMPT_TOKENS),
            {"max_new_tokens": 128, "do_sample": False, "pad_token_id": EOS},
        ),
        GENERATE_EXIT,
        ("decode", 9, {"skip_special_tokens": True}),
    ]


def test_generation_is_timed_between_two_accelerator_synchronizations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHARP_SLU_DEVICE", "mps")
    calls = install_fakes(monkeypatch)
    generation = agent.LocalRunner("qwen35_08b").generate(PROMPT)
    start, stop = calls.index(GENERATE_ENTER), calls.index(GENERATE_EXIT)
    assert calls[start - 1] == SYNC and calls[stop + 1] == SYNC
    assert isinstance(generation.sec, float) and generation.sec >= 0.0


def test_a_cpu_run_loads_fp32_and_never_synchronizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHARP_SLU_DEVICE", "cpu")
    calls = install_fakes(monkeypatch)
    agent.LocalRunner("llama3b").generate(PROMPT)
    assert (
        "AutoModelForCausalLM.from_pretrained",
        "meta-llama/Llama-3.2-3B-Instruct",
        {"torch_dtype": "float32", "device_map": "cpu"},
    ) in calls
    assert SYNC not in calls


def test_the_device_defaults_to_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SHARP_SLU_DEVICE", raising=False)
    calls = install_fakes(monkeypatch)
    agent.LocalRunner("qwen35_08b")
    loading = next(call for call in calls if call[0] == "AutoModelForCausalLM.from_pretrained")
    assert loading[2] == {"torch_dtype": "float16", "device_map": "mps"}


@pytest.mark.parametrize(
    "n_new_tokens, hit_cap", [(1, False), (127, False), (128, True)], ids=["1", "127", "128"]
)
def test_token_counts_and_the_cap_flag(
    n_new_tokens: int, hit_cap: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHARP_SLU_DEVICE", "mps")
    install_fakes(monkeypatch, n_new_tokens=n_new_tokens)
    generation = agent.LocalRunner("qwen35_08b").generate(PROMPT)
    assert generation.n_prompt_tok == PROMPT_TOKENS
    assert generation.n_gen_tok == n_new_tokens
    assert generation.hit_cap is hit_cap


def test_a_smaller_cap_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHARP_SLU_DEVICE", "mps")
    calls = install_fakes(monkeypatch, n_new_tokens=64)
    generation = agent.LocalRunner("qwen35_08b", max_new_tokens=64).generate(PROMPT)
    generate_call = next(call for call in calls if call[0] == "model.generate")
    assert generate_call[2]["max_new_tokens"] == 64
    assert generation.hit_cap is True
