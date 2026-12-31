"""Offline unit tests for AnthropicChatModel token/request rate limiting (#121)."""

import asyncio
import inspect
from types import SimpleNamespace

import pytest

from safetytooling.apis.inference.anthropic import AnthropicChatModel, _RateLimitResource
from safetytooling.apis.inference.api import InferenceAPI
from safetytooling.data_models import ChatMessage, MessageRole, Prompt

MODEL_ID = "claude-3-5-haiku-20241022"
PROMPT = Prompt(messages=[ChatMessage(role=MessageRole.user, content="hello")])


def _ok_message(text: str = "ok"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


def test_init_defaults_and_validation():
    sig_model = inspect.signature(AnthropicChatModel.__init__)
    assert sig_model.parameters["frac_rate_limit"].default is None

    # anthropic_fraction_rate_limit must be appended at the end so existing positional callers stay compatible
    sig_api = inspect.signature(InferenceAPI.__init__)
    api_params = list(sig_api.parameters)
    assert api_params[-1] == "anthropic_fraction_rate_limit"
    assert sig_api.parameters["anthropic_fraction_rate_limit"].default is None

    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="frac_rate_limit"):
            AnthropicChatModel(num_threads=5, anthropic_api_key="test", frac_rate_limit=bad)

    bucket = _RateLimitResource(100.0)
    with pytest.raises(ValueError, match="negative"):
        bucket.consume(-1.0)


@pytest.mark.asyncio
async def test_disabled_rate_limit_skips_header_probe():
    model = AnthropicChatModel(num_threads=5, anthropic_api_key="test")
    raw_calls = 0

    async def fail_if_probed(**kwargs):
        nonlocal raw_calls
        raw_calls += 1
        raise AssertionError("Header probe must not run when frac_rate_limit is None")

    async def fake_create(**kwargs):
        return _ok_message()

    model.aclient = SimpleNamespace(
        messages=SimpleNamespace(
            create=fake_create,
            with_raw_response=SimpleNamespace(create=fail_if_probed),
        )
    )
    res = await model(MODEL_ID, PROMPT, False, 1, max_tokens=50)
    assert res[0].completion == "ok"
    assert raw_calls == 0


@pytest.mark.asyncio
async def test_rate_limit_throttles_and_excludes_wait_from_api_duration():
    model = AnthropicChatModel(num_threads=10, anthropic_api_key="test", frac_rate_limit=0.5)
    probe_count = 0
    call_timestamps: list[float] = []

    async def fake_raw_create(**kwargs):
        nonlocal probe_count
        probe_count += 1
        return SimpleNamespace(
            headers={
                "anthropic-ratelimit-requests-limit": "120",
                "anthropic-ratelimit-requests-remaining": "120",
                "anthropic-ratelimit-input-tokens-limit": "2000",
                "anthropic-ratelimit-input-tokens-remaining": "2000",
                "anthropic-ratelimit-output-tokens-limit": "400",
                "anthropic-ratelimit-output-tokens-remaining": "400",
                "anthropic-ratelimit-tokens-limit": "2400",
                "anthropic-ratelimit-tokens-remaining": "2400",
            }
        )

    async def fake_create(**kwargs):
        call_timestamps.append(asyncio.get_running_loop().time())
        return _ok_message()

    model.aclient = SimpleNamespace(
        messages=SimpleNamespace(
            create=fake_create,
            with_raw_response=SimpleNamespace(create=fake_raw_create),
        )
    )

    # Effective caps (frac=0.5): RPM=60, ITPM=1000, OTPM=200 (3.33/s), TPM=1200.
    await model(MODEL_ID, PROMPT, False, 1, max_tokens=200)
    assert probe_count == 1
    assert model.output_token_capacity[MODEL_ID].refresh_rate == 200.0

    res = await model(MODEL_ID, PROMPT, False, 1, max_tokens=1)
    assert probe_count == 1
    assert call_timestamps[1] - call_timestamps[0] >= 0.2
    assert res[0].duration >= 0.2
    assert res[0].api_duration < 0.15

    # Exceeding per-minute capacity fails fast with ValueError instead of deadlocking
    with pytest.raises(ValueError, match="output TPM capacity"):
        await asyncio.wait_for(model(MODEL_ID, PROMPT, False, 1, max_tokens=201), timeout=1.0)


@pytest.mark.asyncio
async def test_header_probe_fallback_and_negative_max_tokens_clamp():
    model = AnthropicChatModel(num_threads=5, anthropic_api_key="test", frac_rate_limit=0.5)

    async def failing_probe(**kwargs):
        raise RuntimeError("proxy omitted headers")

    async def fake_create(**kwargs):
        return _ok_message()

    model.aclient = SimpleNamespace(
        messages=SimpleNamespace(
            create=fake_create,
            with_raw_response=SimpleNamespace(create=failing_probe),
        )
    )
    res = await model(MODEL_ID, PROMPT, False, 1, max_tokens=-100)
    assert res[0].completion == "ok"
    assert model.request_capacity[MODEL_ID].refresh_rate > 0
    assert model.token_capacity[MODEL_ID].refresh_rate > 0
    assert AnthropicChatModel._count_prompt_token_capacity(PROMPT, max_tokens=-100)[1] == 0


@pytest.mark.asyncio
async def test_tool_turn_overflow_fails_fast_without_retrying():
    model = AnthropicChatModel(num_threads=5, anthropic_api_key="test", frac_rate_limit=1.0)
    create_calls = 0

    async def fake_raw(**kwargs):
        return SimpleNamespace(
            headers={
                "anthropic-ratelimit-requests-limit": "100",
                "anthropic-ratelimit-requests-remaining": "100",
                "anthropic-ratelimit-input-tokens-limit": "120",
                "anthropic-ratelimit-input-tokens-remaining": "120",
                "anthropic-ratelimit-output-tokens-limit": "50",
                "anthropic-ratelimit-output-tokens-remaining": "50",
                "anthropic-ratelimit-tokens-limit": "150",
                "anthropic-ratelimit-tokens-remaining": "150",
            }
        )

    async def fake_tool_create(**kwargs):
        nonlocal create_calls
        create_calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", id="tu_1", name="big_tool", input={})],
            stop_reason="tool_use",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )

    big_tool = SimpleNamespace(
        name="big_tool",
        description="returns large payload",
        args_schema=None,
        invoke=lambda _inp: "x" * 1000,
    )
    model.aclient = SimpleNamespace(
        messages=SimpleNamespace(
            create=fake_tool_create,
            with_raw_response=SimpleNamespace(create=fake_raw),
        )
    )
    with pytest.raises(ValueError, match="TPM capacity"):
        await asyncio.wait_for(
            model(MODEL_ID, PROMPT, False, 4, tools=[big_tool], max_tokens=20),
            timeout=1.0,
        )
    assert create_calls == 1


@pytest.mark.asyncio
async def test_lock_add_double_checked_does_not_block_other_initialized_models():
    model = AnthropicChatModel(num_threads=10, anthropic_api_key="test", frac_rate_limit=0.5)
    probe_b_started = asyncio.Event()
    release_probe_b = asyncio.Event()

    async def fake_raw(model: str, **kwargs):
        if model == "claude-model-b":
            probe_b_started.set()
            await release_probe_b.wait()
        return SimpleNamespace(
            headers={
                "anthropic-ratelimit-requests-limit": "1000",
                "anthropic-ratelimit-requests-remaining": "1000",
                "anthropic-ratelimit-tokens-limit": "100000",
                "anthropic-ratelimit-tokens-remaining": "100000",
            }
        )

    async def fake_create(**kwargs):
        return _ok_message()

    model.aclient = SimpleNamespace(
        messages=SimpleNamespace(
            create=fake_create,
            with_raw_response=SimpleNamespace(create=fake_raw),
        )
    )
    await model("claude-model-a", PROMPT, False, 1, max_tokens=10)
    task_b = asyncio.create_task(model("claude-model-b", PROMPT, False, 1, max_tokens=10))
    await asyncio.wait_for(probe_b_started.wait(), timeout=1.0)
    assert model.lock_add.locked()

    res_a = await asyncio.wait_for(model("claude-model-a", PROMPT, False, 1, max_tokens=10), timeout=0.5)
    assert res_a[0].completion == "ok"
    assert model.lock_add.locked()

    release_probe_b.set()
    res_b = await asyncio.wait_for(task_b, timeout=1.0)
    assert res_b[0].completion == "ok"
