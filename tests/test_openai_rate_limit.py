"""Offline unit tests for OpenAIModel rate-limit acquisition and Resource replenishment."""

import asyncio
import time

import pytest

from safetytooling.apis.inference.openai.base import OpenAIModel, Resource
from safetytooling.data_models import LLMResponse


class _DummyOpenAIModel(OpenAIModel):
    def __init__(self, token_count: int = 10):
        super().__init__(frac_rate_limit=1.0, openai_api_key="test-key")
        self._token_count = token_count
        self.call_times: list[tuple[str, float]] = []

    def _count_prompt_token_capacity(self, prompt, **kwargs) -> int:
        return self._token_count

    async def _make_api_call(self, prompt, model_id, start, **params):
        self.call_times.append((model_id, time.monotonic()))
        return [
            LLMResponse(
                model_id=model_id,
                completion=f"reply:{model_id}",
                stop_reason="stop_sequence",
            )
        ]


def test_resource_replenish_handles_zero_elapsed_and_backward_clock_jump(monkeypatch):
    now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    resource = Resource(refresh_rate=60.0)
    # elapsed == 0 must not raise ZeroDivisionError
    resource._replenish()
    assert resource.throughput == 0.0

    now[0] = 1_700_000_100.0
    resource.consume(30.0)
    assert resource.value == 30.0

    # Backward wall-clock jump (e.g. NTP step) must not drain capacity or yield negative throughput
    now[0] = 1_699_999_980.0
    resource._replenish()
    assert resource.value == 30.0
    assert resource.throughput == 0.0

    # Forward progression after clock step replenishes normally
    now[0] = 1_700_000_010.0
    resource._replenish()
    assert abs(resource.value - 60.0) < 1e-6


@pytest.mark.asyncio
async def test_openai_model_waits_for_capacity_without_starving_other_models():
    model = _DummyOpenAIModel(token_count=10)
    model.model_ids.update({"throttled-m", "free-m"})

    # 120 RPM = 2 req/s -> replenishing 1 request from 0 takes ~0.5s
    req_cap = Resource(refresh_rate=120.0)
    req_cap.value = 0.0
    req_cap.last_update_time = time.time()
    model.request_capacity["throttled-m"] = req_cap
    model.token_capacity["throttled-m"] = Resource(refresh_rate=60_000.0)

    model.request_capacity["free-m"] = Resource(refresh_rate=600.0)
    model.token_capacity["free-m"] = Resource(refresh_rate=60_000.0)

    t0 = time.monotonic()
    throttled_task = asyncio.create_task(model("throttled-m", "p1", print_prompt_and_response=False, max_attempts=1))
    await asyncio.sleep(0.02)

    t_free = time.monotonic()
    await model("free-m", "p2", print_prompt_and_response=False, max_attempts=1)
    free_elapsed = time.monotonic() - t_free

    await throttled_task
    throttled_elapsed = time.monotonic() - t0

    assert throttled_elapsed >= 0.40
    assert req_cap.total == 1
    assert [m for m, _ in model.call_times] == ["free-m", "throttled-m"]
    assert free_elapsed < 0.25


@pytest.mark.asyncio
async def test_openai_model_raises_immediately_when_capacity_cannot_fit_request():
    model = _DummyOpenAIModel(token_count=10)
    model.model_ids.update({"low-req", "low-tok"})

    model.request_capacity["low-req"] = Resource(refresh_rate=0.5)
    model.token_capacity["low-req"] = Resource(refresh_rate=60_000.0)
    with pytest.raises(ValueError, match="Request rate limit capacity"):
        await asyncio.wait_for(
            model("low-req", "p", print_prompt_and_response=False, max_attempts=1),
            timeout=1.0,
        )

    model.request_capacity["low-tok"] = Resource(refresh_rate=60.0)
    model.token_capacity["low-tok"] = Resource(refresh_rate=5.0)
    with pytest.raises(ValueError, match="Prompt is too long"):
        await asyncio.wait_for(
            model("low-tok", "p", print_prompt_and_response=False, max_attempts=1),
            timeout=1.0,
        )
