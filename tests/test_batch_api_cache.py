"""Unit tests for BatchInferenceAPI caching.

These tests replace the provider batch call with a fake, so they don't make any API calls.
"""

from pathlib import Path

import pytest

from safetytooling.apis.batch_api import BatchInferenceAPI
from safetytooling.data_models import ChatMessage, LLMResponse, MessageRole, Prompt

MODEL_ID = "claude-3-5-haiku-20241022"


def _make_batch_api(tmp_path: Path) -> BatchInferenceAPI:
    return BatchInferenceAPI(
        log_dir=tmp_path / "logs",
        prompt_history_dir=None,
        cache_dir=tmp_path / "cache",
        anthropic_api_key="test-key",
        openai_api_key="test-key",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk, expected_batch_sizes", [(None, [4]), (2, [2, 2])], ids=["single_batch", "two_chunks"])
async def test_batch_api_caches_each_prompt_with_its_own_response(monkeypatch, tmp_path, chunk, expected_batch_sizes):
    """Each prompt must be cached with its own response, whether the prompts go in one batch or several."""
    monkeypatch.delenv("NO_CACHE", raising=False)
    monkeypatch.delenv("REDIS_CACHE", raising=False)

    prompts = [Prompt(messages=[ChatMessage(content=f"Say {i}", role=MessageRole.user)]) for i in range(4)]
    expected_completions = [f"Say {i}" for i in range(4)]
    batch_sizes = []

    async def fake_anthropic_batch(model_id, prompts, max_tokens, **kwargs):
        # Echo each prompt back so that every response identifies the prompt it was generated for
        batch_sizes.append(len(prompts))
        responses = [
            LLMResponse(model_id=model_id, completion=prompt.messages[0].content, stop_reason="stop_sequence", cost=0)
            for prompt in prompts
        ]
        return responses, f"batch_{len(batch_sizes)}"

    batch_api = _make_batch_api(tmp_path)
    monkeypatch.setattr(batch_api, "_anthropic_batch", fake_anthropic_batch)
    responses, _ = await batch_api(model_id=MODEL_ID, prompts=prompts, max_tokens=10, chunk=chunk)

    assert batch_sizes == expected_batch_sizes
    assert [response.completion for response in responses] == expected_completions

    # A fresh instance has nothing in memory, so it has to read back what was written to the cache
    async def unexpected_batch(*args, **kwargs):
        raise AssertionError("All prompts should have been served from the cache")

    cached_batch_api = _make_batch_api(tmp_path)
    monkeypatch.setattr(cached_batch_api, "_anthropic_batch", unexpected_batch)
    cached_responses, batch_id = await cached_batch_api(model_id=MODEL_ID, prompts=prompts, max_tokens=10, chunk=chunk)

    assert batch_id == "cached"
    assert [response.completion for response in cached_responses] == expected_completions
