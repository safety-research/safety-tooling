"""Unit tests for the retry loop in AnthropicChatModel.

The Anthropic client is replaced with a fake, so these tests make no API calls.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from anthropic.types import Message, TextBlock, Usage
from langchain.tools import tool

from safetytooling.apis.inference.anthropic import AnthropicChatModel
from safetytooling.data_models import ChatMessage, MessageRole, Prompt

MODEL_ID = "claude-3-5-haiku-20241022"
PROMPT = Prompt(messages=[ChatMessage(role=MessageRole.user, content="Hello")])


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return "sunny"


class FakeMessages:
    """Stand-in for `AsyncAnthropic.messages` that records the kwargs of every `create` call."""

    def __init__(self, num_failures: int = 0):
        self.num_failures = num_failures
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.num_failures:
            raise RuntimeError("Simulated transient API error")
        return Message(
            id=f"msg_{len(self.calls)}",
            content=[TextBlock(type="text", text=f"attempt {len(self.calls)}")],
            model=kwargs["model"],
            role="assistant",
            stop_reason="end_turn",
            stop_sequence=None,
            type="message",
            usage=Usage(input_tokens=1, output_tokens=1),
        )


@pytest.fixture(autouse=True)
def no_backoff():
    """Skip the exponential backoff between attempts."""
    with patch.object(asyncio, "sleep", new=AsyncMock()):
        yield


def make_model(fake_messages: FakeMessages) -> AnthropicChatModel:
    model = AnthropicChatModel(num_threads=1, anthropic_api_key="test-key")
    model.aclient = SimpleNamespace(messages=fake_messages)
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [None, [get_weather]], ids=["no_tools", "tools"])
async def test_kwargs_kept_when_retrying_after_api_error(tools):
    """A retry after a failed request must resend the same kwargs, including the caller's max_tokens."""
    fake_messages = FakeMessages(num_failures=2)
    model = make_model(fake_messages)

    responses = await model(
        model_id=MODEL_ID,
        prompt=PROMPT,
        print_prompt_and_response=False,
        max_attempts=5,
        tools=tools,
        max_tokens=8000,
        temperature=0.5,
        stop=["END"],
    )

    assert responses[0].completion == "attempt 3"
    assert [call["max_tokens"] for call in fake_messages.calls] == [8000, 8000, 8000]
    assert fake_messages.calls[0]["temperature"] == 0.5
    assert fake_messages.calls[0]["stop_sequences"] == ["END"]
    assert fake_messages.calls == [fake_messages.calls[0]] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [None, [get_weather]], ids=["no_tools", "tools"])
async def test_kwargs_kept_when_retrying_after_invalid_response(tools):
    """A retry after is_valid rejects a response must resend the same kwargs, including the caller's max_tokens."""
    fake_messages = FakeMessages()
    model = make_model(fake_messages)

    responses = await model(
        model_id=MODEL_ID,
        prompt=PROMPT,
        print_prompt_and_response=False,
        max_attempts=5,
        is_valid=lambda _: len(fake_messages.calls) > 1,
        tools=tools,
        max_tokens=8000,
        temperature=0.5,
        stop=["END"],
    )

    assert responses[0].completion == "attempt 2"
    assert [call["max_tokens"] for call in fake_messages.calls] == [8000, 8000]
    assert fake_messages.calls[0]["temperature"] == 0.5
    assert fake_messages.calls[0]["stop_sequences"] == ["END"]
    assert fake_messages.calls == [fake_messages.calls[0]] * 2
