"""Offline tests: a paused Anthropic turn is continued. The real SDK talks to a fake transport."""

import json

import anthropic
import httpx
import pytest
from langchain_core.tools import tool

from safetytooling.apis.inference.anthropic import MAX_PAUSE_CONTINUATIONS, AnthropicChatModel
from safetytooling.data_models import ChatMessage, MessageRole, Prompt
from safetytooling.data_models.inference import LLMResponse, StopReason


def message(text, stop_reason):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def model_with(replies):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=replies[min(len(requests), len(replies)) - 1])

    model = AnthropicChatModel(num_threads=1, anthropic_api_key="test")
    model.aclient = anthropic.AsyncAnthropic(
        api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    return model, requests


async def ask(model, **kwargs):
    prompt = Prompt(messages=[ChatMessage(role=MessageRole.user, content="hi")])
    return (await model("claude-test", prompt, print_prompt_and_response=False, max_attempts=1, **kwargs))[0]


@pytest.mark.asyncio
async def test_paused_turn_is_continued():
    model, requests = model_with([message("first", "pause_turn"), message("second", "end_turn")])
    response = await ask(model)

    assert response.completion == "first\n\nsecond"
    assert response.stop_reason == StopReason.STOP_SEQUENCE
    assert (response.usage.input_tokens, response.usage.output_tokens) == (20, 10)
    assert len(requests) == 2
    assert requests[1]["messages"][:-1] == requests[0]["messages"]
    assert requests[1]["messages"][-1]["role"] == "assistant"
    assert requests[1]["messages"][-1]["content"][0]["text"] == "first"
    assert requests[1]["max_tokens"] == requests[0]["max_tokens"]


@pytest.mark.asyncio
async def test_continuations_are_bounded():
    model, requests = model_with([message("more", "pause_turn")])
    response = await ask(model)

    assert len(requests) == MAX_PAUSE_CONTINUATIONS + 1
    assert response.stop_reason == StopReason.PAUSE_TURN


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return "found " + query


@pytest.mark.asyncio
async def test_paused_turn_is_continued_in_the_tool_loop():
    use = message("calling", "tool_use")
    use["content"].append({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"query": "x"}})
    model, requests = model_with([message("first", "pause_turn"), use, message("done", "end_turn")])
    response = await ask(model, tools=[lookup])

    assert len(requests) == 3
    assert [block["type"] for block in requests[2]["messages"][-2]["content"]] == ["text", "text", "tool_use"]
    assert requests[2]["messages"][-1]["content"][0]["content"] == "found x"
    assert response.completion.endswith("done")
    assert (response.usage.input_tokens, response.usage.output_tokens) == (30, 15)


def test_pause_turn_parses():
    assert LLMResponse(model_id="m", completion="", stop_reason="pause_turn").stop_reason == StopReason.PAUSE_TURN
