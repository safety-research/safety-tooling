import asyncio
import copy
import json
import logging
import time
from pathlib import Path
from traceback import format_exc

import anthropic.types
from anthropic import AsyncAnthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from langchain.tools import BaseTool

from safetytooling.data_models import ChatMessage, LLMResponse, MessageRole, Prompt, Usage
from safetytooling.utils.tool_utils import convert_tools_to_anthropic

from .model import InferenceAPIModel

ANTHROPIC_MODELS = {
    "claude-3-5-sonnet-latest",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-sonnet-20240620",
    "claude-3-5-haiku-20241022",
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
    "research-claude-cabernet",
    "claude-3-7-sonnet-20250219",
    "claude-opus-4-1-20250805",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5-20251001",
}

VISION_MODELS = {
    "claude-3-5-sonnet-20241022",
    "claude-3-5-sonnet-20240620",
    "claude-3-opus-20240229",
    "claude-3-7-sonnet-20250219",
}

LOGGER = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_RPM = 50
DEFAULT_ANTHROPIC_TPM = 40_000


class _RateLimitCapacityError(ValueError):
    pass


class _RateLimitResource:
    """Token-bucket rate-limit resource replenished continuously per minute."""

    def __init__(self, refresh_rate: float, total: float = 0, throughput: float = 0):
        self.refresh_rate = refresh_rate
        self.total = total
        self.throughput = throughput
        now = time.monotonic()
        self.last_update_time = now
        self.start_time = now
        self.value = self.refresh_rate

    def _replenish(self) -> None:
        curr_time = time.monotonic()
        dt = max(0.0, curr_time - self.last_update_time)
        self.value = min(
            self.refresh_rate,
            self.value + dt * self.refresh_rate / 60,
        )
        self.last_update_time = curr_time
        elapsed = curr_time - self.start_time
        self.throughput = (self.total / elapsed * 60) if elapsed > 0 else 0.0

    def geq(self, amount: float) -> bool:
        self._replenish()
        return self.value >= amount

    def consume(self, amount: float) -> None:
        if amount < 0:
            raise ValueError(f"Cannot consume a negative amount: {amount}")
        assert self.geq(amount), f"Resource does not have enough capacity to consume {amount} units"
        self.value -= amount
        self.total += amount


def _parse_int_header(headers: dict[str, str], key: str) -> int | None:
    raw = headers.get(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


class AnthropicChatModel(InferenceAPIModel):
    frac_rate_limit: float | None = None

    def __init__(
        self,
        num_threads: int,
        prompt_history_dir: Path | None = None,
        anthropic_api_key: str | None = None,
        frac_rate_limit: float | None = None,
    ):
        if frac_rate_limit is not None and not (0 < frac_rate_limit <= 1):
            raise ValueError("frac_rate_limit must be in (0, 1]")
        self.num_threads = num_threads
        self.prompt_history_dir = prompt_history_dir
        self.frac_rate_limit = frac_rate_limit
        if anthropic_api_key:
            self.aclient = AsyncAnthropic(api_key=anthropic_api_key)
        else:
            self.aclient = AsyncAnthropic()

        self.available_requests = asyncio.BoundedSemaphore(int(self.num_threads))
        self.kwarg_change_name = {"stop": "stop_sequences"}
        self.model_ids: set[str] = set()
        self.request_capacity: dict[str, _RateLimitResource] = {}
        self.token_capacity: dict[str, _RateLimitResource] = {}
        self.input_token_capacity: dict[str, _RateLimitResource] = {}
        self.output_token_capacity: dict[str, _RateLimitResource] = {}
        self.lock_add = asyncio.Lock()
        self.lock_consume = asyncio.Lock()

    @staticmethod
    def _estimate_content_chars(content) -> int:
        if isinstance(content, str):
            return len(content)
        if isinstance(content, list):
            total = 0
            for item in content:
                if isinstance(item, dict):
                    for field in ("text", "thinking", "content"):
                        if isinstance(item.get(field), str):
                            total += len(item[field])
                            break
                elif isinstance(item, str):
                    total += len(item)
                elif hasattr(item, "text") and isinstance(item.text, str):
                    total += len(item.text)
            return total
        return 0

    @classmethod
    def _count_prompt_token_capacity(cls, prompt: Prompt, **kwargs) -> tuple[int, int]:
        buffer = 5
        min_input_tokens = 5
        num_tokens = 0.0
        for message in prompt.messages:
            num_tokens += 1
            num_tokens += cls._estimate_content_chars(message.content) / 4
        input_tokens = max(min_input_tokens, int(num_tokens + buffer))
        max_tokens = kwargs.get("max_tokens", 2000)
        if max_tokens is None:
            max_tokens = 2000
        return input_tokens, max(0, int(max_tokens))

    @classmethod
    def _count_messages_token_capacity(
        cls, chat_messages: list[dict], sys_prompt: str | None, **kwargs
    ) -> tuple[int, int]:
        buffer = 5
        min_input_tokens = 5
        num_tokens = (len(sys_prompt) / 4 + 1) if sys_prompt else 0.0
        for message in chat_messages:
            num_tokens += 1
            num_tokens += cls._estimate_content_chars(message.get("content")) / 4
        input_tokens = max(min_input_tokens, int(num_tokens + buffer))
        max_tokens = kwargs.get("max_tokens", 2000)
        if max_tokens is None:
            max_tokens = 2000
        return input_tokens, max(0, int(max_tokens))

    async def _get_dummy_response_header(self, model_id: str) -> dict[str, str]:
        try:
            raw_response = await self.aclient.messages.with_raw_response.create(
                model=model_id,
                max_tokens=1,
                messages=[{"role": "user", "content": "Say 1"}],
            )
            return {k.lower(): v for k, v in raw_response.headers.items()}
        except Exception as e:
            LOGGER.warning(
                f"Failed to fetch Anthropic rate-limit headers for {model_id} ({e}); "
                f"falling back to defaults (rpm={DEFAULT_ANTHROPIC_RPM}, tpm={DEFAULT_ANTHROPIC_TPM})."
            )
            return {}

    async def add_model_id(self, model_id: str) -> None:
        if model_id in self.model_ids:
            return
        assert self.frac_rate_limit is not None

        headers = {k.lower(): v for k, v in (await self._get_dummy_response_header(model_id)).items()}

        req_limit = _parse_int_header(headers, "anthropic-ratelimit-requests-limit")
        req_remaining = _parse_int_header(headers, "anthropic-ratelimit-requests-remaining")
        if req_limit is None or req_limit <= 0:
            req_limit = DEFAULT_ANTHROPIC_RPM
            req_remaining = req_limit

        in_limit = _parse_int_header(headers, "anthropic-ratelimit-input-tokens-limit")
        in_remaining = _parse_int_header(headers, "anthropic-ratelimit-input-tokens-remaining")
        out_limit = _parse_int_header(headers, "anthropic-ratelimit-output-tokens-limit")
        out_remaining = _parse_int_header(headers, "anthropic-ratelimit-output-tokens-remaining")
        tok_limit = _parse_int_header(headers, "anthropic-ratelimit-tokens-limit")
        tok_remaining = _parse_int_header(headers, "anthropic-ratelimit-tokens-remaining")

        if tok_limit is None or tok_limit <= 0:
            if in_limit is not None and in_limit > 0 and out_limit is not None and out_limit > 0:
                tok_limit = in_limit + out_limit
                if in_remaining is not None and out_remaining is not None:
                    tok_remaining = in_remaining + out_remaining
                else:
                    tok_remaining = tok_limit
            else:
                tok_limit = DEFAULT_ANTHROPIC_TPM
                tok_remaining = tok_limit

        def _make_bucket(limit: int, remaining: int | None) -> _RateLimitResource:
            cap = limit * self.frac_rate_limit
            bucket = _RateLimitResource(cap)
            if remaining is not None:
                consumed = max(0, limit - remaining)
                if consumed > 0:
                    bucket.consume(min(cap, consumed))
            return bucket

        self.request_capacity[model_id] = _make_bucket(req_limit, req_remaining)
        self.token_capacity[model_id] = _make_bucket(tok_limit, tok_remaining)
        if in_limit is not None and in_limit > 0:
            self.input_token_capacity[model_id] = _make_bucket(in_limit, in_remaining)
        if out_limit is not None and out_limit > 0:
            self.output_token_capacity[model_id] = _make_bucket(out_limit, out_remaining)
        self.model_ids.add(model_id)

    def _validate_rate_limit_capacity(self, model_id: str, input_tokens: int, output_tokens: int) -> None:
        total_tokens = input_tokens + output_tokens
        req_cap = self.request_capacity[model_id]
        if req_cap.refresh_rate < 1:
            raise _RateLimitCapacityError(
                f"Request rate limit capacity ({req_cap.refresh_rate}) is less than 1 for {model_id}; "
                "increase anthropic_fraction_rate_limit."
            )
        tok_cap = self.token_capacity[model_id]
        if tok_cap.refresh_rate < total_tokens:
            raise _RateLimitCapacityError(
                f"Request token count ({total_tokens}) exceeds model TPM capacity ({tok_cap.refresh_rate}) "
                f"for {model_id}; reduce prompt/max_tokens or increase anthropic_fraction_rate_limit."
            )
        in_cap = self.input_token_capacity.get(model_id)
        if in_cap is not None and in_cap.refresh_rate < input_tokens:
            raise _RateLimitCapacityError(
                f"Prompt input token count ({input_tokens}) exceeds model input TPM capacity "
                f"({in_cap.refresh_rate}) for {model_id}."
            )
        out_cap = self.output_token_capacity.get(model_id)
        if out_cap is not None and out_cap.refresh_rate < output_tokens:
            raise _RateLimitCapacityError(
                f"Requested max_tokens ({output_tokens}) exceeds model output TPM capacity "
                f"({out_cap.refresh_rate}) for {model_id}."
            )

    async def _acquire_rate_limit(self, model_id: str, input_tokens: int, output_tokens: int) -> None:
        if self.frac_rate_limit is None:
            return
        if model_id not in self.model_ids:
            async with self.lock_add:
                await self.add_model_id(model_id)
        self._validate_rate_limit_capacity(model_id, input_tokens, output_tokens)
        total_tokens = input_tokens + output_tokens
        while True:
            async with self.lock_consume:
                req_cap = self.request_capacity[model_id]
                tok_cap = self.token_capacity[model_id]
                in_cap = self.input_token_capacity.get(model_id)
                out_cap = self.output_token_capacity.get(model_id)
                if (
                    req_cap.geq(1)
                    and tok_cap.geq(total_tokens)
                    and (in_cap is None or in_cap.geq(input_tokens))
                    and (out_cap is None or out_cap.geq(output_tokens))
                ):
                    req_cap.consume(1)
                    tok_cap.consume(total_tokens)
                    if in_cap is not None:
                        in_cap.consume(input_tokens)
                    if out_cap is not None:
                        out_cap.consume(output_tokens)
                    break
            await asyncio.sleep(0.01)

    def _convert_content_blocks_to_list(self, content_blocks) -> list:
        """Convert Anthropic content blocks to a serializable format."""
        result = []
        for block in content_blocks:
            if hasattr(block, "model_dump"):
                result.append(block.model_dump())
            else:
                # Fallback for blocks without model_dump
                block_dict = {"type": block.type}
                if block.type == "text":
                    block_dict["text"] = block.text
                elif block.type == "thinking":
                    block_dict["thinking"] = block.thinking
                    if hasattr(block, "signature"):
                        block_dict["signature"] = block.signature
                elif block.type == "redacted_thinking":
                    block_dict["data"] = block.data
                elif block.type == "tool_use":
                    block_dict["id"] = block.id
                    block_dict["name"] = block.name
                    block_dict["input"] = block.input
                else:
                    block_dict["data"] = str(block)
                result.append(block_dict)
        return result

    def _extract_text_completion(self, generated_content: list[ChatMessage]) -> str:
        """Extract the final text completion from generated content."""
        text_parts = []
        for msg in generated_content:
            if isinstance(msg.content, str):
                text_parts.append(msg.content)
            elif isinstance(msg.content, list):
                # Extract text from content blocks
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
        text_parts = [part for part in text_parts if part.strip() != ""]
        return "\n\n".join(text_parts) if text_parts else ""

    async def _execute_tool_loop(self, chat_messages, model_id, sys_prompt, anthropic_tools, tools, **kwargs):
        """Handle tool execution loop and return all generated content."""
        current_messages = chat_messages.copy()
        total_usage = Usage(input_tokens=0, output_tokens=0)
        all_generated_content = []

        turn = 0
        while True:
            if turn > 0 and self.frac_rate_limit is not None:
                turn_in, turn_out = self._count_messages_token_capacity(current_messages, sys_prompt, **kwargs)
                await self._acquire_rate_limit(model_id, turn_in, turn_out)
            turn += 1
            response = await self.aclient.messages.create(
                messages=current_messages,
                model=model_id,
                max_tokens=kwargs.get("max_tokens", 2000),
                tools=anthropic_tools,
                **{k: v for k, v in kwargs.items() if k != "max_tokens"},
                **(dict(system=sys_prompt) if sys_prompt else {}),
            )

            # Accumulate usage
            if response.usage:
                total_usage.input_tokens += response.usage.input_tokens
                total_usage.output_tokens += response.usage.output_tokens

            # Convert content blocks to serializable format and store as single message
            all_generated_content.append(
                ChatMessage(role=MessageRole.assistant, content=self._convert_content_blocks_to_list(response.content))
            )

            # Check if Claude wants to use tools
            tool_use_blocks = [block for block in response.content if block.type == "tool_use"]

            if not tool_use_blocks:
                # No more tool use, we're done
                break

            # Add Claude's response to the conversation
            current_messages.append({"role": "assistant", "content": response.content})

            # Execute each tool and collect results
            tool_results = []
            for tool_block in tool_use_blocks:
                # Find the corresponding LangChain tool
                langchain_tool = next((t for t in tools if t.name == tool_block.name), None)
                if langchain_tool:
                    try:
                        # Execute the tool
                        if hasattr(langchain_tool, "ainvoke"):
                            tool_result = await langchain_tool.ainvoke(tool_block.input)
                        elif hasattr(langchain_tool, "invoke"):
                            tool_result = langchain_tool.invoke(tool_block.input)
                        else:
                            raise ValueError(f"Tool {langchain_tool.name} does not have an invoke method")

                        result_dict = {
                            "type": "tool_result",
                            "tool_use_id": tool_block.id,
                            "content": str(tool_result),
                        }
                        tool_results.append(result_dict)
                    except Exception as e:
                        error_info = (
                            f"Exception Type: {type(e).__name__}, Error Details: {str(e)}, Traceback: {format_exc()}"
                        )
                        LOGGER.warn(
                            f"Encountered tool call {langchain_tool.name} error: {error_info}, passing error to LLM."
                        )
                        result_dict = {
                            "type": "tool_result",
                            "tool_use_id": tool_block.id,
                            "content": f"Error executing tool: {str(e)}",
                            "is_error": True,
                        }
                        tool_results.append(result_dict)
                else:
                    result_dict = {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": f"Tool {tool_block.name} not found",
                        "is_error": True,
                    }
                    tool_results.append(result_dict)

            # Add tool results to the conversation and generated content
            current_messages.append({"role": "user", "content": tool_results})

            for tool_result, tool_block in zip(tool_results, tool_use_blocks):
                tool_with_content_message = copy.deepcopy(tool_result)
                message = tool_with_content_message.pop("content")
                tool_with_content_message["message"] = message
                tool_with_content_message.pop("type")  # don't need this
                tool_with_content_message["tool_name"] = tool_block.name
                all_generated_content.append(ChatMessage(role=MessageRole.tool, content=tool_with_content_message))

        return response, all_generated_content, total_usage

    async def __call__(
        self,
        model_id: str,
        prompt: Prompt,
        print_prompt_and_response: bool,
        max_attempts: int,
        is_valid=lambda x: True,
        tools: list[BaseTool] | None = None,
        include_thinking_in_completion: bool = False,
        **kwargs,
    ) -> list[LLMResponse]:
        start = time.time()

        if prompt.contains_image():
            assert model_id in VISION_MODELS, f"Model {model_id} does not support images"

        # Convert tools if provided
        anthropic_tools = None
        if tools:
            anthropic_tools = convert_tools_to_anthropic(tools)

        # Rename based on kwarg_change_name
        for k, v in self.kwarg_change_name.items():
            if k in kwargs:
                kwargs[v] = kwargs[k]
                del kwargs[k]

        # Special case: ignore seed parameter since it's used for caching in safety-tooling
        if "seed" in kwargs:
            del kwargs["seed"]

        sys_prompt, chat_messages = prompt.anthropic_format()
        prompt_file = self.create_prompt_history_file(prompt, model_id, self.prompt_history_dir)

        LOGGER.debug(f"Making {model_id} call")
        input_tokens = 0
        output_tokens = 0
        if self.frac_rate_limit is not None:
            input_tokens, output_tokens = self._count_prompt_token_capacity(prompt, **kwargs)
            if model_id not in self.model_ids:
                async with self.lock_add:
                    await self.add_model_id(model_id)
            self._validate_rate_limit_capacity(model_id, input_tokens, output_tokens)

        response: anthropic.types.Message | None = None
        generated_content: list[ChatMessage] = []
        total_usage = None
        duration = None
        api_duration = None

        async with self.available_requests:
            error_list = []
            for i in range(max_attempts):
                if self.frac_rate_limit is not None:
                    await self._acquire_rate_limit(model_id, input_tokens, output_tokens)
                try:
                    api_start = time.time()

                    # Handle tool execution if tools are provided
                    if anthropic_tools:
                        response, generated_content, total_usage = await self._execute_tool_loop(
                            chat_messages, model_id, sys_prompt, anthropic_tools, tools, **kwargs
                        )
                    else:
                        response = await self.aclient.messages.create(
                            messages=chat_messages,
                            model=model_id,
                            max_tokens=kwargs.pop("max_tokens", 2000),
                            **kwargs,
                            **(dict(system=sys_prompt) if sys_prompt else {}),
                        )
                        # Convert content blocks to serializable format and store as single message
                        content_list = self._convert_content_blocks_to_list(response.content)
                        generated_content = [ChatMessage(role=MessageRole.assistant, content=content_list)]

                        total_usage = (
                            Usage(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens)
                            if response.usage
                            else None
                        )

                    api_duration = time.time() - api_start
                    if not is_valid(response):
                        raise RuntimeError(f"Invalid response according to is_valid {response}")
                except (TypeError, anthropic.NotFoundError) as e:
                    raise e
                except Exception as e:
                    if isinstance(e, _RateLimitCapacityError):
                        raise e
                    error_info = (
                        f"Exception Type: {type(e).__name__}, Error Details: {str(e)}, Traceback: {format_exc()}"
                    )
                    LOGGER.warn(f"Encountered API error: {error_info}.\nRetrying now. (Attempt {i})")
                    error_list.append(error_info)
                    api_duration = time.time() - api_start
                    await asyncio.sleep(1.5**i)
                else:
                    break

        duration = time.time() - start
        LOGGER.debug(f"Completed call to {model_id} in {duration}s")

        if response is None:
            if model_id == "research-claude-cabernet":
                LOGGER.error(f"Failed to get a response for {prompt} from any API after {max_attempts} attempts.")
                # check for numbers of different kinds of errors
                n_prompt_blocked_errs = len([e for e in error_list if "Prompt blocked" in e])
                n_try_again_errs = len([e for e in error_list if "try again later" in e])
                LOGGER.error(
                    f"Encountered {n_prompt_blocked_errs} prompt blocked errors and {n_try_again_errs} try again later errors"
                )
                if n_prompt_blocked_errs > n_try_again_errs:
                    stop_reason = "prompt_blocked"
                else:
                    stop_reason = "api_error"

                response = LLMResponse(
                    model_id=model_id,
                    completion="",
                    generated_content=[],
                    stop_reason=stop_reason,
                    duration=duration,
                    api_duration=api_duration,
                    cost=0,
                    usage=None,
                )
            else:
                raise RuntimeError(f"Failed to get a response from the API after {max_attempts} attempts.")
        else:
            # Extract text completion from generated content
            completion = self._extract_text_completion(generated_content)

            # Handle edge case where content is empty (e.g., refusal)
            if len(response.content) == 0:
                completion = ""
                generated_content = []

            response = LLMResponse(
                model_id=model_id,
                completion=completion,
                generated_content=generated_content,
                stop_reason=response.stop_reason,
                duration=duration,
                api_duration=api_duration,
                cost=0,
                usage=total_usage,
            )

        responses = [response]

        self.add_response_to_prompt_file(prompt_file, responses)
        if print_prompt_and_response:
            prompt.pretty_print(responses)

        return responses

    def make_stream_api_call(
        self,
        model_id: str,
        prompt: Prompt,
        max_tokens: int,
        **params,
    ) -> anthropic.AsyncMessageStreamManager:
        sys_prompt, chat_messages = prompt.anthropic_format()
        return self.aclient.messages.stream(
            model=model_id,
            messages=chat_messages,
            **(dict(system=sys_prompt) if sys_prompt else {}),
            max_tokens=max_tokens,
            **params,
        )


class AnthropicModelBatch:
    def __init__(self, anthropic_api_key: str | None = None):
        if anthropic_api_key:
            self.client = anthropic.Anthropic(api_key=anthropic_api_key)
        else:
            self.client = anthropic.Anthropic()

    def create_message_batch(self, requests: list[dict]) -> dict:
        """Create a batch of messages."""
        return self.client.messages.batches.create(requests=requests)

    def retrieve_message_batch(self, batch_id: str) -> dict:
        """Retrieve a message batch."""
        return self.client.messages.batches.retrieve(batch_id)

    async def poll_message_batch(self, batch_id: str) -> dict:
        """Poll a message batch until it is completed."""
        message_batch = None
        minutes_elapsed = 0
        while True:
            message_batch = self.retrieve_message_batch(batch_id)
            if message_batch.processing_status == "ended":
                return message_batch
            if minutes_elapsed % 60 == 59:
                LOGGER.debug(f"Batch {batch_id} is still processing... ({minutes_elapsed} minutes elapsed)")
                print(f"Batch {batch_id} is still processing... ({minutes_elapsed} minutes elapsed)")
            await asyncio.sleep(60)  # Sleep for 1 minute
            minutes_elapsed += 1

    def list_message_batches(self, limit: int = 20) -> list[dict]:
        """List all message batches in the workspace."""
        return [batch for batch in self.client.messages.batches.list(limit=limit)]

    def retrieve_message_batch_results(self, batch_id: str) -> list[dict]:
        """Retrieve results of a message batch."""
        return [result for result in self.client.messages.batches.results(batch_id)]

    def cancel_message_batch(self, batch_id: str) -> dict:
        """Cancel a message batch."""
        return self.client.messages.batches.cancel(batch_id)

    def get_custom_id(self, index: int, prompt: Prompt) -> str:
        """Generate a custom ID for a batch request using index and prompt hash."""
        hash_str = prompt.model_hash()
        return f"{index}_{hash_str}"

    def prompts_to_requests(self, model_id: str, prompts: list[Prompt], max_tokens: int, **kwargs) -> list[Request]:
        # Special case: ignore seed parameter since it's used for caching in safety-tooling
        if "seed" in kwargs:
            del kwargs["seed"]

        requests = []
        for i, prompt in enumerate(prompts):
            sys_prompt, chat_messages = prompt.anthropic_format()
            requests.append(
                Request(
                    custom_id=self.get_custom_id(i, prompt),
                    params=MessageCreateParamsNonStreaming(
                        model=model_id,
                        messages=chat_messages,
                        max_tokens=max_tokens,
                        **(dict(system=sys_prompt) if sys_prompt else {}),
                        **kwargs,
                    ),
                )
            )
        return requests

    def _convert_content_blocks_to_list(self, content_blocks) -> list:
        """Convert Anthropic content blocks to a serializable format."""
        result = []
        for block in content_blocks:
            if hasattr(block, "model_dump"):
                result.append(block.model_dump())
            else:
                # Fallback for blocks without model_dump
                block_dict = {"type": block.type}
                if block.type == "text":
                    block_dict["text"] = block.text
                elif block.type == "thinking":
                    block_dict["thinking"] = block.thinking
                    if hasattr(block, "signature"):
                        block_dict["signature"] = block.signature
                else:
                    block_dict["data"] = str(block)
                result.append(block_dict)
        return result

    def _extract_text_completion(self, generated_content: list[ChatMessage]) -> str:
        """Extract the final text completion from generated content."""
        text_parts = []
        for msg in generated_content:
            if isinstance(msg.content, str):
                text_parts.append(msg.content)
            elif isinstance(msg.content, list):
                # Extract text from content blocks
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
        return "\n".join(text_parts) if text_parts else ""

    async def __call__(
        self,
        model_id: str,
        prompts: list[Prompt],
        max_tokens: int,
        log_dir: Path | None = None,
        **kwargs,
    ) -> tuple[list[LLMResponse], str]:
        assert max_tokens is not None, "Anthropic batch API requires max_tokens to be specified"
        start = time.time()

        custom_ids = [self.get_custom_id(i, prompt) for i, prompt in enumerate(prompts)]
        set_custom_ids = set(custom_ids)
        assert len(set_custom_ids) == len(custom_ids), "Duplicate custom IDs found"

        requests = self.prompts_to_requests(model_id, prompts, max_tokens, **kwargs)
        batch_response = self.create_message_batch(requests=requests)
        batch_id = batch_response.id
        if log_dir is not None:
            log_file = log_dir / f"batch_id_{batch_id}.json"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, "w") as f:
                json.dump(batch_response.model_dump(mode="json"), f)
        print(f"Batch {batch_id} created with {len(prompts)} requests")

        _ = await self.poll_message_batch(batch_id)

        results = self.retrieve_message_batch_results(batch_id)
        LOGGER.info(f"{results[0]=}")

        responses_dict = {}
        for result in results:
            if result.result.type == "succeeded":
                content = result.result.message.content
                usage_data = result.result.message.usage

                # Convert content blocks to serializable format and store as single message
                generated_content = []
                if content:
                    content_list = self._convert_content_blocks_to_list(content)
                    generated_content = [ChatMessage(role=MessageRole.assistant, content=content_list)]

                # Extract text completion
                text = self._extract_text_completion(generated_content)

                assert result.custom_id in set_custom_ids
                responses_dict[result.custom_id] = LLMResponse(
                    model_id=model_id,
                    completion=text,
                    generated_content=generated_content,
                    stop_reason=result.result.message.stop_reason,
                    duration=None,  # Batch does not track individual durations
                    api_duration=None,
                    cost=0,
                    batch_custom_id=result.custom_id,
                    usage=(
                        Usage(input_tokens=usage_data.input_tokens, output_tokens=usage_data.output_tokens)
                        if usage_data
                        else None
                    ),
                )

        responses = []
        for custom_id in custom_ids:
            responses.append(responses_dict[custom_id] if custom_id in responses_dict else None)

        duration = time.time() - start
        LOGGER.debug(f"Completed batch call in {duration}s")

        return responses, batch_id
