"""Chat-template rendering shared by LoRA training and local inference.

Both go through the tokenizer's own `apply_chat_template` with `enable_thinking=False`:

- inference: `render_prompt(tokenizer, messages)` = the conversation plus the generation prompt
  (for Qwen3: "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n");
- training: `training_texts` returns that same prompt string and the completion
  `<target JSON><end token>`. The loss is computed on the completion tokens only.

`check_training_rendering` verifies that prompt + completion is exactly what the chat template
renders for the conversation with the assistant answer (including the empty thinking block), so
training and inference see identical text.
"""

from __future__ import annotations

from typing import Any, Protocol

from travel_agent.understanding.prompt import Message, build_messages

IGNORE_INDEX = -100


class ChatTokenizer(Protocol):
    eos_token: str

    def apply_chat_template(self, conversation: list[Message], **kwargs: Any) -> Any: ...


def render_prompt(tokenizer: ChatTokenizer, messages: list[Message]) -> str:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return str(text)


def render_conversation(tokenizer: ChatTokenizer, messages: list[Message]) -> str:
    """Full rendering of a conversation that ends with the assistant answer."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    return str(text)


def end_token(tokenizer: ChatTokenizer) -> str:
    """Token that closes an assistant turn (Qwen3 instruct: <|im_end|>)."""
    return tokenizer.eos_token


def training_texts(tokenizer: ChatTokenizer, text: str, target: str) -> tuple[str, str]:
    """(prompt, completion) for one training example; prompt == inference prompt."""
    prompt = render_prompt(tokenizer, build_messages(text))
    return prompt, target + end_token(tokenizer)


def check_training_rendering(tokenizer: ChatTokenizer, text: str, target: str) -> None:
    """Raise ValueError if prompt + completion differs from the template's full rendering."""
    prompt, completion = training_texts(tokenizer, text, target)
    messages = [*build_messages(text), {"role": "assistant", "content": target}]
    full = render_conversation(tokenizer, messages)
    if not full.startswith(prompt + completion):
        raise ValueError("training text differs from the chat template rendering")
    rest = full[len(prompt + completion) :]
    if rest.strip():
        raise ValueError(f"chat template adds text after the end token: {rest!r}")


def tokenize_example(
    tokenizer: Any, prompt: str, completion: str, max_length: int
) -> dict[str, list[int]] | None:
    """input_ids / attention_mask / labels with the prompt masked (-100).

    The prompt and the completion are tokenized separately, as at inference (prompt encoded,
    then generated tokens appended). Returns None if the example is longer than max_length:
    truncating would cut the answer or the instructions, so such examples are skipped and counted.
    """
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    completion_ids = list(tokenizer(completion, add_special_tokens=False)["input_ids"])
    if len(prompt_ids) + len(completion_ids) > max_length:
        return None
    input_ids = prompt_ids + completion_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + completion_ids,
    }
