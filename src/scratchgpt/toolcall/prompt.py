"""Turn tool-calling examples into token ids for the scratch model.

Layout: `<|tools|>names<|user|>request<|call|>JSON<|end|>` and, for a follow-up
turn, `<|result|>tool output<|answer|>reply<|end|>`. Only the JSON, the reply
and the two `<|end|>` tokens are training targets.

The model sees tool names, not schemas: a model of a few million parameters
cannot read a schema in context, so the schema is enforced by the constrained
decoder instead. Untrusted text is encoded without special-token recognition.
"""

from scratchgpt.model.gpt import IGNORE_INDEX
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall.format import Example, ToolCall, ToolSpec, serialize_call

MAX_RESULT_CHARS = 80


def _fit_request(tokenizer: BPETokenizer, request: str, budget: int) -> list[int]:
    """Encode a request, keeping its tail when it is longer than `budget` tokens."""
    ids = tokenizer.encode(request)
    return ids if len(ids) <= budget else ids[-budget:]


def call_prompt_ids(
    tokenizer: BPETokenizer, tools: list[ToolSpec], request: str, max_tokens: int
) -> list[int]:
    """Prompt that ends just before the JSON call, at most `max_tokens` long."""
    head = [tokenizer.special_id("<|tools|>")]
    head += tokenizer.encode(" ".join(tool.name for tool in tools))
    head.append(tokenizer.special_id("<|user|>"))
    budget = max_tokens - len(head) - 1
    if budget < 1:
        raise ValueError("the tool list alone does not fit the prompt budget")
    return [*head, *_fit_request(tokenizer, request, budget), tokenizer.special_id("<|call|>")]


def answer_prompt_ids(
    tokenizer: BPETokenizer,
    tools: list[ToolSpec],
    request: str,
    call: ToolCall,
    result: str,
    max_tokens: int,
) -> list[int]:
    """Prompt that ends just before the reply to a tool result."""
    tool = next((t for t in tools if t.name == call.name), None)
    tail = tokenizer.encode(serialize_call(call, tool))
    tail.append(tokenizer.special_id("<|end|>"))
    tail.append(tokenizer.special_id("<|result|>"))
    tail += tokenizer.encode(result[:MAX_RESULT_CHARS])
    tail.append(tokenizer.special_id("<|answer|>"))
    head = call_prompt_ids(tokenizer, tools, request, max(max_tokens - len(tail), 8))
    return [*head, *tail][-max_tokens:]


def encode_example(tokenizer: BPETokenizer, example: Example) -> tuple[list[int], list[int]]:
    """Return `(ids, labels)`; labels are `IGNORE_INDEX` on everything but the targets."""
    tool = next((t for t in example.tools if t.name == example.call.name), None)
    end = tokenizer.special_id("<|end|>")
    prompt = call_prompt_ids(tokenizer, example.tools, example.request, max_tokens=10**9)
    target = [*tokenizer.encode(serialize_call(example.call, tool)), end]
    ids = [*prompt, *target]
    labels = [IGNORE_INDEX] * len(prompt) + target
    if example.result is not None and example.answer is not None:
        context = [
            tokenizer.special_id("<|result|>"),
            *tokenizer.encode(example.result[:MAX_RESULT_CHARS]),
            tokenizer.special_id("<|answer|>"),
        ]
        reply = [*tokenizer.encode(example.answer), end]
        ids += [*context, *reply]
        labels += [IGNORE_INDEX] * len(context) + reply
    return ids, labels
