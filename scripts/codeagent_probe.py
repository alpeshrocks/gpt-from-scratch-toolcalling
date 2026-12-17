"""Send one request to `scratchgpt serve` through the sibling coding agent's own provider.

Run with the sibling repository's interpreter (it imports `codeagent`, not
`scratchgpt`); `scripts/run_with_codeagent.sh` does that. The request carries the
sibling's real tool specifications, so a successful reply shows that the server
accepts its schemas and that its provider can parse the tool call.
"""

import json
import sys

from codeagent.providers.openai_compat import OpenAICompatProvider
from codeagent.tools import core_tools, spec_of
from codeagent.types import Message, ModelRequest, Text


def main(base_url: str) -> None:
    tools = tuple(spec_of(tool) for tool in core_tools())
    provider = OpenAICompatProvider("scratchgpt", base_url=base_url, max_retries=0)
    request = ModelRequest(
        system="You are a coding agent.",
        messages=(Message("user", (Text("Read src/main.py for me."),)),),
        tools=tools,
        max_output_tokens=256,
    )
    response = provider.complete(request)
    calls = [
        {"name": call.name, "arguments": call.arguments, "parse_error": call.parse_error}
        for call in response.message.tool_calls
    ]
    sys.stdout.write(f"tools offered: {', '.join(tool.name for tool in tools)}\n")
    sys.stdout.write("user: Read src/main.py for me.\n")
    sys.stdout.write(f"stop: {response.stop.name}\n")
    sys.stdout.write(f"tool calls: {json.dumps(calls)}\n")
    sys.stdout.write(
        f"usage: {response.usage.input_tokens} prompt tokens, "
        f"{response.usage.output_tokens} completion tokens\n"
    )


if __name__ == "__main__":
    main(sys.argv[1])
