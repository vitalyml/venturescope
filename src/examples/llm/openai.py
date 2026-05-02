"""OpenAI — plain text, structured output, tool calling."""

from pydantic import BaseModel

from venturescope.llm import OpenAIClient
from venturescope.llm.tools import ToolParam

client = OpenAIClient(model="gpt-4o-mini", api_key="YOUR_KEY", timeout=30.0)


# plain text
reply = client.complete(
    system="You are a concise assistant.",
    user="What is the capital of France?",
)
print(reply)  # Paris


# structured output
class Sentiment(BaseModel):
    label: str  # positive / negative / neutral
    score: float


result = client.structured(
    system="Classify the sentiment.",
    user="I love this product!",
    schema=Sentiment,
)
print(result.label, result.score)


# tool calling
tools = [
    ToolParam(
        name="get_weather",
        description="Get current weather for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    )
]

turn = client.complete_with_tools(
    messages=[
        {"role": "system", "content": "You have access to weather tools."},
        {"role": "user", "content": "What's the weather in Tokyo?"},
    ],
    tools=tools,
)
for call in turn.tool_calls:
    print(call.name, call.parsed_arguments())  # get_weather {'city': 'Tokyo'}
