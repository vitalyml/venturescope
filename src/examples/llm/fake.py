"""FakeLLMClient — scripted responses for tests."""

from pydantic import BaseModel

from venturescope.llm import FakeLLMClient
from venturescope.llm.tools import ToolCall, ToolTurnResult

# text queue
client = FakeLLMClient(text_responses=["Hello!", "Goodbye!"])
assert client.complete("sys", "msg1") == "Hello!"
assert client.complete("sys", "msg2") == "Goodbye!"


# structured output
class Sentiment(BaseModel):
    label: str
    score: float


client = FakeLLMClient(structured_responses=[{"label": "positive", "score": 0.9}])
result = client.structured("sys", "user", Sentiment)
assert result.label == "positive"


# tool calling
turn = ToolTurnResult(
    text="",
    tool_calls=[ToolCall(id="c1", name="get_weather", arguments='{"city": "Tokyo"}')],
    assistant_message={"role": "assistant", "content": None},
)
client = FakeLLMClient(tool_turn_responses=[turn])
result = client.complete_with_tools(messages=[], tools=[])
assert result.tool_calls[0].parsed_arguments() == {"city": "Tokyo"}
