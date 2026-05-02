"""LLMClientChatModel — LangChain/LangGraph adapter."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from typing_extensions import TypedDict

from venturescope.llm import FakeLLMClient, LLMClientChatModel, ToolParam
from venturescope.llm.tools import ToolCall, ToolTurnResult

# ---------------------------------------------------------------------------
# plain text via invoke
# ---------------------------------------------------------------------------

fake = FakeLLMClient(text_responses=["Paris"])
model = LLMClientChatModel(client=fake)

reply = model.invoke(
    [
        SystemMessage("You are a concise assistant."),
        HumanMessage("What is the capital of France?"),
    ]
)
print(reply.content)  # Paris


# ---------------------------------------------------------------------------
# structured output
# ---------------------------------------------------------------------------


class Sentiment(BaseModel):
    label: str  # positive / negative / neutral
    score: float


# from venturescope.llm import OpenAIClient
# real = OpenAIClient(model="gpt-4o-mini", api_key="YOUR_KEY", timeout=30.0)
# model = LLMClientChatModel(client=real)

fake = FakeLLMClient(structured_responses=[{"label": "positive", "score": 0.9}])
model = LLMClientChatModel(client=fake)
chain = model.with_structured_output(Sentiment)

result = chain.invoke(
    [
        SystemMessage("Classify the sentiment."),
        HumanMessage("I love this product!"),
    ]
)
print(result.label, result.score)  # positive 0.9


# ---------------------------------------------------------------------------
# tool calling via bind_tools
# ---------------------------------------------------------------------------

weather_tool = ToolParam(
    name="get_weather",
    description="Get current weather for a city.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
)

fake = FakeLLMClient(
    tool_turn_responses=[
        ToolTurnResult(
            text="",
            tool_calls=[ToolCall(id="c1", name="get_weather", arguments='{"city": "Tokyo"}')],
            assistant_message={"role": "assistant", "content": None},
        )
    ]
)
model = LLMClientChatModel(client=fake)
bound = model.bind_tools([weather_tool])

reply = bound.invoke([HumanMessage("What's the weather in Tokyo?")])
print(reply.tool_calls)
# [{'name': 'get_weather', 'args': {'city': 'Tokyo'}, 'id': 'c1', 'type': 'tool_call'}]


# ---------------------------------------------------------------------------
# LangGraph: conditional branching
#
# Graph:  classify → [positive] → praise
#                  → [negative] → warn
# ---------------------------------------------------------------------------


class State(TypedDict):
    text: str
    sentiment: str
    reply: str


def classify_node(state: State) -> State:
    fake = FakeLLMClient(text_responses=["positive" if "love" in state["text"] else "negative"])
    model = LLMClientChatModel(client=fake)
    label = model.invoke([HumanMessage(state["text"])]).content
    return {"sentiment": label}


def praise_node(state: State) -> State:
    return {"reply": f"Great to hear you feel positive: «{state['text']}»"}


def warn_node(state: State) -> State:
    return {"reply": f"Sorry to hear that: «{state['text']}»"}


def route(state: State) -> Literal["praise", "warn"]:
    return "praise" if state["sentiment"] == "positive" else "warn"


builder = StateGraph(State)
builder.add_node("classify", classify_node)
builder.add_node("praise", praise_node)
builder.add_node("warn", warn_node)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route)
builder.add_edge("praise", END)
builder.add_edge("warn", END)

graph = builder.compile()

for text in ["I love this!", "This is terrible."]:
    out = graph.invoke({"text": text, "sentiment": "", "reply": ""})
    print(out["reply"])
