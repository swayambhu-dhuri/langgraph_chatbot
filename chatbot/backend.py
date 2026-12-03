"""LangGraph backend: state, graph construction and helpers (no UI code)."""
from collections.abc import Iterator
from typing import Annotated, TypedDict

from dotenv import find_dotenv, load_dotenv
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
import os

import requests
import random
import sqlite3
load_dotenv(find_dotenv())

MODEL_NAME = "gpt-4o-mini"
CHAT_NODE = "chat_node"
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
CHECKPOINTER = SqliteSaver(conn=conn)

search_tool = DuckDuckGoSearchRun()

@tool
def calculator(num1: float, num2: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    :param num1:
    :param num2:
    :param operation:
    :return:
    """
    try:
        if operation == "add":
            result = num1 + num2
        elif operation == "sub":
            result = num1 - num2
        elif operation == "mul":
            result = num1 * num2
        elif operation == "div":
            if num2 == 0:
                return {"error": "Division by zero is not allowed"}
            result = num1/num2
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "num1": num1,
            "num2": num2,
            "operation": operation,
            "result": result
        }

    except Exception as e:
        return {"error": str(e)}



@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g 'AAPL', 'TSLA'
    :param symbol:
    :return:
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={os.getenv('ALPHAVANTAGE_API_KEY')}"
    resp = requests.get(url)
    return resp.json()


tools = [get_stock_price, search_tool, calculator]
tool_node = ToolNode(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the chatbot graph. Pass a persistent checkpointer for production."""
    model = ChatOpenAI(model=MODEL_NAME, streaming=True)

    model = model.bind_tools(tools)

    def chat_node(state: ChatState) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    builder = StateGraph(ChatState)
    builder.add_node(CHAT_NODE, chat_node)
    builder.add_node("tools", tool_node)
    builder.add_edge(START, CHAT_NODE)
    builder.add_conditional_edges(CHAT_NODE, tools_condition)

    builder.add_edge("tools", CHAT_NODE)
    builder.add_edge(CHAT_NODE, END)
    return builder.compile(checkpointer=checkpointer or SqliteSaver(conn=conn))


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def stream_reply(graph, thread_id: str, user_text: str) -> Iterator[str]:
    """Yield only the assistant's text tokens produced by the chat node."""
    events = graph.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=thread_config(thread_id),
        stream_mode="messages",
    )
    for chunk, metadata in events:
        if (
            metadata.get("langgraph_node") == CHAT_NODE
            and isinstance(chunk, AIMessageChunk)
            and isinstance(chunk.content, str)
            and chunk.content
        ):
            yield chunk.content


def load_history(graph, thread_id: str) -> list[dict]:
    """Rebuild UI messages from the checkpointed state of a thread."""
    state = graph.get_state(thread_config(thread_id))
    history = []
    for msg in state.values.get("messages", []):
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            history.append({"role": "assistant", "content": msg.content})
    return history


def retrieve_all_threads():
    all_threads = set()

    for checkpoint in CHECKPOINTER.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)