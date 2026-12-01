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
import sqlite3
load_dotenv(find_dotenv())

MODEL_NAME = "gpt-4o-mini"
CHAT_NODE = "chat_node"
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
CHECKPOINTER = SqliteSaver(conn=conn)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the chatbot graph. Pass a persistent checkpointer for production."""
    model = ChatOpenAI(model=MODEL_NAME, streaming=True)

    def chat_node(state: ChatState) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    builder = StateGraph(ChatState)
    builder.add_node(CHAT_NODE, chat_node)
    builder.add_edge(START, CHAT_NODE)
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