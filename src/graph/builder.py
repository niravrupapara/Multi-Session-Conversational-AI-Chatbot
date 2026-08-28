from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.db.connection import DB_PATH, get_conn
from src.graph.nodes.agent import agent_node
from src.graph.nodes.remember import remember_node
from src.graph.nodes.tools import tools_node
from src.graph.state import ChatState
from src.memory.long_term import SqliteStore
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)
config = load_config()


def should_continue(state: ChatState) -> str:
    """ReAct router: checks if the agent requested tool calls."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info(f"ReAct router: routing to 'tools' for {len(last_message.tool_calls)} calls")
        return "tools"
    logger.info("ReAct router: no tool calls requested -> routing to END")
    return END


def build_graph():
    """Builds the full LangGraph graph: parallel remember fact extractor + ReAct agent/tools loop."""
    builder = StateGraph(ChatState)

    # Add Nodes
    builder.add_node("remember", remember_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)

    # Parallel Start: both remember and agent execute concurrently from START
    builder.add_edge(START, "remember")
    builder.add_edge(START, "agent")
    builder.add_edge("remember", END)

    # ReAct Cycle: agent -> should_continue -> tools -> agent
    builder.add_conditional_edges("agent", should_continue, ["tools", END])
    builder.add_edge("tools", "agent")

    conn = get_conn()
    checkpointer = SqliteSaver(conn)
    store = SqliteStore()

    logger.info(f"LangGraph ReAct Graph compiled | SQLite: {DB_PATH}")

    return builder.compile(checkpointer=checkpointer, store=store)


