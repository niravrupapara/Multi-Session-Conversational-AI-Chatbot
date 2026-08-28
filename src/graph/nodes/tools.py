from langchain_core.messages import ToolMessage
from src.agents.tools import ALL_TOOLS
from src.graph.state import ChatState
from src.utils.logger import get_logger
from src.utils.runtime_config import add_tool_call

logger = get_logger(__name__)

TOOL_MAP = {t.name: t for t in ALL_TOOLS}


def tools_node(state: ChatState) -> dict:
    """Executes tool calls requested by the agent and returns ToolMessages to graph state."""
    last_message = state["messages"][-1]
    tool_messages = []

    for tc in getattr(last_message, "tool_calls", []):
        tool_name = tc["name"]
        tool_args = tc.get("args", {})
        tool_id = tc["id"]

        logger.info(f"ReAct Tool execution: {tool_name} | args: {tool_args}")
        tool_fn = TOOL_MAP.get(tool_name)

        if tool_fn:
            try:
                result = tool_fn.invoke(tool_args)
            except Exception as e:
                logger.error(f"Error invoking {tool_name}: {e}")
                result = f"Error executing {tool_name}: {e}"
        else:
            result = f"Tool '{tool_name}' not found."

        add_tool_call(tool_name)
        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=tool_id, name=tool_name)
        )

    return {"messages": tool_messages}
