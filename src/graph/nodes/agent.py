import json

from langchain_core.messages import AIMessage
from langgraph.store.base import BaseStore
from src.agents.tools import ALL_TOOLS
from src.agents.tools.rag_search import get_session_id
from src.graph.state import ChatState
from src.memory.long_term import NAMESPACE, format_memories
from src.memory.short_term import WINDOW_SIZE, should_summarize, summarize_messages
from src.rag.retriever import session_has_documents
from src.utils.config_loader import load_config
from src.utils.llm_client import get_mistral_client
from src.utils.logger import get_logger
from src.utils.runtime_config import get_override

logger = get_logger(__name__)
config = load_config()

client = get_mistral_client()


def _to_mistral_format(messages: list) -> list:
    formatted = []
    for msg in messages:
        if msg.type == "human":
            formatted.append({"role": "user", "content": msg.content})
        elif msg.type == "ai":
            item = {"role": "assistant", "content": msg.content or ""}
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("args", {})) if isinstance(tc.get("args"), dict) else str(tc.get("args", "{}")),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            formatted.append(item)
        elif msg.type == "tool":
            formatted.append({
                "role": "tool",
                "name": getattr(msg, "name", ""),
                "content": str(msg.content),
                "tool_call_id": getattr(msg, "tool_call_id", ""),
            })
        elif msg.type == "system":
            formatted.append({"role": "system", "content": msg.content})
        else:
            formatted.append({"role": "user", "content": str(msg.content)})

    # Strip any leading orphan tool messages that lost their parent assistant message due to window slicing
    while formatted and formatted[0].get("role") == "tool":
        formatted.pop(0)

    return formatted


def _get_mistral_tools() -> list:
    tools = []
    for t in ALL_TOOLS:
        schema = t.args_schema.model_json_schema() if t.args_schema else {"type": "object", "properties": {}}
        schema.pop("title", None)
        tools.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": schema,
            },
        })
    return tools


MISTRAL_TOOLS = _get_mistral_tools()


def _build_system_message() -> dict | None:
    session_id = get_session_id()
    if session_id and session_has_documents(session_id):
        return {
            "role": "system",
            "content": (
                "The user has uploaded documents for this session. "
                "When answering questions about their content, always use the rag_search tool to find relevant information."
            ),
        }
    return None


def agent_node(state: ChatState, store: BaseStore) -> dict:
    """ReAct Agent reasoning node: analyzes context and either calls a tool or generates a final answer."""
    logger.info("Agent ReAct node activated")
    all_messages = state["messages"]
    existing_summary = state.get("summary", "")
    last_summarized_count = state.get("last_summarized_count", 0)

    # Dynamic settings
    threshold = get_override("summary_threshold", config.get("memory", {}).get("summary_threshold", 10))

    new_summary = existing_summary
    new_last_summarized_count = last_summarized_count
    message_count = len(all_messages)

    # Short-term summary check
    if should_summarize(message_count, threshold, existing_summary, last_summarized_count):
        target_cutoff = max(0, message_count - WINDOW_SIZE)
        new_unsummarized_messages = all_messages[last_summarized_count:target_cutoff]

        if new_unsummarized_messages:
            new_summary = summarize_messages(new_unsummarized_messages, existing_summary)
            new_last_summarized_count = target_cutoff
            logger.info(f"Updated summarized cutoff index to {new_last_summarized_count}")

    # Build Unified System Prompt
    system_sections = [
        (
            "You are an intelligent ReAct AI Assistant capable of multi-step reasoning and tool execution. "
            "When external information, real-time web search, math calculation, stock price, or document retrieval is needed, "
            "invoke the appropriate tool. Once tool results are observed, synthesize a helpful, direct response."
        )
    ]

    if new_summary:
        system_sections.append(f"CONVERSATION SUMMARY SO FAR:\n{new_summary}")

    # Long-term memory profile
    memory_items = store.search(NAMESPACE) if store else []
    memory_text = format_memories(memory_items)
    if memory_text:
        system_sections.append(memory_text)
        logger.info("Long-term memory injected into ReAct agent")

    # RAG status
    rag_msg = _build_system_message()
    if rag_msg:
        system_sections.append(rag_msg["content"])
        logger.info("RAG system prompt injected into ReAct agent")

    unified_system_prompt = "\n\n".join(system_sections)

    # Recent sliding window of messages
    recent = _to_mistral_format(all_messages[-WINDOW_SIZE:] if len(all_messages) > WINDOW_SIZE else all_messages)
    messages = [{"role": "system", "content": unified_system_prompt}] + recent


    model_name = get_override("model_name", config["model"]["name"])
    temperature = get_override("temperature", config["model"]["temperature"])
    max_tokens = get_override("max_tokens", config["model"]["max_tokens"])
    logger.info(f"ReAct LLM call | model={model_name} temp={temperature} max_tokens={max_tokens}")

    response = client.chat.complete(
        model=model_name,
        messages=messages,
        tools=MISTRAL_TOOLS,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    msg = response.choices[0].message

    # Format tool calls into AIMessage if requested
    if msg.tool_calls:
        tool_calls = []
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}
            tool_calls.append({"name": tc.function.name, "args": args, "id": tc.id})

        logger.info(f"Agent requested tool calls: {[tc['name'] for tc in tool_calls]}")
        ai_message = AIMessage(content=msg.content or "", tool_calls=tool_calls)
    else:
        logger.info("Agent produced final answer (no tool calls)")
        ai_message = AIMessage(content=msg.content or "")

    return {
        "messages": [ai_message],
        "summary": new_summary,
        "last_summarized_count": new_last_summarized_count,
    }

