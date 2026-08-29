from src.utils.logger import get_logger

logger = get_logger(__name__)

_overrides: dict = {}
_tool_calls: list = []


TOOL_DISPLAY_NAMES = {
    "web_search": "🌐 Web Search",
    "calculator": "🧮 Calculator",
    "get_stock_price": "📈 Stock Lookup",
    "rag_search": "📄 Document Search",
}


def set_override(key: str, value) -> None:
    _overrides[key] = value
    logger.info(f"Runtime override set: {key} = {value}")


def get_override(key: str, default=None):
    return _overrides.get(key, default)


def get_all() -> dict:
    return dict(_overrides)


def add_tool_call(tool_name: str) -> None:
    _tool_calls.append(tool_name)
    logger.info(f"Tool call recorded: {tool_name}")


def get_tool_calls() -> list:
    return list(_tool_calls)


def reset_tool_calls() -> None:
    _tool_calls.clear()
    logger.info("Tool call history reset")


def format_tool_badges(tool_names: list[str]) -> list[str]:
    """Converts a raw list of tool names into clean, deduplicated, count-aware badges."""
    if not tool_names:
        return []

    # Count occurrences while preserving discovery order
    counts: dict[str, int] = {}
    for name in tool_names:
        counts[name] = counts.get(name, 0) + 1

    badges = []
    for name, count in counts.items():
        label = TOOL_DISPLAY_NAMES.get(name, f"🔧 {name}")
        if count > 1:
            badges.append(f"{label} ({count}x)")
        else:
            badges.append(label)

    return badges

