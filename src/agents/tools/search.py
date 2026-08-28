from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from src.utils.logger import get_logger
from src.utils.runtime_config import add_tool_call

logger = get_logger(__name__)

_search = DuckDuckGoSearchRun()


@tool
def web_search(query: str) -> str:
    """Search the web for current information using DuckDuckGo."""
    add_tool_call("web_search")
    logger.info(f"Web search: {query}")
    result = _search.run(query)
    logger.info("Web search completed")
    return result

