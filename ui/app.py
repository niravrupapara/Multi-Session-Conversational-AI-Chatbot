import streamlit as st
from streamlit_chat import message
from dotenv import load_dotenv
load_dotenv()


from src.db.schema import init_schema
from src.graph.builder import build_graph
from src.services.session_service import generate_session_id, update_session_title, generate_title
from src.utils.logger import get_logger
from src.utils.runtime_config import reset_tool_calls, get_tool_calls, format_tool_badges
from ui.components.sidebar import render_sidebar

logger = get_logger(__name__)

init_schema()

st.set_page_config(page_title="Chatbot", page_icon="🤖", layout="wide")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

if "session_id" not in st.session_state:
    st.session_state.session_id = generate_session_id()

render_sidebar()

st.title("Chatbot")

graph = st.session_state.graph
thread_config = {"configurable": {"thread_id": st.session_state.session_id}}

# Load and display all messages from persisted graph state
state = graph.get_state(thread_config)
messages = state.values.get("messages", []) if state.values else []

for i, msg in enumerate(messages):
    if msg.type == "human":
        message(msg.content, is_user=True, key=f"msg_{i}")
    elif msg.type == "ai" and msg.content:
        message(msg.content, is_user=False, key=f"msg_{i}")


if st.session_state.get("last_tools_used"):
    badges_text = " · ".join(st.session_state["last_tools_used"])
    st.caption(f"🔧 **Tools used:** {badges_text}")

user_input = st.chat_input("Type your message...")
if user_input:
    is_first_message = len(messages) == 0

    message(user_input, is_user=True, key="user_input_current")

    with st.spinner("Thinking..."):
        reset_tool_calls()
        graph.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=thread_config
        )
        raw_tools = get_tool_calls()
        formatted_badges = format_tool_badges(raw_tools)

        # Single-pass fast title generation on first message
        if is_first_message:
            logger.info(f"First message detected - generating fast title for session: {st.session_state.session_id}")
            title = generate_title(user_input)
            update_session_title(st.session_state.session_id, title)

    if formatted_badges:
        st.session_state["last_tools_used"] = formatted_badges
        logger.info(f"Formatted tools used this turn: {formatted_badges}")
    else:
        st.session_state.pop("last_tools_used", None)

    st.rerun()

