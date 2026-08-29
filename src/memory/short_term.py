from langchain_core.messages import BaseMessage
from src.utils.config_loader import load_config
from src.utils.llm_client import get_mistral_client
from src.utils.logger import get_logger
from src.utils.runtime_config import get_override

logger = get_logger(__name__)
config = load_config()
client = get_mistral_client()

# Industry-standard optimal sliding window (3 complete conversational turns)
WINDOW_SIZE = 6


def filter_conversational_messages(messages: list[BaseMessage]) -> list[tuple[str, str]]:
    """Extracts only human and assistant conversational text, ignoring raw tool JSON payloads."""
    clean_turns = []
    for m in messages:
        if m.type == "human" and m.content:
            clean_turns.append(("USER", str(m.content).strip()))
        elif m.type == "ai" and m.content and not getattr(m, "tool_calls", None):
            clean_turns.append(("ASSISTANT", str(m.content).strip()))
    return clean_turns


def should_summarize(
    total_message_count: int,
    threshold: int = 10,
    existing_summary: str = "",
    last_summarized_count: int = 0,
) -> bool:
    """Checks if unsummarized messages outside the sliding window have reached threshold."""
    unsummarized_count = (total_message_count - WINDOW_SIZE) - last_summarized_count

    if not existing_summary:
        should_run = total_message_count >= threshold
        if should_run:
            logger.info(f"📊 First summary triggered: {total_message_count} messages >= threshold ({threshold})")
        return should_run

    should_run = unsummarized_count >= threshold
    if should_run:
        logger.info(f"📊 Incremental summary triggered: {unsummarized_count} unsummarized messages >= threshold ({threshold})")
    return should_run


STRUCTURED_SUMMARY_PROMPT = """You are a concise conversation summarizer.
Update the conversation summary by incorporating the new messages below.

Rules:
- Keep the summary under 150 words.
- Retain key facts, user constraints, preferences, and important context.
- Ignore polite filler (greetings, 'thank you', etc.).

Previous Summary:
{existing_summary}

New Messages to Incorporate:
{new_messages_text}

Updated Summary:"""


def summarize_messages(new_messages: list[BaseMessage], existing_summary: str = "") -> str:
    """Generates a clean, fact-dense summary with low temperature and token limits."""
    clean_turns = filter_conversational_messages(new_messages)
    if not clean_turns:
        logger.info("No conversational turns to summarize.")
        return existing_summary

    formatted_text = "\n".join(f"{role}: {text}" for role, text in clean_turns)
    prior_summary = existing_summary.strip() if existing_summary else "None (New conversation)."

    prompt = STRUCTURED_SUMMARY_PROMPT.format(
        existing_summary=prior_summary,
        new_messages_text=formatted_text,
    )

    model_name = get_override("model_name", config.get("model", {}).get("name", "mistral-small-latest"))
    logger.info(f"💬 Generating LLM summary ({len(clean_turns)} turns) using {model_name}...")

    try:
        response = client.chat.complete(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # Strict factual consistency
            max_tokens=300,   # Token-budget capped
        )
        summary = response.choices[0].message.content.strip()
        logger.info(f"✅ Summary generated successfully ({len(summary)} chars)")
        return summary
    except Exception as e:
        logger.error(f"Failed to generate summary: {e}")
        return existing_summary

