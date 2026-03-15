"""
telegram_promo.py
~~~~~~~~~~~~~~~~~
Build short Telegram travel promotion messages using OpenRouter.
"""
import os
import logging
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage

load_dotenv()

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.getenv("OPENROUTER_PROMO_MODEL", "xiaomi/mimo-v2-flash")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")


def _build_prompt(categories: dict, extra_prompt: str | None, now_ist: datetime) -> str:
    day_time = now_ist.strftime("%A, %I:%M %p IST")
    parts: list[str] = [
        "You are writing a short travel promotion message for a Telegram user.",
        "Write as if speaking directly to the user using 'for you' to make it feel personal and exclusive.",
        "Include the specific day of week or time of day (e.g. 'This Sunday morning') to feel timely and urgent.",
        "Mention a concrete destination, trip type, or experience tailored to their categories.",
        "Acknowledge their budget segment and travel style in a natural way.",
        "Keep it 1-2 sentences, plain text, no emojis, no markdown, no bullet lists.",
        f"Current time context: {day_time}.",
    ]

    if categories:
        parts.append("User categories:")
        for key, value in categories.items():
            if value:
                parts.append(f"- {key}: {value}")

    if extra_prompt and extra_prompt.strip():
        parts.append("Additional guidance from operator:")
        parts.append(extra_prompt.strip())

    parts.append("Example style: 'This Sunday morning, we've found an exclusive 4-day adventure trek in the mountains for you, with mid-range comfort that fits your budget.'")
    parts.append("Write a single message that feels like a special personalized offer discovered just for them.")
    return "\n".join(parts)


def build_travel_promo_message(
    categories: dict,
    extra_prompt: str | None = None,
    now_ist: datetime | None = None,
) -> str:
    """Generate a short travel promotion message using OpenRouter."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set in environment.")

    if now_ist is None:
        try:
            # Prefer tzdata/zoneinfo if available
            from zoneinfo import ZoneInfo  # type: ignore
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        except Exception:
            # Fallback to fixed offset for IST (UTC+5:30)
            now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))

    prompt = _build_prompt(categories, extra_prompt, now_ist)

    model = ChatOpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        model=OPENROUTER_MODEL,
        temperature=0.7,
    )

    result = model.invoke([HumanMessage(prompt)])
    content = getattr(result, "content", "")

    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(str(part.get("text", "")))
            else:
                text_parts.append(str(part))
        message = "\n".join(p for p in text_parts if p).strip()
    else:
        message = str(content).strip()

    if not message:
        raise RuntimeError("OpenRouter returned an empty message.")

    logger.info("Generated promo message (%s chars)", len(message))
    return message
