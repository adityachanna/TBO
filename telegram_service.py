"""
telegram_service.py
~~~~~~~~~~~~~~~~~~~~
Helpers for calling the Telegram Bot API.
"""
import os
import httpx
from dotenv import load_dotenv

load_dotenv()

TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
BASE_URL: str = f"https://api.telegram.org/bot{TOKEN}"


# ---------------------------------------------------------------------------
# Sending
# ---------------------------------------------------------------------------

def send_message(chat_id: str | int, text: str, parse_mode: str = "HTML") -> dict:
    """Send a plain text message."""
    url = f"{BASE_URL}/sendMessage"
    payload = {"chat_id": chat_id, "text": text, "parse_mode": parse_mode}
    r = httpx.post(url, json=payload, timeout=10)
    return r.json()


def send_photo(chat_id: str | int, photo_url: str, caption: str = "") -> dict:
    """Send a photo by URL."""
    url = f"{BASE_URL}/sendPhoto"
    payload = {"chat_id": chat_id, "photo": photo_url, "caption": caption}
    r = httpx.post(url, json=payload, timeout=10)
    return r.json()


def send_document(chat_id: str | int, document_url: str, caption: str = "") -> dict:
    """Send a document by URL."""
    url = f"{BASE_URL}/sendDocument"
    payload = {"chat_id": chat_id, "document": document_url, "caption": caption}
    r = httpx.post(url, json=payload, timeout=10)
    return r.json()


def send_chat_action(chat_id: str | int, action: str = "typing") -> dict:
    """Show a 'typing…' / 'sending photo…' indicator."""
    url = f"{BASE_URL}/sendChatAction"
    payload = {"chat_id": chat_id, "action": action}
    r = httpx.post(url, json=payload, timeout=10)
    return r.json()


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def get_file(file_id: str) -> dict:
    """Resolve a file_id to a file_path on Telegram's CDN."""
    url = f"{BASE_URL}/getFile"
    r = httpx.get(url, params={"file_id": file_id}, timeout=10)
    return r.json()


def get_file_url(file_id: str) -> str | None:
    """Return the public download URL for a Telegram file_id, or None on failure."""
    result = get_file(file_id)
    file_path = result.get("result", {}).get("file_path")
    if file_path:
        return f"https://api.telegram.org/file/bot{TOKEN}/{file_path}"
    return None


# ---------------------------------------------------------------------------
# Webhook management
# ---------------------------------------------------------------------------

def set_webhook(webhook_url: str) -> dict:
    """Register (or update) the webhook URL with Telegram."""
    url = f"{BASE_URL}/setWebhook"
    payload = {
        "url": webhook_url,
        "allowed_updates": [
            "message", "edited_message", "channel_post",
            "callback_query", "my_chat_member"
        ],
    }
    r = httpx.post(url, json=payload, timeout=10)
    return r.json()


def delete_webhook() -> dict:
    """Remove the current webhook (switches bot to polling mode)."""
    url = f"{BASE_URL}/deleteWebhook"
    r = httpx.post(url, timeout=10)
    return r.json()


def get_webhook_info() -> dict:
    """Return information about the current webhook."""
    url = f"{BASE_URL}/getWebhookInfo"
    r = httpx.get(url, timeout=10)
    return r.json()


def get_bot_info() -> dict:
    """Return basic information about the bot itself."""
    url = f"{BASE_URL}/getMe"
    r = httpx.get(url, timeout=10)
    return r.json()
