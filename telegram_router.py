"""
telegram_router.py  –  Telegram Bot Backend Modularized
=================================
Routes
------
POST /telegram/webhook                      ← Telegram calls this for every update
GET  /webhook/info                          ← Check registered webhook status
POST /webhook/set?url=<url>                 ← Manually register webhook
DELETE /webhook/delete                      ← Remove webhook
POST /webhook/simulate                      ← Simulate a fake Telegram update (test)

GET  /bot/me                                ← Get bot info

GET  /chats                                 ← List all unique telegram_chats
GET  /chats/{id_or_username}               ← Get telegram_chat
GET  /chats/{id_or_username}/messages      ← Full message history
POST /chats/{id_or_username}/send          ← Send a message to a telegram_chat
DELETE /chats/{id_or_username}             ← Block / soft-delete a telegram_chat

GET  /messages                             ← All messages (paginated + filterable)
GET  /messages/{id}                        ← Single message by DB id

GET  /debug/status                         ← Full system status + all route list
POST /debug/seed                           ← Insert sample contacts & messages

GET  /health                               ← Health check
"""

import logging
import os
import base64
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from telegram_db import SessionLocal, engine
from telegram_models import Base, TelegramContact, TelegramChat, TelegramMessage
from telegram_service import (
    delete_webhook,
    get_bot_info,
    get_file_url,
    get_webhook_info,
    send_chat_action,
    send_document,
    send_message,
    set_webhook,
    upload_pdf_bytes,
)

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
WEBHOOK_BASE_URL   = os.getenv("WEBHOOK_BASE_URL", "")


router = APIRouter()


# ---------------------------------------------------------------------------
# DB dependency
# ---------------------------------------------------------------------------
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class SendMessageRequest(BaseModel):
    text: Optional[str] = None
    document_url: Optional[str] = None
    pdf_base64: Optional[str] = None
    filename: Optional[str] = None
    parse_mode: Optional[str] = "HTML"
    caption: Optional[str] = None


class SimulateRequest(BaseModel):
    """Fake a Telegram message for testing the webhook pipeline."""
    chat_id: int = 123456789
    user_id: int = 987654321
    first_name: str = "Test"
    last_name: str = "User"
    username: str = "testuser"
    text: str = "Hello bot!"
    message_type: str = "text"   # text | photo | voice | document | location


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_chat(db: Session, id_or_username: str) -> TelegramChat:
    """
    Look up a TelegramChat by:
      - numeric telegram_chat_id  e.g. "5550591823"
      - @username                 e.g. "@madhavkapoor" -> looks up via linked contact
    Raises HTTP 404 if not found.
    """
    handle = id_or_username.lstrip("@")   # strip leading @

    try:
        # Try numeric ID first
        numeric_id = int(handle)
        chat = db.query(TelegramChat).filter_by(telegram_chat_id=numeric_id).first()
        if chat:
            return chat
    except ValueError:
        pass

    # Try by username (case-insensitive) through contact joining
    chat = (
        db.query(TelegramChat)
        .join(TelegramContact, TelegramChat.telegram_user_id == TelegramContact.telegram_user_id)
        .filter(TelegramContact.username.ilike(handle))
        .first()
    )
    if chat:
        return chat

    raise HTTPException(
        status_code=404,
        detail=f"Chat not found for identifier '{id_or_username}'. "
               f"Use numeric chat ID or @username."
    )


def _upsert_user_and_chat(db: Session, chat_data: dict, user_data: dict) -> tuple[TelegramContact, TelegramChat]:
    """Create or update a TelegramContact and its corresponding TelegramChat."""
    
    # 1. Upsert Telegram Contact (User)
    user_id = user_data.get("id")
    contact = None
    if user_id:
        contact = db.query(TelegramContact).filter_by(telegram_user_id=user_id).first()
        if not contact:
            contact = TelegramContact(telegram_user_id=user_id)
            db.add(contact)
        
        contact.first_name = user_data.get("first_name") or contact.first_name
        contact.last_name  = user_data.get("last_name")  or contact.last_name
        contact.username   = user_data.get("username")   or contact.username
        db.commit()
        db.refresh(contact)

    # 2. Upsert Telegram Chat
    chat_id = chat_data.get("id")
    t_chat = db.query(TelegramChat).filter_by(telegram_chat_id=chat_id).first()
    if not t_chat:
        t_chat = TelegramChat(telegram_chat_id=chat_id)
        db.add(t_chat)

    t_chat.chat_type = chat_data.get("type", "private")
    t_chat.telegram_user_id = user_id if user_id else t_chat.telegram_user_id
    db.commit()
    db.refresh(t_chat)

    return contact, t_chat


def _save_message(
    db: Session,
    telegram_chat_id: int,
    telegram_user_id: Optional[int],
    sender: str,
    message_type: str,
    content: Optional[str],
    file_url: Optional[str] = None,
    telegram_message_id: Optional[int] = None,
) -> TelegramMessage:
    """Persist a message; skip duplicates by telegram_message_id."""
    if telegram_message_id:
        existing = (
            db.query(TelegramMessage)
            .filter_by(
                telegram_message_id=telegram_message_id,
                telegram_chat_id=telegram_chat_id,
            )
            .first()
        )
        if existing:
            return existing

    msg = TelegramMessage(
        telegram_chat_id=telegram_chat_id,
        telegram_user_id=telegram_user_id,
        sender=sender,
        message_type=message_type,
        content=content,
        file_url=file_url,
        telegram_message_id=telegram_message_id,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def _extract_media(message: dict) -> tuple:
    """Return (message_type, file_id | None) from a Telegram message dict."""
    if "photo"    in message: return "photo",    message["photo"][-1]["file_id"]
    if "voice"    in message: return "voice",    message["voice"]["file_id"]
    if "audio"    in message: return "audio",    message["audio"]["file_id"]
    if "video"    in message: return "video",    message["video"]["file_id"]
    if "document" in message: return "document", message["document"]["file_id"]
    if "sticker"  in message: return "sticker",  message["sticker"]["file_id"]
    if "location" in message: return "location", None
    if "contact"  in message: return "contact",  None
    if "text"     in message: return "text",     None
    return "unknown", None


def _process_message(db: Session, message: dict) -> dict:
    """
    Core pipeline: parse a Telegram message dict, save it, send a reply.
    """
    chat_data    = message.get("chat", {})
    user_data    = message.get("from", {})
    chat_id      = chat_data.get("id")
    msg_id       = message.get("message_id")
    user_id      = user_data.get("id")

    if not chat_id:
        return {"status": "ignored", "reason": "no chat.id"}

    # Upsert contact and chat
    contact, t_chat = _upsert_user_and_chat(db, chat_data, user_data)

    # Media / type detection
    msg_type, file_id = _extract_media(message)
    file_url: Optional[str] = None
    if file_id:
        try:
            file_url = get_file_url(file_id)
        except Exception as e:
            logger.warning("Could not resolve file_id %s: %s", file_id, e)

    text = message.get("text") or message.get("caption") or ""

    # ── /start ──────────────────────────────────────────────────────────────
    if text.strip().lower().startswith("/start"):
        reply = "👋 Hello! I'm your TBO assistant. How can I help you today?"
        send_chat_action(chat_id)
        send_result = send_message(chat_id, reply)
        _save_message(db, chat_id, user_id, "user", "text", text, telegram_message_id=msg_id)
        _save_message(db, chat_id, None, "bot",  "text", reply)
        return {
            "status":      "ok",
            "action":      "replied_to_start",
            "chat":        {"chat_id": chat_id, "type": t_chat.chat_type},
            "user":        {"user_id": user_id, "username": contact.username if contact else None},
            "user_text":   text,
            "bot_reply":   reply,
            "tg_response": send_result,
        }

    # ── Save incoming ────────────────────────────────────────────────────────
    saved_in = _save_message(
        db, chat_id, user_id, "user", msg_type,
        content=text or f"[{msg_type}]",
        file_url=file_url,
        telegram_message_id=msg_id,
    )

    # ── Auto-reply by type ───────────────────────────────────────────────────
    reply       = None
    send_result = None

    if msg_type == "text" and text:
        send_chat_action(chat_id)
        reply = f"✅ Got your message: <b>{text}</b>\n\nWe'll get back to you shortly."
        send_result = send_message(chat_id, reply)
        if send_result.get("ok"):
            _save_message(db, chat_id, None, "bot", "text", reply)

    elif msg_type == "photo":
        reply = "📷 Thanks for the photo! We've received it."
        send_result = send_message(chat_id, reply)
        _save_message(db, chat_id, None, "bot", "text", reply)

    elif msg_type in ("voice", "audio"):
        reply = "🎤 Got your voice/audio message!"
        send_result = send_message(chat_id, reply)
        _save_message(db, chat_id, None, "bot", "text", reply)

    elif msg_type == "document":
        reply = "📄 Document received, thank you!"
        send_result = send_message(chat_id, reply)
        _save_message(db, chat_id, None, "bot", "text", reply)

    elif msg_type == "location":
        loc   = message.get("location", {})
        reply = f"📍 Location received: lat={loc.get('latitude')}, lng={loc.get('longitude')}"
        send_result = send_message(chat_id, reply)

    elif msg_type == "contact":
        c_data = message.get("contact", {})
        reply  = f"📞 Contact received: {c_data.get('first_name')} — {c_data.get('phone_number')}"
        send_result = send_message(chat_id, reply)

    return {
        "status":          "ok",
        "action":          f"processed_{msg_type}",
        "chat": {
            "chat_id":    chat_id,
            "chat_type":  t_chat.chat_type,
        },
        "user": {
            "user_id": user_id,
            "username": contact.username if contact else None,
        },
        "received": {
            "message_type": msg_type,
            "content":      text or f"[{msg_type}]",
            "file_url":     file_url,
            "saved_msg_id": saved_in.id,
        },
        "bot_reply":   reply,
        "tg_response": send_result,
    }


# ---------------------------------------------------------------------------
# ═══════════════════════  WEBHOOK  ════════════════════════════════════════
# ---------------------------------------------------------------------------

@router.post("/telegram/webhook", tags=["Webhook"])
async def telegram_webhook(req: Request, db: Session = Depends(get_db)):
    """
    Main entry point called by Telegram for every update.
    """
    try:
        body = await req.body()
        if not body:
            return {"status": "ignored", "reason": "empty body"}
        data = await req.json()
    except Exception as e:
        logger.error("Webhook bad request: %s", e)
        return JSONResponse({"status": "bad_request", "detail": str(e)}, status_code=400)

    logger.info("📨 Webhook update: %s", str(data)[:300])

    message = data.get("message") or data.get("edited_message")
    if not message:
        return {"status": "ignored", "reason": "no message in update"}

    return _process_message(db, message)


# ---------------------------------------------------------------------------
# ═══════════════════════  WEBHOOK SIMULATE  ════════════════════════════════
# ---------------------------------------------------------------------------

@router.post("/webhook/simulate", tags=["Webhook"])
def webhook_simulate(body: SimulateRequest, db: Session = Depends(get_db)):
    """
    Simulate a fake Telegram message going through the FULL webhook pipeline.
    """
    fake_message = {
        "message_id": 9999,
        "from": {
            "id":            body.user_id,
            "is_bot":        False,
            "first_name":    body.first_name,
            "last_name":     body.last_name,
            "username":      body.username,
            "language_code": "en",
        },
        "chat": {
            "id":         body.chat_id,
            "first_name": body.first_name,
            "last_name":  body.last_name,
            "username":   body.username,
            "type":       "private",
        },
        "date": int(datetime.utcnow().timestamp()),
        "text": body.text if body.message_type == "text" else None,
    }

    if body.message_type == "photo":
        fake_message["photo"] = [{"file_id": "FAKE_FILE_ID", "file_size": 1024}]
        fake_message.pop("text", None)
    elif body.message_type == "voice":
        fake_message["voice"] = {"file_id": "FAKE_VOICE_ID", "duration": 5}
        fake_message.pop("text", None)
    elif body.message_type == "document":
        fake_message["document"] = {"file_id": "FAKE_DOC_ID", "file_name": "test.pdf"}
        fake_message.pop("text", None)
    elif body.message_type == "location":
        fake_message["location"] = {"latitude": 28.6139, "longitude": 77.2090}
        fake_message.pop("text", None)

    result = _process_message(db, fake_message)

    return {
        "simulated": True,
        "input":     body.model_dump(),
        "fake_telegram_update": {
            "update_id": 0,
            "message":   fake_message,
        },
        "pipeline_result": result,
    }


# ---------------------------------------------------------------------------
# ═══════════════════════  WEBHOOK MANAGEMENT  ══════════════════════════════
# ---------------------------------------------------------------------------

@router.get("/webhook/info", tags=["Webhook"])
def webhook_info():
    """Return the currently registered webhook info from Telegram."""
    return get_webhook_info()


@router.post("/webhook/set", tags=["Webhook"])
def webhook_set(
    url: str = Query(..., description="Full HTTPS webhook URL, e.g. https://xyz.ngrok.io/telegram/webhook")
):
    """Register a new webhook URL with Telegram."""
    return set_webhook(url)


@router.delete("/webhook/delete", tags=["Webhook"])
def webhook_delete():
    """Remove the current webhook from Telegram."""
    return delete_webhook()


# ---------------------------------------------------------------------------
# ═══════════════════════  BOT INFO  ════════════════════════════════════════
# ---------------------------------------------------------------------------

@router.get("/bot/me", tags=["Bot"])
def bot_me():
    """Return basic information about this bot."""
    return get_bot_info()


# ---------------------------------------------------------------------------
# ═══════════════════════  CHATS  ═══════════════════════════════════════════
# ---------------------------------------------------------------------------

@router.get("/chats", tags=["Chats"])
def list_chats(
    skip:  int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    """
    List all telegram chats.
    """
    chats = (
        db.query(TelegramChat, TelegramContact)
        .outerjoin(TelegramContact, TelegramChat.telegram_user_id == TelegramContact.telegram_user_id)
        .filter(TelegramChat.is_blocked == False)
        .order_by(TelegramChat.updated_at.desc())
        .offset(skip).limit(limit).all()
    )
    return [
        {
            "id":               chat.id,
            "telegram_chat_id": chat.telegram_chat_id,
            "chat_type":        chat.chat_type,
            "telegram_user_id": chat.telegram_user_id,
            "username":         f"@{contact.username}" if contact and contact.username else None,
            "first_name":       contact.first_name if contact else None,
            "last_name":        contact.last_name if contact else None,
            "created_at":       chat.created_at,
            "updated_at":       chat.updated_at,
        }
        for chat, contact in chats
    ]


@router.get("/chats/{id_or_username}", tags=["Chats"])
def get_chat(id_or_username: str, db: Session = Depends(get_db)):
    chat = _resolve_chat(db, id_or_username)
    contact = db.query(TelegramContact).filter_by(telegram_user_id=chat.telegram_user_id).first()
    return {
        "id":               chat.id,
        "telegram_chat_id": chat.telegram_chat_id,
        "telegram_user_id": chat.telegram_user_id,
        "username":         f"@{contact.username}" if contact and contact.username else None,
        "first_name":       contact.first_name if contact else None,
        "last_name":        contact.last_name if contact else None,
        "phone":            contact.phone if contact else None,
        "chat_type":        chat.chat_type,
        "is_blocked":       chat.is_blocked,
        "created_at":       chat.created_at,
        "updated_at":       chat.updated_at,
    }


@router.get("/chats/{id_or_username}/messages", tags=["Chats"])
def get_chat_messages(
    id_or_username: str,
    skip:  int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
):
    chat = _resolve_chat(db, id_or_username)
    messages = (
        db.query(TelegramMessage)
        .filter_by(telegram_chat_id=chat.telegram_chat_id)
        .order_by(TelegramMessage.created_at.asc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return {
        "chat_info": {
            "telegram_chat_id": chat.telegram_chat_id,
            "type":             chat.chat_type,
        },
        "total":    len(messages),
        "messages": [
            {
                "id":                  m.id,
                "sender":              m.sender,
                "telegram_user_id":    m.telegram_user_id,
                "message_type":        m.message_type,
                "content":             m.content,
                "file_url":            m.file_url,
                "telegram_message_id": m.telegram_message_id,
                "created_at":          m.created_at,
            }
            for m in messages
        ],
    }


@router.post("/chats/{id_or_username}/send", tags=["Chats"])
def send_to_chat(
    id_or_username: str,
    body: SendMessageRequest,
    db: Session  = Depends(get_db),
):
    chat = _resolve_chat(db, id_or_username)
    if chat.is_blocked:
        raise HTTPException(status_code=403, detail="This chat is blocked")

    document_url = body.document_url
    if body.pdf_base64:
        try:
            pdf_bytes = base64.b64decode(body.pdf_base64, validate=True)
            document_url = upload_pdf_bytes(pdf_bytes, filename=body.filename)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid or upload-failed pdf_base64: {e}")

    if document_url:
        result = send_document(chat.telegram_chat_id, document_url, caption=body.caption or "")
        if not result.get("ok"):
            raise HTTPException(status_code=502, detail=f"Telegram API error: {result}")
        msg = _save_message(db, chat.telegram_chat_id, None, "bot", "document", body.caption or "[document]", file_url=document_url)
        return {
            "status":           "sent",
            "to_chat_id":       chat.telegram_chat_id,
            "message_type":     "document",
            "document_url":     document_url,
            "telegram_response": result,
            "saved_message_id": msg.id,
        }
    
    # Send text message
    elif body.text:
        result = send_message(chat.telegram_chat_id, body.text, parse_mode=body.parse_mode or "HTML")
        if not result.get("ok"):
            raise HTTPException(status_code=502, detail=f"Telegram API error: {result}")
        msg = _save_message(db, chat.telegram_chat_id, None, "bot", "text", body.text)
        return {
            "status":           "sent",
            "to_chat_id":       chat.telegram_chat_id,
            "message_type":     "text",
            "telegram_response": result,
            "saved_message_id": msg.id,
        }
    
    else:
        raise HTTPException(status_code=400, detail="Provide one of: 'text', 'document_url', or 'pdf_base64'")


@router.delete("/chats/{id_or_username}", tags=["Chats"])
def block_chat(id_or_username: str, db: Session = Depends(get_db)):
    chat = _resolve_chat(db, id_or_username)
    chat.is_blocked = True
    db.commit()
    return {
        "status":           "blocked",
        "telegram_chat_id": chat.telegram_chat_id,
    }


# ---------------------------------------------------------------------------
# ═══════════════════════  MESSAGES  ════════════════════════════════════════
# ---------------------------------------------------------------------------

@router.get("/messages", tags=["Messages"])
def list_messages(
    skip:         int            = 0,
    limit:        int            = 100,
    sender:       Optional[str]  = Query(None, description="Filter: 'user' or 'bot'"),
    message_type: Optional[str]  = Query(None, description="Filter: text, photo, voice, document…"),
    db: Session = Depends(get_db),
):
    q = db.query(TelegramMessage)
    if sender:
        q = q.filter(TelegramMessage.sender == sender)
    if message_type:
        q = q.filter(TelegramMessage.message_type == message_type)
    msgs = q.order_by(TelegramMessage.created_at.desc()).offset(skip).limit(limit).all()
    return [
        {
            "id":                  m.id,
            "telegram_chat_id":    m.telegram_chat_id,
            "telegram_user_id":    m.telegram_user_id,
            "sender":              m.sender,
            "message_type":        m.message_type,
            "content":             m.content,
            "file_url":            m.file_url,
            "telegram_message_id": m.telegram_message_id,
            "created_at":          m.created_at,
        }
        for m in msgs
    ]


@router.get("/messages/{message_id}", tags=["Messages"])
def get_message(message_id: int, db: Session = Depends(get_db)):
    msg = db.query(TelegramMessage).filter(TelegramMessage.id == message_id).first()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    return msg


# ---------------------------------------------------------------------------
# ═══════════════════════  DEBUG  ═══════════════════════════════════════════
# ---------------------------------------------------------------------------

@router.get("/debug/status", tags=["Debug"])
def debug_status(db: Session = Depends(get_db)):
    try:
        wh_info = get_webhook_info()
    except Exception:
        wh_info = {}

    contact_count  = db.query(TelegramContact).count()
    chat_count     = db.query(TelegramChat).count()
    message_count  = db.query(TelegramMessage).count()
    bot_msgs       = db.query(TelegramMessage).filter_by(sender="bot").count()
    user_msgs      = db.query(TelegramMessage).filter_by(sender="user").count()

    routes = [
        {"method": r.methods, "path": r.path}
        for r in router.routes
        if hasattr(r, "methods")
    ]

    return {
        "server":   "✅ Online",
        "token":    "✅ Configured" if TELEGRAM_BOT_TOKEN else "❌ Missing TELEGRAM_BOT_TOKEN",
        "webhook": {
            "url":             wh_info.get("result", {}).get("url", "not set"),
            "pending_updates": wh_info.get("result", {}).get("pending_update_count", 0),
            "last_error":      wh_info.get("result", {}).get("last_error_message", None),
        },
        "database": {
            "total_users":    contact_count,
            "total_chats":    chat_count,
            "total_messages": message_count,
            "bot_messages":   bot_msgs,
        },
        "routes": routes,
    }


@router.post("/debug/seed", tags=["Debug"])
def debug_seed(db: Session = Depends(get_db)):
    samples = [
        {
            "telegram_user_id": 1111111111,
            "first_name": "Alice",
            "last_name": "Smith",
            "username": "alicesmith",
            "chats": [
                {
                    "telegram_chat_id": 11001,
                    "chat_type": "private",
                    "messages": [
                        ("user", "text", "Hey, I need help with my booking!"),
                        ("bot",  "text", "✅ Got your message: <b>Hey, I need help with my booking!</b>\n\nWe'll get back to you shortly."),
                        ("user", "text", "Can you check my reservation for TBO123?"),
                        ("bot",  "text", "✅ Got your message: <b>Can you check my reservation for TBO123?</b>\n\nWe'll get back to you shortly."),
                    ],
                }
            ]
        },
        {
            "telegram_user_id": 2222222222,
            "first_name": "Bob",
            "last_name": "Jones",
            "username": "bobjones",
            "chats": [
                {
                    "telegram_chat_id": 22002,
                    "chat_type": "private",
                    "messages": [
                        ("user", "text", "/start"),
                        ("bot",  "text", "👋 Hello! I'm your TBO assistant. How can I help you today?"),
                        ("user", "photo", "[photo]"),
                        ("bot",  "text", "📷 Thanks for the photo! We've received it."),
                    ],
                }
            ]
        },
    ]

    created_contacts = []
    created_messages = 0

    for s in samples:
        contact = db.query(TelegramContact).filter_by(telegram_user_id=s["telegram_user_id"]).first()
        if not contact:
            contact = TelegramContact(
                telegram_user_id=s["telegram_user_id"],
                first_name=s["first_name"],
                last_name=s.get("last_name"),
                username=s["username"],
            )
            db.add(contact)
            db.commit()
            db.refresh(contact)
            created_contacts.append(s["username"])

        for chat in s["chats"]:
            t_chat = db.query(TelegramChat).filter_by(telegram_chat_id=chat["telegram_chat_id"]).first()
            if not t_chat:
                t_chat = TelegramChat(
                    telegram_chat_id=chat["telegram_chat_id"],
                    chat_type=chat["chat_type"],
                    telegram_user_id=s["telegram_user_id"],
                )
                db.add(t_chat)
                db.commit()
            
            # messages
            existing = db.query(TelegramMessage).filter_by(telegram_chat_id=chat["telegram_chat_id"]).count()
            if existing == 0:
                for sender, mtype, content in chat["messages"]:
                    msg = TelegramMessage(
                        telegram_chat_id=chat["telegram_chat_id"],
                        telegram_user_id=s["telegram_user_id"] if sender == "user" else None,
                        sender=sender,
                        message_type=mtype,
                        content=content,
                    )
                    db.add(msg)
                    created_messages += 1
                db.commit()

    return {
        "status":           "seeded",
        "contacts_created": created_contacts,
        "messages_added":   created_messages,
    }


# ---------------------------------------------------------------------------
# ═══════════════════════  HEALTH  ══════════════════════════════════════════
# ---------------------------------------------------------------------------

@router.get("/health", tags=["Health"])
def health():
    return {
        "status":            "ok",
        "token_configured":  bool(TELEGRAM_BOT_TOKEN),
        "webhook_base_url":  WEBHOOK_BASE_URL or "not set",
    }