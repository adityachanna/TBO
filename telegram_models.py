from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, BigInteger
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
import uuid

Base = declarative_base()


class TelegramContact(Base):
    """Represents a unique Telegram user."""
    __tablename__ = "telegram_contacts"

    id = Column(Integer, primary_key=True, index=True)
    telegram_user_id = Column(BigInteger, unique=True, index=True, nullable=False)
    username = Column(String, nullable=True)
    first_name = Column(String, nullable=True)
    last_name = Column(String, nullable=True)
    phone = Column(String, nullable=True)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class TelegramChat(Base):
    """Represents a Telegram chat (private, group, channel) and links to platform chat."""
    __tablename__ = "telegram_chats"

    id = Column(Integer, primary_key=True, index=True)
    telegram_chat_id = Column(BigInteger, unique=True, index=True, nullable=False)
    chat_type = Column(String, default="private")
    telegram_user_id = Column(BigInteger, index=True, nullable=True)
    chat_id = Column(String, nullable=True) # Link to internal UUID chat
    is_blocked = Column(Boolean, default=False)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())


class TelegramMessage(Base):
    """Stores every individual message exchanged in Telegram."""
    __tablename__ = "telegram_messages"

    id = Column(Integer, primary_key=True, index=True)
    telegram_chat_id = Column(BigInteger, index=True, nullable=False)
    telegram_user_id = Column(BigInteger, index=True, nullable=True)
    telegram_message_id = Column(BigInteger, nullable=True, index=True)
    sender = Column(String, nullable=False, default="user") # user or bot
    sender_id = Column(BigInteger, nullable=True)
    message_type = Column(String, default="text")
    content = Column(Text, nullable=True)
    file_url = Column(Text, nullable=True)
    delivered = Column(Boolean, default=True)
    created_at = Column(DateTime, server_default=func.now())
