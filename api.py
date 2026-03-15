from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from pydantic import BaseModel
import boto3
import os
import uuid
import logging
from dotenv import load_dotenv
from botocore.exceptions import NoCredentialsError, ClientError
from pathlib import Path
from analyser import process_chat_uploads, analyze_youtube, PROMPTS
from app import (
    cancel_trip,
    disrupt_random_booking,
    get_booking_pricing,
    get_cancellation_details,
    initialize_cancellation_schema,
    process_refund,
    seed_booking_pricing,
    sync_booking_status,
)
from db import (
    get_structured_context,
    get_all_uploads,
    get_chat_structured_requirement,
    get_db_health,
    get_public_schema_snapshot,
    get_user_by_id,
    get_user_by_phone,
    get_chat_by_id,
    create_chat,
    insert_chat_upload,
    get_users_by_telegram_ids,
    # organizations
    create_organization,
    get_organization_by_id,
    get_brand_guidelines,
    update_brand_guidelines,
    # agents
    create_agent,
    get_agent_by_id,
    get_agents_by_org,
)
from agent import run_persistent_chat
from update_persona import generate_persona_markdown
from telegram_service import send_message
from telegram_promo import build_travel_promo_message

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load .env from the directory where this script is located
env_path = Path(__file__).parent / ".env"
loaded = load_dotenv(dotenv_path=env_path, verbose=True)
logger.info(f".env path: {env_path}")
logger.info(f".env exists: {env_path.exists()}")
logger.info(f"load_dotenv() result: {loaded}")

from contextlib import asynccontextmanager
from telegram_models import Base
from telegram_db import engine
from telegram_router import router as telegram_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create DB tables on startup."""
    Base.metadata.create_all(bind=engine)
    logger.info("✅ Telegram Database tables created in Neon DB.")
    yield

app = FastAPI(lifespan=lifespan)
app.include_router(telegram_router)
# Create S3-compatible client. If access keys are not provided in env vars,
# boto3 will use its normal credential resolution chain (env, shared creds, IAM).
logger.info("Initializing S3 client...")
s3 = boto3.client(
    "s3",
    endpoint_url=os.getenv("S3_API"),
    aws_access_key_id=os.getenv("CLOUDFARE_ACCESS"),
    aws_secret_access_key=os.getenv("CLOUDFARE_SECRET_ACCESS"),
    region_name=os.getenv("S3_REGION", "")
)
logger.info("S3 client initialized successfully")

BUCKET = os.getenv("BUCKET_NAME")
PUBLIC_URL = os.getenv("PUBLIC_URL")
logger.info(f"S3 Bucket: {BUCKET}, Public URL configured: {PUBLIC_URL is not None}")


def _refresh_persona_background(user_id: str, chat_id: str) -> None:
    """Generate and persist user persona markdown without blocking chat response."""
    try:
        result = generate_persona_markdown(user_id=user_id, chat_id=chat_id)
        logger.info(
            "Persona updated in background for user_id=%s chat_id=%s uploads_used=%s",
            user_id,
            chat_id,
            result.get("uploads_used", 0),
        )
    except Exception as exc:
        logger.error(
            "Background persona update failed for user_id=%s chat_id=%s: %s",
            user_id,
            chat_id,
            exc,
            exc_info=True,
        )


# ── Chat creation ────────────────────────────────────────────────────────────

class CreateChatRequest(BaseModel):
    """Supply exactly one of user_id (UUID) or phone_number."""
    user_id: str | None = None
    phone_number: str | None = None


@app.post("/chats", status_code=201)
def create_chat_route(body: CreateChatRequest):
    """
    Create a new chat session.

    Pass **either** `user_id` (UUID) **or** `phone_number` — the user is
    looked up in `public.users`, then a fresh row is inserted into
    `public.chats` with status `chat_started`.

    Returns the new chat's `chat_id`, `user_id`, `status`, and timestamps.
    """
    logger.debug(f"POST /chats - user_id: {body.user_id}, phone_number: {body.phone_number}")
    
    if not body.user_id and not body.phone_number:
        logger.warning("create_chat_route: Neither user_id nor phone_number provided")
        raise HTTPException(
            status_code=422,
            detail="Provide either 'user_id' or 'phone_number'.",
        )

    if body.user_id and body.phone_number:
        logger.warning("create_chat_route: Both user_id and phone_number provided")
        raise HTTPException(
            status_code=422,
            detail="Provide only one of 'user_id' or 'phone_number', not both.",
        )

    try:
        if body.user_id:
            logger.info(f"Looking up user by user_id: {body.user_id}")
            user = get_user_by_id(body.user_id)
            if not user:
                logger.warning(f"No user found with user_id: {body.user_id}")
                raise HTTPException(
                    status_code=404,
                    detail=f"No user found with user_id '{body.user_id}'.",
                )
        else:
            logger.info(f"Looking up user by phone_number: {body.phone_number}")
            user = get_user_by_phone(body.phone_number)  # type: ignore[arg-type]
            if not user:
                logger.warning(f"No user found with phone_number: {body.phone_number}")
                raise HTTPException(
                    status_code=404,
                    detail=f"No user found with phone_number '{body.phone_number}'.",
                )

        logger.info(f"Creating chat for user_id: {user['user_id']}")
        chat = create_chat(user["user_id"])
        logger.info(f"Chat created successfully - chat_id: {chat['chat_id']}")
    except HTTPException:
        raise
    except RuntimeError as exc:
        logger.error(f"RuntimeError creating chat: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"Database error creating chat: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Database error: {exc}")

    return {
        "chat_id":    str(chat["chat_id"]),
        "user_id":    str(chat["user_id"]),
        "status":     chat["status"],
        "created_at": chat["created_at"].isoformat() if chat["created_at"] else None,
        "updated_at": chat["updated_at"].isoformat() if chat["updated_at"] else None,
    }


# ── S3 upload URL ─────────────────────────────────────────────────────────────

class UploadRequest(BaseModel):
    chat_id: str          # which chat this file belongs to
    filename: str
    contentType: str      # MIME type, e.g. "application/pdf", "image/jpeg"


@app.post("/generate-upload-url", status_code=201)
def generate_upload_url(req: UploadRequest):
    """
    Generate a presigned PUT URL for uploading a file to object storage,
    then immediately register the file in `chat_uploads` with
    extraction_status = 'pending' so it can be picked up by /process-uploads.

    Returns:
        uploadUrl  – PUT this URL directly from the client (expires in 60 s)
        fileUrl    – permanent public URL stored in the DB
        upload_id  – UUID of the new chat_uploads row
    """
    logger.debug(f"POST /generate-upload-url - chat_id: {req.chat_id}, filename: {req.filename}, contentType: {req.contentType}")
    
    if not BUCKET or not PUBLIC_URL:
        logger.error("Bucket or PUBLIC_URL not configured")
        raise HTTPException(
            status_code=500,
            detail=(
                "Bucket or PUBLIC_URL not configured. Set BUCKET_NAME and PUBLIC_URL "
                "environment variables before calling this endpoint."
            ),
        )

    chat = get_chat_by_id(req.chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail=f"No chat found with chat_id '{req.chat_id}'.")

    unique_filename = f"{uuid.uuid4()}-{req.filename}"
    logger.info(f"Generated unique filename: {unique_filename}")

    try:
        logger.debug(f"Generating presigned URL for {unique_filename}")
        presigned_url = s3.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": BUCKET,
                "Key": unique_filename,
                "ContentType": req.contentType,
            },
            ExpiresIn=60,
        )
        logger.info(f"Presigned URL generated successfully")
    except NoCredentialsError:
        logger.error("Unable to locate S3 credentials")
        raise HTTPException(
            status_code=500,
            detail=(
                "Unable to locate credentials for S3/Cloudflare R2. "
                "Provide CLOUDFARE_ACCESS / CLOUDFARE_SECRET_ACCESS in your .env."
            ),
        )
    except ClientError as e:
        logger.error(f"S3 client error: {e}")
        raise HTTPException(status_code=500, detail=f"S3 client error: {e}")

    file_url = f"{PUBLIC_URL}/{unique_filename}"

    # Register in chat_uploads so /process-uploads can find it
    try:
        logger.info(f"Registering upload in database - chat_id: {req.chat_id}, file_url: {file_url}")
        upload_row = insert_chat_upload(
            chat_id=req.chat_id,
            file_url=file_url,
            file_type=req.contentType,
        )
        logger.info(f"Upload registered - upload_id: {upload_row['upload_id']}")
    except RuntimeError as exc:
        logger.error(f"RuntimeError registering upload: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"DB error registering upload: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB error registering upload: {exc}")

    return {
        "uploadUrl":         presigned_url,
        "fileUrl":           file_url,
        "upload_id":         str(upload_row["upload_id"]),
        "chat_id":           str(upload_row["chat_id"]),
        "extraction_status": upload_row["extraction_status"],
    }


# ─── Direct file upload ────────────────────────────────────────────────────

@app.post("/upload-file/{chat_id}", status_code=201)
async def upload_file_direct(chat_id: str, file: UploadFile = File(...)):
    """
    Upload a file directly to object storage, register it in chat_uploads,
    and immediately trigger extraction via the analyser pipeline.

    The response is returned only after extraction completes (synchronous).

    Args:
        chat_id: UUID of the chat this file belongs to
        file:    multipart file upload

    Returns:
        upload_id, fileUrl, status="extraction_complete", extraction results
    """
    logger.debug(f"POST /upload-file/{chat_id} - filename: {file.filename}, content_type: {file.content_type}")

    if not BUCKET or not PUBLIC_URL:
        logger.error("Bucket or PUBLIC_URL not configured for direct upload")
        raise HTTPException(
            status_code=500,
            detail="Bucket or PUBLIC_URL not configured.",
        )

    chat = get_chat_by_id(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail=f"No chat found with chat_id '{chat_id}'.")

    if not file.filename:
        logger.warning("Direct upload: File has no name")
        raise HTTPException(status_code=422, detail="File has no name.")

    if not file.content_type:
        logger.warning("Direct upload: File has no content type")
        raise HTTPException(status_code=422, detail="File has no content type.")

    unique_filename = f"{uuid.uuid4()}-{file.filename}"
    logger.info(f"Starting direct file upload - chat_id: {chat_id}, unique_filename: {unique_filename}")

    try:
        logger.debug(f"Reading file bytes for {file.filename}")
        file_bytes = await file.read()
        logger.info(f"File read successfully - size: {len(file_bytes)} bytes")

        logger.debug(f"Uploading to S3 - Bucket: {BUCKET}, Key: {unique_filename}")
        s3.put_object(
            Bucket=BUCKET,
            Key=unique_filename,
            Body=file_bytes,
            ContentType=file.content_type,
        )
        logger.info("File uploaded to S3 successfully")

        file_url = f"{PUBLIC_URL}/{unique_filename}"

        logger.info(f"Registering uploaded file in database - chat_id: {chat_id}")
        upload_row = insert_chat_upload(
            chat_id=chat_id,
            file_url=file_url,
            file_type=file.content_type,
        )
        upload_id = str(upload_row["upload_id"])
        logger.info(f"Upload registered - upload_id: {upload_id}")

    except ClientError as e:
        logger.error(f"S3 error during direct upload: {e}")
        raise HTTPException(status_code=500, detail=f"S3 error: {e}")
    except RuntimeError as exc:
        logger.error(f"RuntimeError during direct upload: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"Upload error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload error: {exc}")

    # ── Auto-trigger extraction pipeline immediately after upload ────────────
    try:
        logger.info(f"Auto-triggering extraction for upload_id: {upload_id}")
        extraction_results = process_chat_uploads(chat_id)
        logger.info(f"Extraction complete - {len(extraction_results)} file(s) processed")
    except Exception as exc:
        logger.error(f"Extraction error after upload: {exc}", exc_info=True)
        # Upload succeeded; extraction failure is non-fatal here — return partial info
        return {
            "upload_id":         upload_id,
            "chat_id":           str(upload_row["chat_id"]),
            "fileUrl":           file_url,
            "file_type":         file.content_type,
            "status":            "upload_complete_extraction_failed",
            "extraction_error":  str(exc),
            "uploaded_at":       upload_row["uploaded_at"].isoformat() if upload_row["uploaded_at"] else None,
        }

    # Find this upload's result in the returned list
    this_result = next(
        (r for r in extraction_results if str(r["upload_id"]) == upload_id),
        None,
    )

    return {
        "upload_id":          upload_id,
        "chat_id":            str(upload_row["chat_id"]),
        "fileUrl":            file_url,
        "file_type":          file.content_type,
        "status":             "extraction_complete",
        "extraction_result":  this_result["result"] if this_result else None,
        "uploaded_at":        upload_row["uploaded_at"].isoformat() if upload_row["uploaded_at"] else None,
    }


# ─── YouTube URL upload ───────────────────────────────────────────────────

class YouTubeUploadRequest(BaseModel):
    youtube_url: str   # Full YouTube URL, e.g. "https://www.youtube.com/watch?v=..."


@app.post("/upload-youtube/{chat_id}", status_code=201)
def upload_youtube(chat_id: str, body: YouTubeUploadRequest):
    """
    Register a YouTube URL for a chat and immediately extract travel information
    from the video using Gemini (gemini-3-flash-preview via FileData).

    Flow:
      1. Validate chat_id and YouTube URL.
      2. Insert a row into chat_uploads with file_type='video/youtube' and
         the YouTube URL as file_url.
      3. Immediately run the analyser pipeline (synchronous) — no separate
         /process-uploads call required.
      4. Return status="extraction_complete" along with the extracted data.

    Args:
        chat_id           : UUID of the chat this video belongs to.
        body.youtube_url  : Full YouTube URL.

    Returns:
        upload_id, youtube_url, status, extraction_result
    """
    logger.info(f"POST /upload-youtube/{chat_id} - url: {body.youtube_url}")

    # Basic URL validation
    yt_url = body.youtube_url.strip()
    if not yt_url.startswith(("https://www.youtube.com/", "https://youtu.be/", "http://www.youtube.com/", "http://youtu.be/", "https://youtube.com/")):
        raise HTTPException(
            status_code=422,
            detail="Provide a valid YouTube URL (https://www.youtube.com/watch?v=... or https://youtu.be/...)",
        )

    chat = get_chat_by_id(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail=f"No chat found with chat_id '{chat_id}'.")

    # Register the YouTube URL in chat_uploads using a special MIME type
    try:
        logger.info(f"Inserting YouTube upload row for chat_id: {chat_id}")
        upload_row = insert_chat_upload(
            chat_id=chat_id,
            file_url=yt_url,
            file_type="video/youtube",
        )
        upload_id = str(upload_row["upload_id"])
        logger.info(f"YouTube upload registered - upload_id: {upload_id}")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"DB error registering YouTube upload: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB error: {exc}")

    # ── Immediately run extraction ───────────────────────────────────────
    try:
        logger.info(f"Running YouTube extraction for upload_id: {upload_id}")
        extraction_results = process_chat_uploads(chat_id)
        logger.info(f"YouTube extraction complete - {len(extraction_results)} result(s)")
    except Exception as exc:
        logger.error(f"YouTube extraction error: {exc}", exc_info=True)
        return {
            "upload_id":        upload_id,
            "chat_id":          chat_id,
            "youtube_url":      yt_url,
            "status":           "upload_complete_extraction_failed",
            "extraction_error": str(exc),
        }

    # Find this upload's result
    this_result = next(
        (r for r in extraction_results if str(r["upload_id"]) == upload_id),
        None,
    )

    return {
        "upload_id":         upload_id,
        "chat_id":           chat_id,
        "youtube_url":       yt_url,
        "status":            "extraction_complete",
        "extraction_result": this_result["result"] if this_result else None,
    }


@app.get("/debug-credentials")
def debug_credentials():
    """Return env and boto3 credential presence for debugging only.

    Do NOT deploy this endpoint to production.
    """
    logger.debug("GET /debug-credentials - checking credentials")
    
    def mask(val: str | None) -> str | None:
        if not val:
            return None
        if len(val) <= 8:
            return val[:2] + "..."
        return val[:4] + "..." + val[-4:]

    session = boto3.Session()
    creds = session.get_credentials()
    resolved = bool(creds and creds.access_key and creds.secret_key)
    
    logger.info(f"Credentials resolved: {resolved}, Bucket configured: {BUCKET is not None}")

    return {
        "env_file_path": str(Path(__file__).parent / ".env"),
        "env_file_exists": (Path(__file__).parent / ".env").exists(),
        "BUCKET": BUCKET is not None,
        "PUBLIC_URL": PUBLIC_URL is not None,
        "PUBLIC_URL_value": PUBLIC_URL,
        "S3_API": bool(os.getenv("S3_API")),
        "CLOUDFARE_ACCESS_masked": mask(os.getenv("CLOUDFARE_ACCESS")),
        "CLOUDFARE_SECRET_ACCESS_masked": mask(os.getenv("CLOUDFARE_SECRET_ACCESS")),
        "boto3_credentials_resolved": resolved,
        "all_env_keys": list(os.environ.keys()),
    }


# ── File extraction endpoint ──────────────────────────────────────────────────

class ProcessUploadsRequest(BaseModel):
    pass


@app.post("/process-uploads/{chat_id}")
def process_uploads(chat_id: str, body: ProcessUploadsRequest = ProcessUploadsRequest()):
    """
    Fetch every pending row in chat_uploads for *chat_id*, route each file
    to the correct Gemini analyser (image / video / pdf / audio), and write
    the extracted data back to the database.

    Returns a list of per-file results with keys:
        upload_id, file_url, file_type, route, result
    """
    logger.info(f"POST /process-uploads/{chat_id}")
    
    try:
        logger.debug(f"Processing chat uploads for chat_id: {chat_id}")
        results = process_chat_uploads(chat_id)
        logger.info(f"Processing complete - {len(results)} files processed")
    except RuntimeError as exc:
        # DATABASE_URL not configured, etc.
        logger.error(f"RuntimeError during upload processing: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"Extraction error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Extraction error: {exc}")

    if not results:
        logger.info(f"No pending uploads found for chat_id: {chat_id}")
        return {"message": "No pending uploads found for this chat.", "results": []}

    return {"processed": len(results), "results": results}


# ── Context endpoint ──────────────────────────────────────────────────────────

class ContextRequest(BaseModel):
    user_text: str   # the user's typed message; merged directly into the context JSON


@app.post("/context/{chat_id}")
def build_context(chat_id: str, body: ContextRequest):
    """
    Fetch all *completed* extractions from chat_uploads for *chat_id*,
    group them by media type, and merge the user's typed text.

    Returns a structured JSON ready for the agent:
        {
          "text":  "<user message>",
          "image": ["extracted content …"],   # present only if rows exist
          "audio": ["transcript …"],
          "pdf":   ["document summary …"],
          "video": ["video description …"],
        }
    """
    logger.debug(f"POST /context/{chat_id} - user_text length: {len(body.user_text)}")
    
    try:
        logger.info(f"Building context for chat_id: {chat_id}")
        ctx = get_structured_context(chat_id, body.user_text)
        logger.debug(f"Context built successfully with keys: {list(ctx.keys())}")
    except RuntimeError as exc:
        logger.error(f"RuntimeError building context: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"Context build error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Context build error: {exc}")

    return ctx


# ── Persistent Chat endpoint ──────────────────────────────────────────────────

class ChatMessageRequest(BaseModel):
    """User message for persistent agent chat."""
    message: str


class ChatFlowRequest(BaseModel):
    """Single-call flow: optional upload processing + chat turn."""
    message: str
    process_pending_uploads: bool = True
    update_persona: bool = False


class PersonaUpdateRequest(BaseModel):
    """Optional controls for manual persona regeneration."""
    upload_limit: int | None = None


class CancelRequest(BaseModel):
    provider_booking_id: str
    cancellation_type: str
    selected_item_ids: list[str] | None = None
    selected_days: list[int] | None = None


class CancelByProviderPathRequest(BaseModel):
    cancellation_type: str
    selected_days: list[int] | None = None


class RefundRequest(BaseModel):
    cancellation_id: str


class SeedPricingRequest(BaseModel):
    overwrite: bool = False


class NotifyByCategoriesRequest(BaseModel):
    telegram_ids: list[int]
    extra_prompt: str | None = None


@app.post("/chat/{chat_id}", status_code=200)
def chat_message(chat_id: str, body: ChatMessageRequest):
    """
    Send a message to the travel agent with in-memory conversation context.
    
    The agent uses:
    1. Conversation history from previous turns (stored in application memory)
    2. Latest context from /context/{chat_id} for multimodal data
    3. Your travel extraction schema to respond
    
    On each turn, the full conversation is maintained, so the agent can reference
    previous messages and build on them.
    
    Args:
        chat_id: UUID of the chat thread (conversation)
        body.message: User's message text
        user_id: Resolved from public.chats using chat_id
    
    Returns:
        Agent response with structured extraction and full message history
    """
    user_message = body.message.strip()
    if not user_message:
        raise HTTPException(status_code=422, detail="Provide non-empty 'message'.")

    logger.info(f"POST /chat/{chat_id} - message length: {len(user_message)}")
    logger.debug(f"Message content: {user_message[:100]}..." if len(user_message) > 100 else f"Message content: {user_message}")
    
    try:
        chat = get_chat_by_id(chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail=f"No chat found with chat_id '{chat_id}'.")

        user_id = str(chat["user_id"])
        logger.info(f"Resolved user_id from chats table for chat_id {chat_id}")

        logger.debug(f"Running persistent chat for chat_id: {chat_id}")
        result = run_persistent_chat(
            chat_id=chat_id,
            user_message=user_message,
            user_id=user_id,
        )
        logger.info(f"Chat completed successfully for chat_id: {chat_id}")
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning(f"ValueError in chat: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        logger.error(f"Agent error in chat: {exc}")
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")
    except Exception as exc:
        logger.error(f"Chat error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat error: {exc}")


@app.post("/chat-flow/{chat_id}", status_code=200)
def chat_flow(chat_id: str, body: ChatFlowRequest, background_tasks: BackgroundTasks):
    """
    One-call orchestration route.

    Flow:
    1) Optionally process pending uploads for this chat.
    2) Run a chat turn using the latest context and in-memory conversation state.

    Existing routes are preserved; this is an additive convenience route.
    """
    user_message = body.message.strip()
    if not user_message:
        raise HTTPException(status_code=422, detail="Provide non-empty 'message'.")

    logger.info(
        f"POST /chat-flow/{chat_id} - process_pending_uploads={body.process_pending_uploads}, "
        f"update_persona={body.update_persona}, "
        f"message length={len(user_message)}"
    )

    chat = get_chat_by_id(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail=f"No chat found with chat_id '{chat_id}'.")

    user_id = str(chat["user_id"])
    processing_results: list[dict] = []
    failed_processing: list[dict] = []
    context_preview: dict = {}

    try:
        if body.process_pending_uploads:
            processing_results = process_chat_uploads(chat_id)

            failed_processing = [
                item for item in processing_results
                if isinstance(item.get("result"), dict) and item["result"].get("error")
            ]
            if failed_processing:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "message": "One or more uploads failed extraction; chat step was skipped.",
                        "failed_count": len(failed_processing),
                        "failed_uploads": failed_processing,
                    },
                )

        # Ensure there are no unresolved uploads before chat turn
        all_uploads = get_all_uploads(chat_id)
        unresolved = [
            u for u in all_uploads
            if (u.get("extraction_status") in {"pending", "processing"})
        ]
        if unresolved:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "Uploads are still pending/processing; chat step was skipped.",
                    "unresolved_count": len(unresolved),
                },
            )

        # Pre-check context for this turn before invoking the agent
        context_preview = get_structured_context(chat_id, user_message)
        if not context_preview:
            raise HTTPException(
                status_code=422,
                detail="Context is empty; cannot proceed to chat.",
            )

        chat_result = run_persistent_chat(
            chat_id=chat_id,
            user_message=user_message,
            user_id=user_id,
        )

        # Post-check that structured requirement exists after agent turn
        persisted_requirement = get_chat_structured_requirement(chat_id)
        if not persisted_requirement:
            raise HTTPException(
                status_code=502,
                detail="Agent completed but structured_requirement was not persisted.",
            )

        if body.update_persona:
            background_tasks.add_task(_refresh_persona_background, user_id, chat_id)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"chat_flow error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat flow error: {exc}")

    return {
        "chat_id": chat_id,
        "processed_uploads": len(processing_results),
        "processing_results": processing_results,
        "context_keys": list(context_preview.keys()),
        "persona_update_scheduled": body.update_persona,
        "chat": chat_result,
    }


@app.post("/persona/update/{chat_id}", status_code=200)
def update_persona_route(chat_id: str, body: PersonaUpdateRequest = PersonaUpdateRequest()):
    """
    Regenerate and persist user persona markdown for a chat.

    Resolves user_id from public.chats and uses recent completed uploads + old persona.
    """
    logger.info(
        "POST /persona/update/%s - upload_limit=%s",
        chat_id,
        body.upload_limit,
    )

    chat = get_chat_by_id(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail=f"No chat found with chat_id '{chat_id}'.")

    user_id = str(chat["user_id"])

    try:
        result = generate_persona_markdown(
            user_id=user_id,
            chat_id=chat_id,
            upload_limit=body.upload_limit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error("Persona update route failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Persona update error: {exc}")

    return {
        "chat_id": chat_id,
        "user_id": user_id,
        "uploads_used": result.get("uploads_used", 0),
        "persona_markdown": result.get("persona_markdown", ""),
    }


@app.get("/db/health")
def db_health():
    """Database connectivity + basic server metadata."""
    try:
        health = get_db_health()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DB health error: {exc}")
    return {"ok": True, "db": health}


@app.get("/db/schema")
def db_schema():
    """Return current public schema snapshot (tables + columns)."""
    try:
        schema = get_public_schema_snapshot()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DB schema error: {exc}")
    return schema


@app.get("/uploads/{chat_id}")
def list_uploads(chat_id: str):
    """List all uploads (any status) for a chat — useful for status checking."""
    logger.debug(f"GET /uploads/{chat_id}")
    
    try:
        logger.info(f"Fetching all uploads for chat_id: {chat_id}")
        rows = get_all_uploads(chat_id)
        logger.info(f"Retrieved {len(rows)} uploads for chat_id: {chat_id}")
    except RuntimeError as exc:
        logger.error(f"RuntimeError listing uploads: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    
    return {"chat_id": chat_id, "uploads": rows}


@app.post("/telegram/notify-by-categories", status_code=200)
def telegram_notify_by_categories(body: NotifyByCategoriesRequest):
    """
    Send a travel promotion message to a list of Telegram users.

    The message is generated using each user's stored categories and
    the current day/time in India (IST). If extra_prompt is provided,
    it is added as guidance to the LLM.
    """
    if not body.telegram_ids:
        raise HTTPException(status_code=422, detail="Provide at least one telegram_id.")

    users = get_users_by_telegram_ids(body.telegram_ids)
    users_by_tg = {u.get("telegram_user_id"): u for u in users}

    results: list[dict] = []
    missing_ids: list[int] = []

    for telegram_id in body.telegram_ids:
        user = users_by_tg.get(telegram_id)
        if not user:
            missing_ids.append(telegram_id)
            continue

        categories = {
            "budget_segment": user.get("budget_segment"),
            "travel_style": user.get("travel_style"),
            "trip_duration": user.get("trip_duration"),
            "past_destination": user.get("past_destination"),
        }

        try:
            message = build_travel_promo_message(
                categories=categories,
                extra_prompt=body.extra_prompt,
            )
            send_result = send_message(telegram_id, message)
            results.append(
                {
                    "telegram_id": telegram_id,
                    "status": "sent" if send_result.get("ok") else "failed",
                    "telegram_response": send_result,
                }
            )
        except Exception as exc:
            logger.error("Failed to send promo to telegram_id=%s: %s", telegram_id, exc, exc_info=True)
            results.append(
                {
                    "telegram_id": telegram_id,
                    "status": "error",
                    "error": str(exc),
                }
            )

    return {
        "requested": len(body.telegram_ids),
        "sent": len([r for r in results if r.get("status") == "sent"]),
        "missing_ids": missing_ids,
        "results": results,
    }


@app.post("/disrupt-random")
def disrupt_random_booking_endpoint():
    return disrupt_random_booking()


@app.get("/cancellation/{provider_booking_id}")
def get_cancellation_details_endpoint(provider_booking_id: str):
    return get_cancellation_details(provider_booking_id)


@app.get("/booking-pricing/{provider_booking_id}")
def get_booking_pricing_endpoint(provider_booking_id: str):
    return get_booking_pricing(provider_booking_id)


@app.post("/cancellation/cancel/{provider_booking_id}")
def cancel_trip_endpoint(provider_booking_id: str, req: CancelByProviderPathRequest):
    return cancel_trip(
        provider_booking_id,
        req.cancellation_type,
        None,
        req.selected_days,
    )


@app.post("/refund/process")
def process_refund_endpoint(req: RefundRequest):
    return process_refund(req.cancellation_id)


@app.post("/cancel")
def cancel_trip_endpoint_legacy(req: CancelRequest):
    return cancel_trip(
        req.provider_booking_id,
        req.cancellation_type,
        req.selected_item_ids,
        req.selected_days,
    )


@app.post("/process-refund/{cancellation_id}")
def process_refund_endpoint_legacy(cancellation_id: str):
    return process_refund(cancellation_id)


@app.post("/sync-booking-status")
def sync_booking_status_endpoint():
    return sync_booking_status()


@app.post("/cancellation/setup-schema")
def setup_cancellation_schema_endpoint():
    return initialize_cancellation_schema()


@app.post("/booking-pricing/seed/{provider_booking_id}")
def seed_booking_pricing_endpoint(provider_booking_id: str, body: SeedPricingRequest = SeedPricingRequest()):
    return seed_booking_pricing(provider_booking_id, overwrite=body.overwrite)


# ── Organizations ─────────────────────────────────────────────────────────────

class CreateOrganizationRequest(BaseModel):
    name: str
    brand_guidelines: str | None = None


class UpdateBrandGuidelinesRequest(BaseModel):
    brand_guidelines: str


@app.post("/organizations", status_code=201)
def create_organization_route(body: CreateOrganizationRequest):
    """
    Create a new organization.

    Returns the new organization row including org_id.
    brand_guidelines can be set at creation or updated later via PUT.
    """
    logger.info(f"POST /organizations - name: {body.name}")
    try:
        org = create_organization(name=body.name, brand_guidelines=body.brand_guidelines)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except Exception as exc:
        logger.error(f"create_organization error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB error: {exc}")

    return {
        "org_id":           str(org["org_id"]),
        "name":             org["name"],
        "brand_guidelines": org["brand_guidelines"],
        "created_at":       org["created_at"].isoformat() if org["created_at"] else None,
        "updated_at":       org["updated_at"].isoformat() if org["updated_at"] else None,
    }


@app.get("/organizations/{org_id}")
def get_organization_route(org_id: str):
    """Return an organization row by org_id."""
    logger.debug(f"GET /organizations/{org_id}")
    org = get_organization_by_id(org_id)
    if not org:
        raise HTTPException(status_code=404, detail=f"No organization found with org_id '{org_id}'.")
    return {
        "org_id":           str(org["org_id"]),
        "name":             org["name"],
        "brand_guidelines": org["brand_guidelines"],
        "created_at":       org["created_at"].isoformat() if org["created_at"] else None,
        "updated_at":       org["updated_at"].isoformat() if org["updated_at"] else None,
    }


@app.get("/organizations/{org_id}/brand-guidelines")
def get_brand_guidelines_route(org_id: str):
    """
    Fetch the brand_guidelines string for an organization.

    This is the content injected into agent prompts to enforce brand voice.
    Returns 404 if the org does not exist, 204 if guidelines are not yet set.
    """
    logger.info(f"GET /organizations/{org_id}/brand-guidelines")
    org = get_organization_by_id(org_id)
    if not org:
        raise HTTPException(status_code=404, detail=f"No organization found with org_id '{org_id}'.")

    guidelines = org.get("brand_guidelines")
    return {
        "org_id":           org_id,
        "brand_guidelines": guidelines,
        "is_set":           bool(guidelines and guidelines.strip()),
    }


@app.put("/organizations/{org_id}/brand-guidelines")
def update_brand_guidelines_route(org_id: str, body: UpdateBrandGuidelinesRequest):
    """
    Set or replace the brand_guidelines for an organization.

    All agents belonging to this organization automatically inherit
    the updated guidelines — no per-agent update needed.

    Returns the updated organization row.
    """
    logger.info(f"PUT /organizations/{org_id}/brand-guidelines")
    if not body.brand_guidelines.strip():
        raise HTTPException(status_code=422, detail="brand_guidelines must not be empty.")

    try:
        updated = update_brand_guidelines(org_id=org_id, brand_guidelines=body.brand_guidelines)
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error(f"update_brand_guidelines error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB error: {exc}")

    return {
        "org_id":           str(updated["org_id"]),
        "name":             updated["name"],
        "brand_guidelines": updated["brand_guidelines"],
        "updated_at":       updated["updated_at"].isoformat() if updated["updated_at"] else None,
    }


# ── Agents ────────────────────────────────────────────────────────────────────

class CreateAgentRequest(BaseModel):
    name: str
    email: str | None = None


@app.post("/organizations/{org_id}/agents", status_code=201)
def create_agent_route(org_id: str, body: CreateAgentRequest):
    """
    Create a new agent (TBO travel consultant) under an organization.

    The agent inherits the organization's brand_guidelines automatically —
    no extra setup needed.

    Returns the new agent row.
    """
    logger.info(f"POST /organizations/{org_id}/agents - name: {body.name}")

    # Verify org exists first
    org = get_organization_by_id(org_id)
    if not org:
        raise HTTPException(status_code=404, detail=f"No organization found with org_id '{org_id}'.")

    try:
        agent = create_agent(org_id=org_id, name=body.name, email=body.email)
    except Exception as exc:
        logger.error(f"create_agent error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB error: {exc}")

    return {
        "agent_id":   str(agent["agent_id"]),
        "org_id":     str(agent["org_id"]),
        "name":       agent["name"],
        "email":      agent["email"],
        "created_at": agent["created_at"].isoformat() if agent["created_at"] else None,
    }


@app.get("/organizations/{org_id}/agents")
def list_agents_route(org_id: str):
    """
    List all agents belonging to an organization.

    Each agent row includes the shared brand_guidelines from the org.
    """
    logger.debug(f"GET /organizations/{org_id}/agents")

    org = get_organization_by_id(org_id)
    if not org:
        raise HTTPException(status_code=404, detail=f"No organization found with org_id '{org_id}'.")

    try:
        agents = get_agents_by_org(org_id)
    except Exception as exc:
        logger.error(f"get_agents_by_org error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB error: {exc}")

    return {
        "org_id":     org_id,
        "org_name":   org["name"],
        "agent_count": len(agents),
        "agents": [
            {
                "agent_id":         str(a["agent_id"]),
                "name":             a["name"],
                "email":            a["email"],
                "brand_guidelines": a["brand_guidelines"],
                "created_at":       a["created_at"].isoformat() if a["created_at"] else None,
            }
            for a in agents
        ],
    }


@app.get("/agents/{agent_id}")
def get_agent_route(agent_id: str):
    """
    Fetch a single agent by agent_id.

    Response includes the agent's organization name and brand_guidelines,
    so callers have everything needed to bootstrap an agent session.
    """
    logger.debug(f"GET /agents/{agent_id}")
    agent = get_agent_by_id(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail=f"No agent found with agent_id '{agent_id}'.")

    return {
        "agent_id":         str(agent["agent_id"]),
        "org_id":           str(agent["org_id"]),
        "org_name":         agent["org_name"],
        "name":             agent["name"],
        "email":            agent["email"],
        "brand_guidelines": agent["brand_guidelines"],
        "created_at":       agent["created_at"].isoformat() if agent["created_at"] else None,
        "updated_at":       agent["updated_at"].isoformat() if agent["updated_at"] else None,
    }