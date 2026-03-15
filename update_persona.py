import os
import json
import re
from typing import Any
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
from db import get_persona, update_persona, get_completed_uploads, get_user_by_id
model = ChatOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model="xiaomi/mimo-v2-flash",
    temperature=0.2,
)


def _stringify_extracted_data(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, dict):
        text_value = raw.get("text")
        if isinstance(text_value, str) and text_value.strip():
            return text_value.strip()
        return json.dumps(raw, ensure_ascii=False)
    if isinstance(raw, str):
        candidate = raw.strip()
        if not candidate:
            return ""
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                txt = parsed.get("text")
                if isinstance(txt, str) and txt.strip():
                    return txt.strip()
            return json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            return candidate
    return str(raw)


def _collect_recent_upload_inputs(chat_id: str, limit: int | None = None) -> list[dict[str, str]]:
    rows = get_completed_uploads(chat_id)
    if limit and limit > 0:
        rows = rows[-limit:]

    items: list[dict[str, str]] = []
    for row in rows:
        extracted_text = _stringify_extracted_data(row.get("extracted_data"))
        if not extracted_text:
            continue
        items.append(
            {
                "upload_id": str(row.get("upload_id") or ""),
                "file_type": str(row.get("file_type") or "unknown"),
                "file_url": str(row.get("file_url") or ""),
                "extracted_text": extracted_text,
            }
        )
    return items


def _build_persona_prompt(old_persona: str | None, old_segments: dict, uploads: list[dict[str, str]]) -> str:
    old_persona_clean = (old_persona or "").strip()
    has_old_persona = bool(old_persona_clean)
    old_persona_text = old_persona_clean or "No previous persona available in users.user_persona."

    if uploads:
        upload_lines = []
        for idx, upload in enumerate(uploads, start=1):
            upload_lines.append(
                f"### Upload {idx}\n"
                f"- upload_id: {upload['upload_id']}\n"
                f"- file_type: {upload['file_type']}\n"
                f"- file_url: {upload['file_url']}\n"
                f"- extracted_input:\n{upload['extracted_text']}"
            )
        uploads_block = "\n\n".join(upload_lines)
    else:
        uploads_block = "No completed uploads were found for this chat."

    if has_old_persona:
        prompt_intro = (
            "You are a precise user-persona writer for a travel assistant. "
            "Use the old persona and every recent upload input below to generate an updated persona, "
            "as well as classifying the user into travel segments.\n\n"
        )
        section_title = "## Updated Persona"
    else:
        prompt_intro = (
            "You are a precise user-persona writer for a travel assistant. "
            "There is no existing persona in the database, so bootstrap a new persona ONLY from the "
            "recent upload inputs below, and classify the user into travel segments.\n\n"
        )
        section_title = "## New Persona"

    segment_definitions = """
    DEFINITION OF CATEGORIES:
    budget_segment:
    - 'Luxury Travelers': Prefer 5-star hotels, premium flights, high-end experiences, not price sensitive.
    - 'Mid-range Travelers': Balances comfort with cost, stays in 3-4 star hotels, looks for value for money.
    - 'Budget Travelers': Price sensitive, prioritize hostels/budget hotels, public transport, cheap eats.

    travel_style:
    - 'Beach lovers': Prefer relaxing by the ocean, tropical resorts, sunbathing.
    - 'Adventure travelers': Prefer hiking, outdoor activities, thrill-seeking.
    - 'Family travelers': Traveling with children, prefer kid-friendly resorts, safety.
    - 'Honeymoon couples': Romantic getaways, privacy, couple activities, resorts.
    - 'City explorers': Exploring urban areas, museums, food scenes, historical sites, shopping.

    trip_duration:
    - 'Weekend travelers': Short 2-3 day trips.
    - '4-5 day travelers': A typical work-week long trip or extended weekend.
    - 'Long vacation travelers': Trips lasting a week (7 days) or more.

    past_destination:
    - 'International travelers': General international travel.
    - 'Domestic travelers': Travel within their own country.
    - 'Asia travelers': Specifically travel to Asian countries.
    - 'Europe travelers': Specifically travel to European countries.
    """

    old_segments_text = json.dumps(old_segments, indent=2)

    return (
        f"{prompt_intro}"
        "Requirements:\n"
        "1) Output MUST be a valid JSON object ONLY. Do not wrap in markdown json blocks (no ```json).\n"
        "2) The JSON object must contain exactly these 5 keys:\n"
        "   - \"updated_persona\": (string) a valid markdown text containing sections like '# User Persona', '## Old Persona', '## Recent Upload Inputs', and '## Updated Persona'. Make sure to include concise bullets for preferences, constraints, budget signals, destination/route hints, communication style, etc.\n"
        "   - \"budget_segment\": (string | null) One of ['Luxury Travelers', 'Mid-range Travelers', 'Budget Travelers']\n"
        "   - \"travel_style\": (string | null) One of ['Beach lovers', 'Adventure travelers', 'Family travelers', 'Honeymoon couples', 'City explorers']\n"
        "   - \"trip_duration\": (string | null) One of ['Weekend travelers', '4-5 day travelers', 'Long vacation travelers']\n"
        "   - \"past_destination\": (string | null) One of ['International travelers', 'Domestic travelers', 'Asia travelers', 'Europe travelers']\n"
        "3) Use the definitions provided above for the segments. If a category cannot be confidently determined from the user's data (old persona or uploads), DO NOT guess or assign random values. Set its value to null.\n"
        "4) If the user already has a segment assigned, evaluate if new data changes it. Otherwise, keep the old segment. Old segments are provided below.\n"
        "5) If data is missing for the markdown, explicitly mark it as unknown instead of guessing.\n\n"
        f"{segment_definitions}\n\n"
        "=== OLD PERSONA ===\n"
        f"{old_persona_text}\n\n"
        "=== OLD SEGMENTATIONS ===\n"
        f"{old_segments_text}\n\n"
        "=== RECENT UPLOADS FROM CONVERSATION ===\n"
        f"{uploads_block}\n"
    )


def parse_json_fallback(text: str) -> dict:
    text = text.strip()
    if text.startswith("```json"):
        text = text[len("```json"):].strip()
    if text.startswith("```"):
        text = text[len("```"):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {}


def generate_persona_markdown(user_id: str, chat_id: str, upload_limit: int | None = None) -> dict[str, Any]:
    user_row = get_user_by_id(user_id) or {}
    old_persona = user_row.get("user_persona")
    old_segments = {
        "budget_segment": user_row.get("budget_segment"),
        "travel_style": user_row.get("travel_style"),
        "trip_duration": user_row.get("trip_duration"),
        "past_destination": user_row.get("past_destination")
    }
    recent_uploads = _collect_recent_upload_inputs(chat_id=chat_id, limit=upload_limit)

    prompt = _build_persona_prompt(old_persona=old_persona, old_segments=old_segments, uploads=recent_uploads)
    response = model.invoke(prompt)
    raw_response = (getattr(response, "content", "") or "").strip()

    if isinstance(raw_response, list):
        raw_response = "\n".join(str(part) for part in raw_response).strip()
    if not isinstance(raw_response, str):
        raw_response = str(raw_response)

    if not raw_response:
        raise RuntimeError("Model returned empty persona response.")

    parsed_data = parse_json_fallback(raw_response)
    
    # If the LLM completely ignored the JSON prompt or failed to parse, fallback to raw response
    persona_markdown = parsed_data.get("updated_persona")
    if not persona_markdown:
        persona_markdown = raw_response

    budget_segment = parsed_data.get("budget_segment")
    travel_style = parsed_data.get("travel_style")
    trip_duration = parsed_data.get("trip_duration")
    past_destination = parsed_data.get("past_destination")

    update_persona(
        user_id=user_id, 
        persona_markdown=persona_markdown,
        budget_segment=budget_segment,
        travel_style=travel_style,
        trip_duration=trip_duration,
        past_destination=past_destination
    )

    return {
        "user_id": user_id,
        "chat_id": chat_id,
        "uploads_used": len(recent_uploads),
        "persona_markdown": persona_markdown,
        "segmentation": {
            "budget_segment": budget_segment,
            "travel_style": travel_style,
            "trip_duration": trip_duration,
            "past_destination": past_destination
        }
    }