from decimal import Decimal, ROUND_HALF_UP
import random
import uuid

from fastapi import HTTPException
from psycopg2.extras import Json, RealDictCursor

from db import get_db_conn

FULL_CANCELLATION_PENALTY = Decimal("0.30")
PARTIAL_CANCELLATION_PENALTY = Decimal("0.20")


def _money(value: int | float | str | Decimal) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _ensure_cancellation_schema(cur) -> None:
    cur.execute(
        """
        ALTER TABLE public.bookings
        ADD COLUMN IF NOT EXISTS currency character varying NOT NULL DEFAULT 'INR',
        ADD COLUMN IF NOT EXISTS pricing_breakdown jsonb NOT NULL DEFAULT '[]'::jsonb,
        ADD COLUMN IF NOT EXISTS total_booking_amount numeric(12,2) NOT NULL DEFAULT 0,
        ADD COLUMN IF NOT EXISTS cancelled_items jsonb NOT NULL DEFAULT '[]'::jsonb,
        ADD COLUMN IF NOT EXISTS cancelled_amount numeric(12,2) NOT NULL DEFAULT 0,
        ADD COLUMN IF NOT EXISTS refunded_amount numeric(12,2) NOT NULL DEFAULT 0
        """
    )
    cur.execute(
        """
        ALTER TABLE public.cancellations_refunds
        ADD COLUMN IF NOT EXISTS cancelled_items jsonb,
        ADD COLUMN IF NOT EXISTS penalty_percent numeric(5,2)
        """
    )


def initialize_cancellation_schema():
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            _ensure_cancellation_schema(cur)
        conn.commit()
    return {"message": "Cancellation schema ready"}


def _normalize_pricing_items(raw_items) -> list[dict]:
    if not isinstance(raw_items, list):
        return []

    normalized: list[dict] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue

        item_id = str(item.get("item_id") or uuid.uuid4())
        name = str(item.get("name") or "Unnamed item")
        category = str(item.get("category") or "other")
        amount = _money(item.get("amount", 0))
        status = str(item.get("status") or "active").lower()
        if status not in {"active", "cancelled"}:
            status = "active"

        normalized.append(
            {
                "item_id": item_id,
                "name": name,
                "category": category,
                "amount": float(amount),
                "status": status,
            }
        )

    return normalized


def seed_booking_pricing(booking_id: str, overwrite: bool = False):
    fake_items = [
        {"name": "Flight Fare", "category": "flight", "amount": 42000},
        {"name": "Hotel Stay", "category": "hotel", "amount": 36000},
        {"name": "Airport Transfer", "category": "transfer", "amount": 6000},
        {"name": "Activity Package", "category": "activity", "amount": 9000},
        {"name": "Travel Insurance", "category": "insurance", "amount": 3000},
    ]

    priced_items = [
        {
            "item_id": str(uuid.uuid4()),
            "name": row["name"],
            "category": row["category"],
            "amount": row["amount"],
            "status": "active",
        }
        for row in fake_items
    ]
    total_amount = _money(sum(row["amount"] for row in fake_items))

    with get_db_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            _ensure_cancellation_schema(cur)

            cur.execute(
                """
                SELECT booking_id, pricing_breakdown
                FROM bookings
                WHERE booking_id = %s
                """,
                (booking_id,),
            )
            booking = cur.fetchone()
            if not booking:
                raise HTTPException(status_code=404, detail="Booking not found")

            existing_items = _normalize_pricing_items(booking.get("pricing_breakdown"))
            if existing_items and not overwrite:
                return {
                    "message": "Pricing already exists. Pass overwrite=true to replace.",
                    "booking_id": booking_id,
                    "existing_item_count": len(existing_items),
                }

            cur.execute(
                """
                UPDATE bookings
                SET pricing_breakdown = %s,
                    total_booking_amount = %s,
                    currency = 'INR',
                    cancelled_items = '[]'::jsonb,
                    cancelled_amount = 0,
                    refunded_amount = 0,
                    updated_at = CURRENT_TIMESTAMP
                WHERE booking_id = %s
                """,
                (Json(priced_items), total_amount, booking_id),
            )

        conn.commit()

    return {
        "message": "Fake booking pricing seeded",
        "booking_id": booking_id,
        "currency": "INR",
        "total_booking_amount": float(total_amount),
        "items": priced_items,
    }


def generate_disruption():
    disruptions = [
        ("delayed", "Flight delayed due to operational congestion."),
        ("cancelled_by_airline", "Flight cancelled due to crew shortage."),
        ("technical_issue", "Aircraft undergoing unexpected technical inspection."),
        ("weather_issue", "Severe weather conditions affecting operations."),
        ("overbooked", "Flight overbooked. Re-accommodation required."),
    ]
    return random.choice(disruptions)


def disrupt_random_booking():
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT booking_id
                FROM bookings
                WHERE booking_status = 'confirmed'
                  AND disruption_status = 'none'
                  AND trip_end_date > NOW()
                ORDER BY RANDOM()
                LIMIT 1
                """
            )

            result = cur.fetchone()

            if not result:
                return {"message": "No eligible bookings available for disruption"}

            booking_id = result[0]
            status, reason = generate_disruption()

            cur.execute(
                """
                UPDATE bookings
                SET disruption_status = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE booking_id = %s
                """,
                (status, booking_id),
            )

        conn.commit()

    return {
        "booking_id": str(booking_id),
        "new_disruption_status": status,
        "reason": reason,
    }


def get_cancellation_details(booking_id: str):
    with get_db_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            _ensure_cancellation_schema(cur)

            cur.execute(
                """
                SELECT booking_id, booking_status, trip_start_date, trip_end_date,
                       currency, pricing_breakdown, total_booking_amount,
                       cancelled_items, cancelled_amount, refunded_amount
                FROM bookings
                WHERE booking_id = %s
                """,
                (booking_id,),
            )
            booking = cur.fetchone()

            if not booking:
                raise HTTPException(status_code=404, detail="Booking not found")

            cur.execute(
                """
                SELECT cancellation_id, cancellation_type, refund_status,
                       total_booking_amount, cancellation_penalty, refund_amount,
                       penalty_percent, cancelled_items, created_at
                FROM cancellations_refunds
                WHERE booking_id = %s
                ORDER BY created_at DESC
                """,
                (booking_id,),
            )
            cancellations = cur.fetchall()

        conn.commit()

    return {
        "booking": booking,
        "cancellations": cancellations,
    }


def get_booking_pricing(booking_id: str):
    with get_db_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            _ensure_cancellation_schema(cur)

            cur.execute(
                """
                SELECT booking_id, booking_status, currency,
                       pricing_breakdown, total_booking_amount,
                       cancelled_amount, refunded_amount
                FROM bookings
                WHERE booking_id = %s
                """,
                (booking_id,),
            )
            booking = cur.fetchone()

            if not booking:
                raise HTTPException(status_code=404, detail="Booking not found")

        conn.commit()

    pricing_items = _normalize_pricing_items(booking.get("pricing_breakdown"))
    active_items = [item for item in pricing_items if item["status"] == "active"]
    cancelled_items = [item for item in pricing_items if item["status"] == "cancelled"]

    return {
        "booking_id": str(booking["booking_id"]),
        "booking_status": booking["booking_status"],
        "currency": booking.get("currency") or "INR",
        "total_booking_amount": float(_money(booking.get("total_booking_amount") or 0)),
        "cancelled_amount": float(_money(booking.get("cancelled_amount") or 0)),
        "refunded_amount": float(_money(booking.get("refunded_amount") or 0)),
        "active_items": active_items,
        "cancelled_items": cancelled_items,
    }


def cancel_trip(booking_id: str, cancellation_type: str, selected_item_ids: list[str] | None = None):
    cancellation_type = cancellation_type.lower().strip()
    if cancellation_type not in {"full", "partial"}:
        raise HTTPException(status_code=422, detail="cancellation_type must be 'full' or 'partial'")

    selected_item_ids = selected_item_ids or []

    with get_db_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            _ensure_cancellation_schema(cur)

            cur.execute(
                """
                SELECT booking_id, booking_status, currency, pricing_breakdown,
                       cancelled_items, cancelled_amount
                FROM bookings
                WHERE booking_id = %s
                FOR UPDATE
                """,
                (booking_id,),
            )
            booking = cur.fetchone()

            if not booking:
                raise HTTPException(status_code=404, detail="Booking not found")

            pricing_items = _normalize_pricing_items(booking.get("pricing_breakdown"))
            if not pricing_items:
                raise HTTPException(
                    status_code=400,
                    detail="No pricing breakdown exists for this booking. Seed/add itemized pricing first.",
                )

            active_items = [item for item in pricing_items if item["status"] == "active"]
            if not active_items:
                raise HTTPException(status_code=400, detail="All items are already cancelled")

            active_item_map = {item["item_id"]: item for item in active_items}
            if cancellation_type == "full":
                chosen_ids = list(active_item_map.keys())
                penalty_rate = FULL_CANCELLATION_PENALTY
            else:
                if not selected_item_ids:
                    raise HTTPException(
                        status_code=422,
                        detail="For partial cancellation, provide selected_item_ids.",
                    )
                chosen_ids = list(dict.fromkeys(selected_item_ids))
                invalid_ids = [item_id for item_id in chosen_ids if item_id not in active_item_map]
                if invalid_ids:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "message": "Some selected items are invalid or already cancelled",
                            "invalid_item_ids": invalid_ids,
                        },
                    )
                penalty_rate = PARTIAL_CANCELLATION_PENALTY

            chosen_items = [active_item_map[item_id] for item_id in chosen_ids]
            cancelled_scope_amount = _money(sum(item["amount"] for item in chosen_items))
            cancellation_penalty = _money(cancelled_scope_amount * penalty_rate)
            refund_amount = _money(cancelled_scope_amount - cancellation_penalty)

            cancelled_item_records = [
                {
                    "item_id": item["item_id"],
                    "name": item["name"],
                    "category": item["category"],
                    "amount": item["amount"],
                }
                for item in chosen_items
            ]

            updated_pricing = []
            for item in pricing_items:
                if item["item_id"] in chosen_ids:
                    item["status"] = "cancelled"
                updated_pricing.append(item)

            existing_cancelled_items = booking.get("cancelled_items")
            if not isinstance(existing_cancelled_items, list):
                existing_cancelled_items = []

            cancellation_id = str(uuid.uuid4())
            existing_cancelled_items.append(
                {
                    "cancellation_id": cancellation_id,
                    "cancellation_type": cancellation_type,
                    "items": cancelled_item_records,
                    "cancelled_scope_amount": float(cancelled_scope_amount),
                }
            )

            remaining_active = [item for item in updated_pricing if item["status"] == "active"]
            new_status = "cancelled" if not remaining_active else booking["booking_status"]
            new_cancelled_total = _money(_money(booking.get("cancelled_amount") or 0) + cancelled_scope_amount)

            cur.execute(
                """
                INSERT INTO cancellations_refunds (
                    cancellation_id,
                    booking_id,
                    cancellation_type,
                    refund_status,
                    total_booking_amount,
                    cancellation_penalty,
                    refund_amount,
                    currency,
                    cancelled_items,
                    penalty_percent
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    cancellation_id,
                    booking_id,
                    cancellation_type,
                    "quote_generated",
                    cancelled_scope_amount,
                    cancellation_penalty,
                    refund_amount,
                    booking.get("currency") or "INR",
                    Json(cancelled_item_records),
                    float((penalty_rate * Decimal("100")).quantize(Decimal("0.01"))),
                ),
            )

            cur.execute(
                """
                UPDATE bookings
                SET booking_status = %s,
                    pricing_breakdown = %s,
                    cancelled_items = %s,
                    cancelled_amount = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE booking_id = %s
                """,
                (
                    new_status,
                    Json(updated_pricing),
                    Json(existing_cancelled_items),
                    new_cancelled_total,
                    booking_id,
                ),
            )

        conn.commit()

    return {
        "message": "Cancellation initiated",
        "cancellation_id": cancellation_id,
        "booking_id": booking_id,
        "cancellation_type": cancellation_type,
        "cancelled_items": cancelled_item_records,
        "cancelled_scope_amount": float(cancelled_scope_amount),
        "penalty_percent": float((penalty_rate * Decimal("100")).quantize(Decimal("0.01"))),
        "penalty_amount": float(cancellation_penalty),
        "refund_quote": float(refund_amount),
        "booking_status": new_status,
    }


def process_refund(cancellation_id: str):
    with get_db_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            _ensure_cancellation_schema(cur)

            cur.execute(
                """
                SELECT cancellation_id, booking_id, refund_status, refund_amount
                FROM cancellations_refunds
                WHERE cancellation_id = %s
                FOR UPDATE
                """,
                (cancellation_id,),
            )
            result = cur.fetchone()

            if not result:
                raise HTTPException(status_code=404, detail="Cancellation not found")

            if result["refund_status"] == "refunded":
                return {"message": "Already refunded", "amount_refunded": float(result["refund_amount"]) }

            cur.execute(
                """
                UPDATE cancellations_refunds
                SET refund_status = 'refunded',
                    updated_at = CURRENT_TIMESTAMP
                WHERE cancellation_id = %s
                """,
                (cancellation_id,),
            )

            cur.execute(
                """
                UPDATE bookings
                SET refunded_amount = COALESCE(refunded_amount, 0) + %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE booking_id = %s
                """,
                (result["refund_amount"], result["booking_id"]),
            )

        conn.commit()

    return {
        "message": "Refund processed successfully",
        "amount_refunded": float(result["refund_amount"]),
    }


def sync_booking_status():
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT booking_id
                FROM bookings
                WHERE updated_at < NOW() - INTERVAL '1 day'
                """
            )
            old_bookings = cur.fetchall()

            if not old_bookings:
                return {
                    "message": "No bookings required status sync",
                    "updated_count": 0,
                }

            cur.execute(
                """
                UPDATE bookings
                SET updated_at = CURRENT_TIMESTAMP
                WHERE updated_at < NOW() - INTERVAL '1 day'
                RETURNING booking_id
                """
            )

            updated_rows = cur.fetchall()

        conn.commit()

    return {
        "message": "Booking status sync completed",
        "updated_count": len(updated_rows),
        "updated_booking_ids": [str(row[0]) for row in updated_rows],
    }