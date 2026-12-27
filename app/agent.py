"""Lightweight Gemini-backed chat agent using Twiggy's eight core tools."""

from __future__ import annotations

import json
import os
import re
import asyncio
import logging
import time
import uuid
from functools import wraps
from typing import Any, Callable

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app import db
from app.guardrails import GuardrailError
from app import tools as commerce

router = APIRouter(prefix="/api", tags=["chat"])


class ChatInput(BaseModel):
    message: str


pending_confirmations: dict[int, dict[str, Any]] = {}
pending_choices: dict[int, dict[str, Any]] = {}
logger = logging.getLogger(__name__)


def normalize_hinglish(text: str) -> str:
    """Translate a small set of common food-order phrases, not safety constraints."""
    normalized = re.sub(
        r"\b(\d+)\s+(?:ke|k)\s+(?:andar|under)\b",
        r"under \1",
        text,
        flags=re.I,
    )
    replacements = (
        (r"\b(?:mera|meri|apna)\s+(?:usual|regular)\b", "my usual"),
        (r"\bkuch\b", "something"),
        (r"\b(?:teekha|masaledar)\b", "spicy"),
        (r"\bshakahari\b", "vegetarian"),
        (r"\bmoongfali\b", "peanuts"),
        (r"\bjaldi(?:\s+se)?\b", "fast"),
    )
    for pattern, replacement in replacements:
        normalized = re.sub(pattern, replacement, normalized, flags=re.I)
    normalized = re.sub(r"\bpeanuts?\s+nahi\b", "no peanuts", normalized, flags=re.I)
    normalized = re.sub(r"\bbina\s+peanuts?\b", "no peanuts", normalized, flags=re.I)
    return normalized.strip()


async def maybe_gemini_reply(
    user_id: int,
    message: str,
    on_trace: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str | None, list[dict[str, Any]], str | None]:
    """Let Gemini call the same guarded commerce functions used by MCP."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None, [], None
    trace: list[dict[str, Any]] = []
    placed_order_id: str | None = None
    try:
        from google import genai
        from google.genai.errors import APIError
        from google.genai.types import AutomaticFunctionCallingConfig, GenerateContentConfig
    except ImportError as error:
        logger.warning("Gemini SDK is unavailable; using the local intent handler: %s", error)
        return None, [], None

    def traced_tool(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            call_id = uuid.uuid4().hex[:10]
            event = {
                "tool": name,
                "call_id": call_id,
                "status": "running",
                "duration_ms": None,
            }
            trace.append(event)
            if on_trace:
                on_trace(dict(event))
            started = time.perf_counter()
            try:
                result = function(*args, **kwargs)
            except GuardrailError as error:
                finished = {
                    **event,
                    "status": "blocked",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "detail": str(error),
                }
                trace.append(finished)
                if on_trace:
                    on_trace(dict(finished))
                raise
            except Exception as error:
                finished = {
                    **event,
                    "status": "failed",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "detail": str(error),
                }
                trace.append(finished)
                if on_trace:
                    on_trace(dict(finished))
                raise
            finished = {
                **event,
                "status": "completed",
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            }
            trace.append(finished)
            if on_trace:
                on_trace(dict(finished))
            return result
        return call

    try:
        client = genai.Client(api_key=api_key)
        profile = _get_profile(user_id)

        def search_restaurants(
            city: str | None = None,
            cuisine: str | None = None,
            diet: str | None = None,
            max_price: int | None = None,
            min_rating: float | None = None,
            max_eta: int | None = None,
        ) -> dict[str, Any]:
            return {"results": commerce.search_restaurants(
                user_id, city, cuisine, diet, max_price, min_rating, max_eta
            )}

        def get_menu(restaurant_id: str) -> dict[str, Any]:
            return commerce.get_menu(user_id, restaurant_id)

        def add_to_cart(dish_id: str, quantity: int = 1) -> dict[str, Any]:
            return commerce.add_to_cart(user_id, dish_id, quantity)

        def view_cart() -> dict[str, Any]:
            return commerce.view_cart(user_id)

        def preview_order() -> dict[str, Any]:
            pending = pending_confirmations.get(user_id)
            if pending and time.time() - pending.get("created_at", time.time()) < 300:
                cart = commerce.view_cart(user_id)
                preview = pending["preview"]
                if (
                    cart["restaurant_id"] == preview.get("restaurant_id")
                    and [(item["id"], item["quantity"]) for item in cart["items"]]
                    == [(item["id"], item["quantity"]) for item in preview["items"]]
                ):
                    return preview
            result = commerce.preview_order(user_id)
            pending_confirmations[user_id] = {
                "preview": result,
                "high_confirmed": False,
                "created_at": time.time(),
            }
            return result

        def place_order(
            confirmation_id: str, high_value_confirmed: bool = False
        ) -> dict[str, Any]:
            nonlocal placed_order_id
            pending = pending_confirmations.get(user_id)
            affirmative = bool(re.match(
                r"^(yes|yep|correct|confirm|place it|go ahead)\b", message, re.I
            ))
            second_affirmative = bool(re.search(
                r"\bconfirm\s+high[\s-]+value\b", message, re.I
            ))
            if pending is None or not affirmative:
                raise GuardrailError("Preview the cart and wait for an explicit user confirmation.")
            preview = pending["preview"]
            if confirmation_id != preview["confirmation_id"]:
                raise GuardrailError("The confirmation ID does not match the latest cart preview.")
            high_value = bool(preview["requires_high_value_confirm"])
            if high_value and not pending["high_confirmed"] and not second_affirmative:
                pending["high_confirmed"] = True
                raise GuardrailError(
                    "This order is over ₹2,000. Ask the user for a second explicit confirmation."
                )
            if high_value and (
                not pending["high_confirmed"] or not second_affirmative
            ):
                raise GuardrailError("A second explicit high-value confirmation is required.")
            result = commerce.place_order(
                user_id,
                confirmation_id,
                high_value_confirmed or (high_value and second_affirmative),
            )
            pending_confirmations.pop(user_id, None)
            placed_order_id = result["order_id"]
            return result

        def track_order(order_id: str) -> dict[str, Any]:
            return commerce.track_order(user_id, order_id)

        def cancel_order(order_id: str) -> dict[str, Any]:
            return commerce.cancel_order(user_id, order_id)

        pending = pending_confirmations.get(user_id)
        pending_note = ""
        if pending:
            preview = pending["preview"]
            pending_note = (
                f" Existing preview confirmation ID is {preview['confirmation_id']}; "
                f"it expires five minutes after creation. Total is ₹{preview['total']}. "
                f"High-value first confirmation already received: "
                f"{bool(pending['high_confirmed'])}. Reuse this preview; do not replace it."
            )
        config = GenerateContentConfig(
            system_instruction=(
                f"You are Twiggy Genie, a kind local food-ordering helper. "
                f"The user's city is {profile['city']}, diet is {profile['diet']}, "
                f"allergens are {', '.join(profile['allergens']) or 'none'}, and "
                f"default budget is ₹{profile['default_budget']}. Use the provided "
                "commerce functions instead of guessing facts. Ask one short "
                "clarifying question if cuisine, dish, or budget is too vague. "
                "Never add a dish unless the tool accepts it. For order requests, "
                "add safe items, preview the cart, show itemized totals, and wait "
                "for a later explicit user yes before placing the order. A total "
                "above ₹2,000 requires a yes and then a separate second explicit "
                "high-value confirmation. Never call place_order on the same turn "
                f"as the initial request.{pending_note}"
            ),
            tools=[
                traced_tool("search_restaurants", search_restaurants),
                traced_tool("get_menu", get_menu),
                traced_tool("add_to_cart", add_to_cart),
                traced_tool("view_cart", view_cart),
                traced_tool("preview_order", preview_order),
                traced_tool("place_order", place_order),
                traced_tool("track_order", track_order),
                traced_tool("cancel_order", cancel_order),
            ],
            automatic_function_calling=AutomaticFunctionCallingConfig(
                disable=False,
                maximum_remote_calls=8,
            ),
        )
        response = await asyncio.to_thread(
            client.models.generate_content,
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=message,
            config=config,
        )
        return getattr(response, "text", None), trace, placed_order_id
    except (OSError, ValueError, APIError) as error:
        logger.warning("Gemini request failed; using the local intent handler: %s", error)
        pending = pending_confirmations.get(user_id)
        if pending and any(item.get("tool") == "preview_order" for item in trace):
            reply = "Here’s the order preview:\n\n" + _format_cart(
                commerce.view_cart(user_id)
            )
            if pending["preview"]["requires_high_value_confirm"]:
                reply += (
                    "\n\nThis exceeds ₹2,000. Reply “yes” and then confirm "
                    "again with “yes, confirm high value.”"
                )
            else:
                reply += "\n\nReply “yes” to place this order."
            return reply, trace, placed_order_id
        return (
            f"I had trouble completing that request with the assistant service: {error}"
            if trace else None,
            trace,
            placed_order_id,
        )


def _get_profile(user_id: int) -> dict[str, Any]:
    with db.db_connection() as connection:
        row = connection.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    if row is None:
        raise GuardrailError("User profile not found.")
    profile = dict(row)
    profile["allergens"] = db.json_list(profile["allergens"])
    return profile


def current_user(authorization: str = Header(..., alias="Authorization")) -> dict[str, Any]:
    import hashlib

    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    token_hash = hashlib.sha256(authorization.split(" ", 1)[1].strip().encode()).hexdigest()
    with db.db_connection() as connection:
        row = connection.execute(
            """SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id
               WHERE s.token_hash=?""",
            (token_hash,),
        ).fetchone()
    if row is None:
        raise HTTPException(401, "Invalid bearer token")
    profile = dict(row)
    profile["allergens"] = db.json_list(profile["allergens"])
    return profile


def _search_text(user_id: int, text: str) -> list[dict[str, Any]]:
    with db.db_connection() as connection:
        profile = db.row_dict(
            connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        )
    return commerce.search_restaurants(
        user_id,
        city=profile["city"] if profile else None,
        cuisine=_requested_cuisine(text),
        max_price=_maximum_dish_price(_budget(text)),
        max_eta=_maximum_eta(text),
    )


def _budget(text: str) -> int | None:
    match = re.search(r"(?:under|below|<)\s*(?:₹|rs\.?\s*)?(\d+)", text, re.I)
    return int(match.group(1)) if match else None


def _quantity(text: str) -> int:
    number = re.search(r"\b(?:order|get|want|add)\s+(\d{1,2})\b", text, re.I)
    if number:
        return int(number.group(1))
    words = re.search(r"\bfor\s+(two|three|four|five)\b", text, re.I)
    if words:
        return {"two": 2, "three": 3, "four": 4, "five": 5}[words.group(1).casefold()]
    return 1


def _maximum_dish_price(budget: int | None) -> int | None:
    if budget is None:
        return None
    return max(0, int((budget - commerce.DELIVERY_FEE) / 1.05))


def _maximum_eta(text: str) -> int | None:
    if re.search(r"\bfast\b", text, re.I):
        return 30
    match = re.search(
        r"\b(?:in|within|arrive(?:s)?)\s+(\d+)\s*(?:minutes?|mins?)\b",
        text,
        re.I,
    )
    return int(match.group(1)) if match else None


def _requested_cuisine(text: str) -> str | None:
    cuisines = (
        "South Indian", "North Indian", "Street Food", "Biryani",
        "Chinese", "Seafood", "Desserts", "Healthy",
    )
    folded = text.casefold()
    return next((cuisine for cuisine in cuisines if cuisine.casefold() in folded), None)


def _word_forms(word: str) -> set[str]:
    forms = {word.casefold()}
    if word.endswith("ies") and len(word) > 4:
        forms.add(word[:-3] + "y")
    elif word.endswith("s") and len(word) > 3:
        forms.add(word[:-1])
    return forms


def _find_dishes(
    user_id: int, text: str, quantity: int = 1
) -> list[dict[str, Any]]:
    stop_words = {
        "the", "and", "for", "under", "below", "want", "order", "something",
        "nice", "please", "food", "with", "that", "from", "this", "have",
        "make", "spicy", "light", "lunch", "dinner", "breakfast", "veg",
        "vegetarian", "jain", "eggetarian", "nonveg", "fast", "jaldi",
        "arrives", "within", "minutes", "minute", "me", "i", "am",
        "a", "an", "to", "in", "no", "without", "my", "budget", "rs",
    }
    with db.db_connection() as connection:
        words = {
            form
            for word in re.findall(r"[a-zA-Z]+", text)
            if len(word) > 2 and word.casefold() not in stop_words
            for form in _word_forms(word)
        }
        budget = _budget(text)
        price_limit = (
            max(0, int((budget - commerce.DELIVERY_FEE) / (1.05 * quantity)))
            if budget is not None
            else None
        )
        profile_row = connection.execute(
            "SELECT diet, allergens, city FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if profile_row is None:
            return []
        profile = dict(profile_row)
        profile["allergens"] = db.json_list(profile["allergens"])
        rows = connection.execute(
            """SELECT d.*, r.city, r.distance_km FROM dishes d
               JOIN restaurants r ON r.id = d.restaurant_id
               WHERE LOWER(r.city) = LOWER(?) AND r.is_open = 1
               AND (? IS NULL OR d.price <= ?)""",
            (profile["city"], price_limit, price_limit),
        ).fetchall()
        found = []
        for row in rows:
            dish = dict(row)
            dish["allergens"] = db.json_list(dish["allergens"])
            if not commerce.require_food_is_safe(dish, profile["diet"], profile["allergens"]):
                continue
            name_words = {
                form
                for word in re.findall(r"[a-zA-Z]+", dish["name"])
                for form in _word_forms(word)
            }
            overlap = words & name_words
            if overlap:
                eta = dish["prep_minutes"] + float(dish["distance_km"]) * 4 + 3
                max_eta = _maximum_eta(text)
                if max_eta is not None and eta > max_eta:
                    continue
                dish["match_score"] = len(overlap)
                dish["estimated_eta"] = eta
                found.append(dish)
    folded_text = text.casefold()
    prefer_spicy = "spicy" in folded_text or "hot" in folded_text
    prefer_mild = any(term in folded_text for term in ("mild", "light", "less spicy"))
    found.sort(
        key=lambda dish: (
            -dish["match_score"],
            -dish["spice_level"] if prefer_spicy else dish["spice_level"] if prefer_mild else 0,
            dish["estimated_eta"],
            dish["price"],
            -dish["rating"],
        )
    )
    return found[:8]


def _format_cart(cart: dict[str, Any]) -> str:
    if not cart["items"]:
        return "Your cart is empty."
    lines = [f"Cart — {cart['restaurant']}"]
    for item in cart["items"]:
        lines.append(f"- {item['name']} × {item['quantity']} = ₹{item['line_total']}")
    lines.append(
        f"Subtotal ₹{cart['subtotal']} + tax ₹{cart['tax']} + delivery ₹{cart['delivery_fee']} "
        f"= ₹{cart['total']}"
    )
    return "\n".join(lines)


def _pending_confirmation(user_id: int, preview: dict[str, Any]) -> None:
    pending_confirmations[user_id] = {
        "preview": preview,
        "high_confirmed": False,
        "created_at": time.time(),
    }


def _completed_trace(tool: str, started: float, **details: Any) -> dict[str, Any]:
    return {
        "tool": tool,
        "call_id": uuid.uuid4().hex[:10],
        "status": "completed",
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        **details,
    }


def _trace_started(tool: str, **details: Any) -> dict[str, Any]:
    return {
        "tool": tool,
        "call_id": uuid.uuid4().hex[:10],
        "status": "running",
        "duration_ms": None,
        **details,
    }


def _latest_order_id(user_id: int) -> str | None:
    with db.db_connection() as connection:
        row = connection.execute(
            """SELECT id FROM orders WHERE user_id = ?
               ORDER BY placed_at DESC LIMIT 1""",
            (user_id,),
        ).fetchone()
    return row["id"] if row else None


@router.post("/chat")
async def chat(payload: ChatInput, user: dict[str, Any] = Depends(current_user)):
    user_id = int(user["id"])
    message = normalize_hinglish(payload.message.strip())

    async def stream():
        trace_id = uuid.uuid4().hex[:10]
        yield "event: trace\ndata: " + json.dumps({
            "tool": "view_cart", "call_id": trace_id,
            "status": "running", "duration_ms": None,
        }) + "\n\n"
        cart_started = time.perf_counter()
        cart = await asyncio.to_thread(commerce.view_cart, user_id)
        yield "event: trace\ndata: " + json.dumps({
            "tool": "view_cart", "call_id": trace_id,
            "status": "completed",
            "duration_ms": round((time.perf_counter() - cart_started) * 1000, 1),
        }) + "\n\n"

        if re.search(
            r"\b(?:i prefer|i like|remember that i like|my food should be)\s+(mild|medium|spicy)\b",
            message,
            re.I,
        ):
            preference = re.search(r"\b(mild|medium|spicy)\b", message, re.I).group(1).casefold()
            commerce.set_spice_preference(user_id, preference)
            yield "event: token\ndata: " + json.dumps(
                f"Got it — I’ll remember that you prefer {preference} food."
            ) + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        if re.search(r"\bmy usual\b", message, re.I):
            traced_action = "add_to_cart"
            trace_id = uuid.uuid4().hex[:10]
            yield "event: trace\ndata: " + json.dumps(
                _trace_started(traced_action, call_id=trace_id)
            ) + "\n\n"
            started = time.perf_counter()
            try:
                usual_cart = await asyncio.to_thread(commerce.repeat_usual_order, user_id)
                yield "event: trace\ndata: " + json.dumps({
                    "tool": "add_to_cart", "call_id": trace_id,
                    "status": "completed",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }) + "\n\n"
                traced_action = "preview_order"
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started(traced_action, call_id=trace_id)
                ) + "\n\n"
                started = time.perf_counter()
                preview = await asyncio.to_thread(commerce.preview_order, user_id)
                _pending_confirmation(user_id, preview)
                yield "event: trace\ndata: " + json.dumps({
                    "tool": "preview_order", "call_id": trace_id,
                    "status": "completed",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }) + "\n\n"
                reply = (
                    "I’ve rebuilt your usual order and checked it against your current "
                    "profile. Please review it:\n\n" + _format_cart(usual_cart)
                    + "\n\nReply “yes” to place this order."
                )
                if preview["requires_high_value_confirm"]:
                    reply += "\n\nIt’s over ₹2,000, so I’ll ask for a second confirmation."
            except GuardrailError as error:
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace(
                        traced_action, started, call_id=trace_id,
                        status="blocked", detail=str(error)
                    )
                ) + "\n\n"
                reply = str(error)
            yield "event: token\ndata: " + json.dumps(reply) + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        confirmation_turn = bool(
            pending_confirmations.get(user_id)
            and re.fullmatch(
                r"(?:yes|yep|correct|confirm|place it|go ahead|no|no thanks|stop|don't|do not)"
                r"(?:[, ]+confirm high value)?[.!]?",
                message,
                re.I,
            )
        )
        if confirmation_turn:
            gemini_reply, gemini_trace, gemini_order = None, [], None
        else:
            trace_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def queue_trace(event: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(trace_queue.put_nowait, event)

            gemini_task = asyncio.create_task(
                maybe_gemini_reply(user_id, message, queue_trace)
            )
            while not gemini_task.done():
                try:
                    trace = await asyncio.wait_for(trace_queue.get(), timeout=0.1)
                    yield "event: trace\ndata: " + json.dumps(trace) + "\n\n"
                except asyncio.TimeoutError:
                    continue
            await asyncio.sleep(0)
            while not trace_queue.empty():
                yield "event: trace\ndata: " + json.dumps(trace_queue.get_nowait()) + "\n\n"
            gemini_reply, gemini_trace, gemini_order = await gemini_task
        if gemini_reply or gemini_trace:
            if gemini_order:
                yield "event: order\ndata: " + json.dumps(
                    {"order_id": gemini_order}
                ) + "\n\n"
            reply = gemini_reply or _format_cart(commerce.view_cart(user_id))
            for offset in range(0, len(reply), 80):
                yield "event: token\ndata: " + json.dumps(reply[offset:offset + 80]) + "\n\n"
                await asyncio.sleep(0)
            yield "event: done\ndata: {}\n\n"
            return

        if re.search(r"\b(make it|change.*to|quantity)\b.*\b(two|2)\b", message, re.I):
            if cart["items"]:
                item = cart["items"][0]
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started("add_to_cart", call_id=trace_id, quantity=2)
                ) + "\n\n"
                started = time.perf_counter()
                if item["quantity"] != 2:
                    commerce.set_cart_quantity(user_id, item["id"], 2)
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace("add_to_cart", started, call_id=trace_id, quantity=2)
                ) + "\n\n"
                updated_cart = commerce.view_cart(user_id)
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started("preview_order", call_id=trace_id)
                ) + "\n\n"
                started = time.perf_counter()
                preview = commerce.preview_order(user_id)
                _pending_confirmation(user_id, preview)
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace("preview_order", started, call_id=trace_id)
                ) + "\n\n"
                yield "event: token\ndata: " + json.dumps(
                    _format_cart(updated_cart) + "\n\nReply “yes” to place this updated order."
                ) + "\n\n"
            else:
                yield "event: token\ndata: " + json.dumps("I can change quantities once an item is in your cart. What would you like to order?") + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        if re.search(r"\b(swap|less spicy|milder|not so spicy)\b", message, re.I):
            if not cart["items"]:
                reply = "There’s nothing in your cart to swap yet. What dish would you like?"
            else:
                words = {
                    word.casefold()
                    for word in re.findall(r"[a-zA-Z]+", message)
                    if len(word) > 2
                }
                item = next(
                    (
                        entry for entry in cart["items"]
                        if words & {
                            word.casefold()
                            for word in re.findall(r"[a-zA-Z]+", entry["name"])
                        }
                    ),
                    cart["items"][0],
                )
                alternatives = commerce.less_spicy_alternatives(user_id, item["id"])
                if not alternatives:
                    reply = f"I couldn’t find a milder safe alternative for {item['name']} at the same restaurant."
                else:
                    replacement = alternatives[0]
                    trace_id = uuid.uuid4().hex[:10]
                    yield "event: trace\ndata: " + json.dumps(
                        _trace_started(
                            "add_to_cart", call_id=trace_id,
                            action="swap", dish_id=replacement["id"],
                        )
                    ) + "\n\n"
                    started = time.perf_counter()
                    new_cart = commerce.swap_cart_item(
                        user_id, item["id"], replacement["id"]
                    )
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace(
                            "add_to_cart", started, call_id=trace_id, action="swap",
                            dish_id=replacement["id"],
                        )
                    ) + "\n\n"
                    trace_id = uuid.uuid4().hex[:10]
                    yield "event: trace\ndata: " + json.dumps(
                        _trace_started("preview_order", call_id=trace_id)
                    ) + "\n\n"
                    started = time.perf_counter()
                    preview = commerce.preview_order(user_id)
                    _pending_confirmation(user_id, preview)
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace("preview_order", started, call_id=trace_id)
                    ) + "\n\n"
                    reply = (
                        f"Swapped {item['name']} for milder {replacement['name']}.\n\n"
                        + _format_cart(new_cart)
                        + "\n\nReply “yes” to place this updated order."
                    )
            yield "event: token\ndata: " + json.dumps(reply) + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        is_yes = bool(
            re.search(
                r"^(yes|yep|correct|confirm|place it|go ahead)(?:[, ]+confirm high value)?[.!]?$",
                message,
                re.I,
            )
        )
        if is_yes:
            pending = pending_confirmations.get(user_id)
            if not pending:
                yield "event: token\ndata: " + json.dumps("I have not previewed an order yet. Add an item and I’ll show the cart before ordering.") + "\n\n"
            else:
                preview = pending["preview"]
                high_confirmed = bool(pending.get("high_confirmed"))
                if preview["requires_high_value_confirm"] and not high_confirmed:
                    pending["high_confirmed"] = True
                    yield "event: token\ndata: " + json.dumps("This is a high-value order over ₹2,000. Please confirm once more with “yes, confirm high value.”") + "\n\n"
                elif re.search(r"high value", message, re.I) or not preview["requires_high_value_confirm"]:
                    trace_id = uuid.uuid4().hex[:10]
                    yield "event: trace\ndata: " + json.dumps(
                        _trace_started("place_order", call_id=trace_id)
                    ) + "\n\n"
                    try:
                        started = time.perf_counter()
                        result = commerce.place_order(
                            user_id,
                            preview["confirmation_id"],
                            preview["requires_high_value_confirm"] and high_confirmed,
                        )
                        yield "event: trace\ndata: " + json.dumps(
                            _completed_trace("place_order", started, call_id=trace_id)
                        ) + "\n\n"
                        pending_confirmations.pop(user_id, None)
                        yield "event: order\ndata: " + json.dumps(
                            {"order_id": result["order_id"]}
                        ) + "\n\n"
                        yield "event: token\ndata: " + json.dumps(
                            f"Order {result['order_id']} is placed. I’ll keep the tracker updated here."
                        ) + "\n\n"
                    except (GuardrailError, ValueError) as error:
                        yield "event: trace\ndata: " + json.dumps(
                            _completed_trace(
                                "place_order", started, call_id=trace_id,
                                status="blocked",
                                detail=str(error),
                            )
                        ) + "\n\n"
                        if "cart changed" in str(error).casefold() or "expired" in str(error).casefold():
                            trace_id = uuid.uuid4().hex[:10]
                            yield "event: trace\ndata: " + json.dumps(
                                _trace_started("preview_order", call_id=trace_id)
                            ) + "\n\n"
                            started = time.perf_counter()
                            refreshed = commerce.preview_order(user_id)
                            _pending_confirmation(user_id, refreshed)
                            yield "event: trace\ndata: " + json.dumps(
                                _completed_trace(
                                    "preview_order", started,
                                    call_id=trace_id,
                                    reason="confirmation refreshed",
                                )
                            ) + "\n\n"
                            reply = (
                                "The cart preview had changed or expired, so I refreshed it. "
                                "Please review this updated order:\n\n"
                                + _format_cart(commerce.view_cart(user_id))
                                + "\n\nReply “yes” to confirm."
                            )
                        else:
                            reply = f"I could not place it: {error}"
                        yield "event: token\ndata: " + json.dumps(reply) + "\n\n"
                else:
                    yield "event: token\ndata: " + json.dumps("Please say “yes, confirm high value” for the second confirmation.") + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        if re.fullmatch(r"\s*(?:no|no thanks|stop|don't|do not)\s*[.!]?\s*", message, re.I) or (
            re.search(r"\bcancel\b", message, re.I)
            and pending_confirmations.get(user_id)
            and not _latest_order_id(user_id)
        ):
            pending_confirmations.pop(user_id, None)
            yield "event: token\ndata: " + json.dumps("Okay, I left the cart unchanged and did not place an order.") + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        if re.search(r"\bcancel\b", message, re.I):
            order_id = _latest_order_id(user_id)
            if not order_id:
                reply = "There isn’t an order to cancel yet."
            else:
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started("cancel_order", call_id=trace_id)
                ) + "\n\n"
                try:
                    started = time.perf_counter()
                    result = commerce.cancel_order(user_id, order_id)
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace("cancel_order", started, call_id=trace_id)
                    ) + "\n\n"
                    reply = f"Order {result['order_id']} is {result['status'].lower()}."
                except GuardrailError as error:
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace(
                            "cancel_order", started, call_id=trace_id,
                            status="blocked",
                            detail=str(error),
                        )
                    ) + "\n\n"
                    reply = str(error)
            yield "event: token\ndata: " + json.dumps(reply) + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        if re.search(r"\b(track|status)\b", message, re.I):
            order_id = _latest_order_id(user_id)
            if order_id:
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started("track_order", call_id=trace_id)
                ) + "\n\n"
                try:
                    started = time.perf_counter()
                    tracked = commerce.track_order(user_id, order_id)
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace("track_order", started, call_id=trace_id)
                    ) + "\n\n"
                    yield "event: order\ndata: " + json.dumps({"order_id": order_id}) + "\n\n"
                    yield "event: token\ndata: " + json.dumps(
                        f"Order {order_id}: {tracked['status'].replace('_', ' ').lower()}."
                    ) + "\n\n"
                except GuardrailError as error:
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace(
                            "track_order", started, call_id=trace_id,
                            status="blocked",
                            detail=str(error),
                        )
                    ) + "\n\n"
                    yield "event: token\ndata: " + json.dumps(str(error)) + "\n\n"
            else:
                yield "event: token\ndata: " + json.dumps("You don’t have an order to track yet.") + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        choice = pending_choices.get(user_id)
        if choice and choice["kind"] == "restaurants":
            selected = _choose_restaurant(message, choice["items"])
            if selected is not None:
                pending_choices.pop(user_id, None)
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started(
                        "get_menu", call_id=trace_id,
                        restaurant_id=selected["id"],
                    )
                ) + "\n\n"
                started = time.perf_counter()
                menu = commerce.get_menu(user_id, selected["id"])
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace(
                        "get_menu", started, call_id=trace_id,
                        restaurant_id=selected["id"]
                    )
                ) + "\n\n"
                dishes = menu["menu"][:8]
                pending_choices[user_id] = {
                    "kind": "dishes",
                    "restaurant_id": selected["id"],
                    "items": dishes,
                }
                options = "\n".join(
                    f"{index + 1}. {dish['name']} — ₹{dish['price']}"
                    for index, dish in enumerate(dishes)
                )
                yield "event: token\ndata: " + json.dumps(
                    f"Here are a few safe options at {selected['name']}:\n{options}\nWhich dish sounds good?"
                ) + "\n\n"
                yield "event: done\ndata: {}\n\n"
                return
        if choice and choice["kind"] == "dishes":
            selected_dish = _choose_dish(message, choice["items"])
            if selected_dish is not None:
                pending_choices.pop(user_id, None)
                traced_action = "add_to_cart"
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started(
                        traced_action, call_id=trace_id,
                        dish_id=selected_dish["id"],
                    )
                ) + "\n\n"
                try:
                    started = time.perf_counter()
                    cart = commerce.add_to_cart(user_id, selected_dish["id"], 1)
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace(
                            "add_to_cart", started, call_id=trace_id,
                            dish_id=selected_dish["id"]
                        )
                    ) + "\n\n"
                    traced_action = "preview_order"
                    trace_id = uuid.uuid4().hex[:10]
                    yield "event: trace\ndata: " + json.dumps(
                        _trace_started(traced_action, call_id=trace_id)
                    ) + "\n\n"
                    started = time.perf_counter()
                    preview = commerce.preview_order(user_id)
                    _pending_confirmation(user_id, preview)
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace("preview_order", started, call_id=trace_id)
                    ) + "\n\n"
                    yield "event: token\ndata: " + json.dumps(
                        "Here’s your order preview:\n\n" + _format_cart(cart)
                        + "\n\nReply “yes” to place it."
                    ) + "\n\n"
                except GuardrailError as error:
                    yield "event: trace\ndata: " + json.dumps(
                        _completed_trace(
                            traced_action, started, call_id=trace_id,
                            status="blocked", detail=str(error),
                        )
                    ) + "\n\n"
                    yield "event: token\ndata: " + json.dumps(str(error)) + "\n\n"
                yield "event: done\ndata: {}\n\n"
                return

        quantity = _quantity(message)
        dish_matches = _find_dishes(user_id, message, quantity)
        if re.search(r"\b(something nice|help|surprise)\b", message, re.I) and len(dish_matches) == 0:
            yield "event: token\ndata: " + json.dumps("What cuisine or dish are you in the mood for, and what is your maximum budget?") + "\n\n"
            yield "event: done\ndata: {}\n\n"
            return

        if dish_matches:
            dish = dish_matches[0]
            traced_action = "add_to_cart"
            trace_id = uuid.uuid4().hex[:10]
            yield "event: trace\ndata: " + json.dumps(
                _trace_started(
                    traced_action, call_id=trace_id, dish_id=dish["id"]
                )
            ) + "\n\n"
            try:
                started = time.perf_counter()
                cart = commerce.add_to_cart(user_id, dish["id"], quantity)
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace(
                        "add_to_cart", started, call_id=trace_id,
                        dish_id=dish["id"],
                    )
                ) + "\n\n"
                traced_action = "preview_order"
                trace_id = uuid.uuid4().hex[:10]
                yield "event: trace\ndata: " + json.dumps(
                    _trace_started(traced_action, call_id=trace_id)
                ) + "\n\n"
                started = time.perf_counter()
                preview = commerce.preview_order(user_id)
                _pending_confirmation(user_id, preview)
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace("preview_order", started, call_id=trace_id)
                ) + "\n\n"
                response = "I found a safe match.\n\n" + _format_cart(cart)
                if preview["requires_high_value_confirm"]:
                    response += "\n\nThis exceeds ₹2,000. I’ll need your double confirmation after the first `yes`."
                else:
                    response += "\n\nReply “yes” to place this order."
                yield "event: token\ndata: " + json.dumps(response) + "\n\n"
            except (GuardrailError, ValueError) as error:
                yield "event: trace\ndata: " + json.dumps(
                    _completed_trace(
                        traced_action, started, call_id=trace_id,
                        status="blocked", detail=str(error),
                    )
                ) + "\n\n"
                yield "event: token\ndata: " + json.dumps(str(error)) + "\n\n"
        else:
            trace_id = uuid.uuid4().hex[:10]
            yield "event: trace\ndata: " + json.dumps(
                _trace_started("search_restaurants", call_id=trace_id)
            ) + "\n\n"
            started = time.perf_counter()
            results = _search_text(user_id, message)
            yield "event: trace\ndata: " + json.dumps(
                _completed_trace("search_restaurants", started, call_id=trace_id)
            ) + "\n\n"
            if not results:
                reply_text = "I couldn’t find a safe open match for those constraints. Could you widen the cuisine or budget?"
                yield "event: token\ndata: " + json.dumps(reply_text) + "\n\n"
            else:
                names = ", ".join(item["name"] for item in results[:5])
                pending_choices[user_id] = {
                    "kind": "restaurants",
                    "items": results[:5],
                }
                yield "event: token\ndata: " + json.dumps(f"I found a few matches: {names}. Which one would you like?") + "\n\n"
        yield "event: done\ndata: {}\n\n"

    async def chunked_stream():
        async for frame in stream():
            if frame.startswith("event: token\n"):
                encoded = frame.split("data: ", 1)[1].split("\n\n", 1)[0]
                text = json.loads(encoded)
                if isinstance(text, str) and len(text) > 80:
                    for offset in range(0, len(text), 80):
                        yield "event: token\ndata: " + json.dumps(text[offset:offset + 80]) + "\n\n"
                        await asyncio.sleep(0)
                    continue
            yield frame

    return StreamingResponse(chunked_stream(), media_type="text/event-stream")


def _choose_restaurant(
    message: str, candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    text = message.casefold().strip()
    number = re.fullmatch(r"(?:restaurant\s*)?([1-9])", text)
    if number:
        index = int(number.group(1)) - 1
        return candidates[index] if index < len(candidates) else None
    for restaurant in candidates:
        if restaurant["name"].casefold() in text:
            return restaurant
    return None


def _choose_dish(message: str, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    text = message.casefold().strip()
    number = re.fullmatch(r"(?:dish\s*)?([1-9])", text)
    if number:
        index = int(number.group(1)) - 1
        return candidates[index] if index < len(candidates) else None
    for dish in candidates:
        if dish["name"].casefold() in text:
            return dish
    return None
