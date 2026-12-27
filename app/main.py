"""FastAPI application: authentication, commerce REST routes, UI, and MCP mount."""

from __future__ import annotations

import hashlib
import secrets
import hmac
import json
import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db
from app.agent import router as agent_router
from app.guardrails import GuardrailError
from app.mcp_server import create_mcp_app, mcp_lifespan
from app.seed import seed_database
from app import tools as commerce

db.initialize()
seed_database()

MCP_APP = create_mcp_app()
app = FastAPI(title="Twiggy Genie", version="1.0", lifespan=mcp_lifespan)
STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)
MAX_VOICE_AUDIO_BYTES = 8 * 1024 * 1024
VOICE_AUDIO_TYPES = {
    "audio/webm", "audio/mp4", "audio/ogg", "audio/wav",
    "audio/mpeg", "audio/mp3", "audio/aac",
}


@app.middleware("http")
async def normalize_mcp_root(request, call_next):
    if request.scope["path"] == "/mcp":
        request.scope["path"] = "/mcp/"
        request.scope["raw_path"] = b"/mcp/"
    return await call_next(request)


class ProfileInput(BaseModel):
    diet: str = Field(pattern="^(veg|jain|eggetarian|nonveg)$")
    allergens: list[str] = []
    city: str
    budget: int = Field(500, ge=0)


class SignupInput(ProfileInput):
    name: str
    email: str
    password: str
    address: str = ""


class LoginInput(BaseModel):
    email: str
    password: str


class CartInput(BaseModel):
    dish_id: str
    quantity: int = Field(1, ge=1, le=99)


class RemovalInput(BaseModel):
    quantity: int | None = Field(None, ge=1)


def password_hash(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000)
    return f"pbkdf2_sha256${salt}${digest.hex()}"


def password_matches(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
        return hmac.compare_digest(candidate, digest)
    except ValueError:
        return False


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db.db_connection() as connection:
        connection.execute(
            "INSERT INTO sessions (token_hash, user_id) VALUES (?, ?)",
            (token_hash, user_id),
        )
    return token


def current_user(authorization: str = Header(..., alias="Authorization")) -> dict[str, Any]:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db.db_connection() as connection:
        row = connection.execute(
            """SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
               WHERE s.token_hash = ?""",
            (token_hash,),
        ).fetchone()
    if row is None:
        raise HTTPException(401, "Invalid bearer token")
    profile = dict(row)
    profile["allergens"] = db.json_list(profile["allergens"])
    return profile


def guardrail_response(action):
    try:
        return action()
    except GuardrailError as error:
        raise HTTPException(400, str(error)) from error


class VoiceTranscriptionError(Exception):
    """A safe wrapper for errors returned by the speech provider."""


def transcribe_audio(audio: bytes, mime_type: str, language: str) -> str:
    """Transcribe a short audio clip with Gemini without storing the recording."""
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    try:
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        response = client.models.generate_content(
            model=os.getenv("GEMINI_VOICE_MODEL", "gemini-3.8-flash"),
            contents=[
                types.Part.from_text(
                    text=(
                        "Transcribe the attached audio as spoken. Keep the original "
                        f"language (language hint: {language}); preserve Hindi and "
                        "Hinglish words without translating them. Return only the "
                        "transcribed words, with no explanation or commentary."
                    )
                ),
                types.Part.from_bytes(data=audio, mime_type=mime_type),
            ],
            config=types.GenerateContentConfig(temperature=0),
        )
    except APIError as error:
        logger.warning("Gemini voice transcription failed (%s): %s", type(error).__name__, error)
        raise VoiceTranscriptionError from error

    return (response.text or "").strip()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/voice/transcribe", dependencies=[Depends(current_user)])
async def voice_transcription(
    audio: UploadFile = File(...),
    language: Literal["en-IN", "en-US", "hi-IN"] = Form("en-IN"),
) -> dict[str, str]:
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(503, "Voice transcription needs GEMINI_API_KEY configured on the server.")

    mime_type = (audio.content_type or "").split(";", 1)[0].strip().lower()
    if mime_type not in VOICE_AUDIO_TYPES:
        raise HTTPException(415, "Use a supported browser audio format such as WebM, MP4, or Ogg.")
    try:
        audio_bytes = await audio.read(MAX_VOICE_AUDIO_BYTES + 1)
    finally:
        await audio.close()
    if not audio_bytes:
        raise HTTPException(400, "The audio recording is empty.")
    if len(audio_bytes) > MAX_VOICE_AUDIO_BYTES:
        raise HTTPException(413, "The recording is too large. Keep voice input under 8 MB.")

    try:
        transcript = await asyncio.to_thread(transcribe_audio, audio_bytes, mime_type, language)
    except VoiceTranscriptionError as error:
        raise HTTPException(
            502, "Gemini could not transcribe this recording. Check the voice model and try again."
        ) from error
    return {"text": transcript}


@app.post("/api/eval/token")
def eval_token(profile: ProfileInput) -> dict[str, str]:
    with db.db_connection() as connection:
        random_id = secrets.token_hex(5)
        cursor = connection.execute(
            """INSERT INTO users
               (email, password_hash, name, address, city, diet, allergens, default_budget)
               VALUES (?, NULL, ?, '', ?, ?, ?, ?)""",
            (
                f"eval-{random_id}@twiggy.local",
                f"Eval User {random_id}",
                profile.city,
                profile.diet,
                json.dumps(profile.allergens),
                profile.budget,
            ),
        )
        user_id = int(cursor.lastrowid)
    return {"token": create_session(user_id)}


@app.post("/api/auth/signup")
def signup(profile: SignupInput) -> dict[str, Any]:
    email = profile.email.strip().casefold()
    if len(profile.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters.")
    with db.db_connection() as connection:
        if connection.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise HTTPException(409, "An account with that email already exists.")
        cursor = connection.execute(
            """INSERT INTO users
               (email, password_hash, name, address, city, diet, allergens, default_budget)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                email, password_hash(profile.password), profile.name.strip(),
                profile.address.strip(), profile.city.strip(), profile.diet,
                json.dumps(profile.allergens), profile.budget,
            ),
        )
        user_id = int(cursor.lastrowid)
    return {"token": create_session(user_id), "profile": profile.model_dump()}


@app.post("/api/auth/login")
def login(credentials: LoginInput) -> dict[str, str]:
    email = credentials.email.strip().casefold()
    with db.db_connection() as connection:
        row = connection.execute(
            "SELECT id, password_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
    if row is None or not row["password_hash"] or not password_matches(
        credentials.password, row["password_hash"]
    ):
        raise HTTPException(401, "Invalid email or password")
    return {"token": create_session(int(row["id"]))}


@app.get("/api/me")
def me(user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    return {
        "id": user["id"], "name": user["name"], "email": user["email"],
        "address": user["address"], "city": user["city"], "diet": user["diet"],
        "allergens": user["allergens"], "budget": user["default_budget"],
    }


@app.put("/api/me")
def update_me(profile: ProfileInput, user: dict[str, Any] = Depends(current_user)) -> dict[str, Any]:
    with db.db_connection() as connection:
        connection.execute(
            """UPDATE users SET city=?, diet=?, allergens=?, default_budget=?
               WHERE id=?""",
            (profile.city, profile.diet, json.dumps(profile.allergens),
             profile.budget, user["id"]),
        )
        connection.execute(
            """UPDATE user_preferences SET diet_note = ?, updated_at = CURRENT_TIMESTAMP
               WHERE user_id = ?""",
            (profile.diet, user["id"]),
        )
    return {
        "id": user["id"], "name": user["name"], "email": user["email"],
        "address": user["address"], "city": profile.city, "diet": profile.diet,
        "allergens": profile.allergens, "budget": profile.budget,
    }


@app.get("/api/restaurants")
def restaurants(
    city: str | None = None,
    cuisine: str | None = None,
    diet: Literal["veg", "jain", "eggetarian", "nonveg"] | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
    user: dict[str, Any] = Depends(current_user),
):
    return guardrail_response(
        lambda: commerce.search_restaurants(
            user["id"], city, cuisine, diet, max_price, min_rating, max_eta
        )
    )


@app.get("/api/restaurants/{restaurant_id}/menu")
def menu(restaurant_id: str, user: dict[str, Any] = Depends(current_user)):
    return guardrail_response(lambda: commerce.get_menu(user["id"], restaurant_id))


@app.get("/api/cart")
def cart(user: dict[str, Any] = Depends(current_user)):
    return commerce.view_cart(user["id"])


@app.get("/api/preferences")
def preferences(user: dict[str, Any] = Depends(current_user)):
    return commerce.preference_summary(user["id"])


@app.post("/api/cart/items")
def add_cart(item: CartInput, user: dict[str, Any] = Depends(current_user)):
    return guardrail_response(
        lambda: commerce.add_to_cart(user["id"], item.dish_id, item.quantity)
    )


@app.post("/api/cart/items/{dish_id}/remove")
def remove_cart(dish_id: str, removal: RemovalInput, user: dict[str, Any] = Depends(current_user)):
    return commerce.remove_from_cart(user["id"], dish_id, removal.quantity)


@app.put("/api/cart/items/{dish_id}")
def update_cart(dish_id: str, item: CartInput, user: dict[str, Any] = Depends(current_user)):
    if item.dish_id != dish_id:
        raise HTTPException(400, "Dish ID in path and body must match.")
    return guardrail_response(
        lambda: commerce.set_cart_quantity(user["id"], dish_id, item.quantity)
    )


@app.post("/api/orders/preview")
def preview(user: dict[str, Any] = Depends(current_user)):
    return guardrail_response(lambda: commerce.preview_order(user["id"]))


@app.post("/api/orders")
def place(
    confirmation_id: str,
    high_value_confirmed: bool = False,
    user: dict[str, Any] = Depends(current_user),
):
    return guardrail_response(
        lambda: commerce.place_order(user["id"], confirmation_id, high_value_confirmed)
    )


@app.get("/api/orders/current")
def current_order(user: dict[str, Any] = Depends(current_user)):
    with db.db_connection() as connection:
        row = connection.execute(
            """SELECT id FROM orders WHERE user_id = ? AND status != 'CANCELLED'
               ORDER BY placed_at DESC LIMIT 1""",
            (user["id"],),
        ).fetchone()
    if row is None:
        return None
    return guardrail_response(lambda: commerce.track_order(user["id"], row["id"]))


@app.get("/api/orders/{order_id}")
def track(order_id: str, user: dict[str, Any] = Depends(current_user)):
    return guardrail_response(lambda: commerce.track_order(user["id"], order_id))


@app.get("/api/orders/{order_id}/events")
async def order_events(order_id: str, user: dict[str, Any] = Depends(current_user)):
    async def stream():
        last_status = None
        while True:
            try:
                order = commerce.track_order(user["id"], order_id)
            except GuardrailError as error:
                yield "event: error\ndata: " + json.dumps({"detail": str(error)}) + "\n\n"
                return
            if order["status"] != last_status:
                last_status = order["status"]
                yield "event: status\ndata: " + json.dumps(order) + "\n\n"
            if last_status in {"DELIVERED", "CANCELLED"}:
                return
            await asyncio.sleep(1)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/orders/{order_id}/cancel")
def cancel(order_id: str, user: dict[str, Any] = Depends(current_user)):
    return guardrail_response(lambda: commerce.cancel_order(user["id"], order_id))


app.include_router(agent_router)
app.mount("/mcp", MCP_APP)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
