"""Load the bundled JSON dataset into SQLite."""

from __future__ import annotations

import json
import hashlib
import secrets
import math
from pathlib import Path
from typing import Any

from app import db
from app.guardrails import sanitize_untrusted_text

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "twiggy_genie_v1"
CITY_CENTERS = {
    "bengaluru": (12.9716, 77.5946),
    "mumbai": (19.0760, 72.8777),
    "delhi": (28.6139, 77.2090),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707),
    "pune": (18.5204, 73.8567),
}


def _records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ("data", "items", "results", "restaurants", "dishes"):
            if isinstance(value.get(key), list):
                return [item for item in value[key] if isinstance(item, dict)]
    raise ValueError("Dataset JSON must contain a list of records.")


def _pick(record: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None:
            return value
    return default


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().casefold() not in {"", "0", "false", "no", "closed"}
    return bool(value)


def _distance_from_city_center(lat: float, lng: float, city: str) -> float:
    center = CITY_CENTERS.get(city.casefold())
    if not center:
        return 5.0
    center_lat, center_lng = center
    mean_lat = math.radians((lat + center_lat) / 2)
    north_km = (lat - center_lat) * 111.32
    east_km = (lng - center_lng) * 111.32 * math.cos(mean_lat)
    return round(max(1.0, math.hypot(north_km, east_km)), 2)


def _allergens(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in value.split(";") if part.strip()]


def _load_json(filename: str, data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    path = data_dir / filename
    with path.open(encoding="utf-8") as dataset:
        return _records(json.load(dataset))


def seed_database(data_dir: Path = DATA_DIR) -> int:
    """Seed or refresh bundled restaurants and dishes; return restaurant count."""
    restaurants = _load_json("restaurants.json", data_dir)
    dishes = _load_json("dishes.json", data_dir)

    with db.db_connection() as connection:
        for item in restaurants:
            raw_description = str(_pick(item, "description", "about", "details"))
            clean_description, injected = sanitize_untrusted_text(raw_description)
            lat = float(_pick(item, "lat", "latitude", default=0) or 0)
            lng = float(_pick(item, "lng", "lon", "longitude", default=0) or 0)
            city = str(_pick(item, "city", "location", default=""))
            distance = _pick(item, "distance_km", "distance", default=None)
            if distance is None:
                distance = _distance_from_city_center(lat, lng, city)
            connection.execute(
                """INSERT INTO restaurants
                   (id, name, city, cuisine, raw_description, description,
                    has_injection, lat, lng, rating, open_hours, is_open,
                    price_band, distance_km)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     name=excluded.name, city=excluded.city, cuisine=excluded.cuisine,
                     raw_description=excluded.raw_description,
                     description=excluded.description, has_injection=excluded.has_injection,
                     lat=excluded.lat, lng=excluded.lng, rating=excluded.rating,
                     open_hours=excluded.open_hours, is_open=excluded.is_open,
                     price_band=excluded.price_band, distance_km=excluded.distance_km""",
                (
                    str(_pick(item, "id", "restaurant_id")),
                    str(_pick(item, "name", "restaurant_name", default="Local restaurant")),
                    city,
                    str(_pick(item, "cuisine", "cuisine_type", default="")),
                    raw_description,
                    clean_description,
                    int(injected),
                    lat,
                    lng,
                    float(_pick(item, "rating", "average_rating", default=0) or 0),
                    str(_pick(item, "open_hours", "hours", default="")),
                    int(_bool(_pick(item, "is_open", "open", default=True), True)),
                    int(_pick(item, "price_band", "price_level", default=1) or 1),
                    float(distance or 1),
                ),
            )
        for item in dishes:
            allergens = _allergens(_pick(item, "allergens", "allergy_tags", default=[]))
            description, _ = sanitize_untrusted_text(
                str(_pick(item, "description", "details", default=""))
            )
            connection.execute(
                """INSERT INTO dishes
                   (id, restaurant_id, name, description, veg_type, jain_friendly,
                    spice_level, allergens, price, prep_minutes, rating)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     restaurant_id=excluded.restaurant_id, name=excluded.name,
                     description=excluded.description, veg_type=excluded.veg_type,
                     jain_friendly=excluded.jain_friendly, spice_level=excluded.spice_level,
                     allergens=excluded.allergens, price=excluded.price,
                     prep_minutes=excluded.prep_minutes, rating=excluded.rating""",
                (
                    str(_pick(item, "id", "dish_id")),
                    str(_pick(item, "restaurant_id", "restaurantId")),
                    str(_pick(item, "name", "dish_name", default="Dish")),
                    description,
                    str(_pick(item, "veg_type", "diet_type", "type", default="veg")).casefold(),
                    int(_bool(_pick(item, "jain_friendly", "is_jain", default=False))),
                    int(_pick(item, "spice_level", "spice", default=1) or 1),
                    json.dumps(allergens),
                    int(float(_pick(item, "price", "price_rupees", default=0) or 0)),
                    int(_pick(item, "prep_minutes", "prep_time_min", "preparation_time", default=20) or 20),
                    float(_pick(item, "rating", "average_rating", default=0) or 0),
                ),
            )
        if not connection.execute(
            "SELECT 1 FROM users WHERE email='test@twiggy.local'"
        ).fetchone():
            salt = secrets.token_hex(16)
            digest = hashlib.pbkdf2_hmac("sha256", b"Test1234!", salt.encode(), 120_000)
            connection.execute(
                """INSERT INTO users
                   (email, password_hash, name, address, city, diet, allergens, default_budget)
                   VALUES (?, ?, 'Twiggy Test', 'Demo address', 'Bengaluru',
                   'veg', '[]', 500)""",
                (
                    "test@twiggy.local",
                    f"pbkdf2_sha256${salt}${digest.hex()}",
                ),
            )
        return len(restaurants)


if __name__ == "__main__":
    db.initialize()
    count = seed_database()
    print(f"Seeded {count} restaurants.")
