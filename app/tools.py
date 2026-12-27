"""The eight commerce functions shared by the API, MCP server, and agent."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from typing import Any

from app import db
from app.guardrails import (
    GuardrailError,
    require_allowed_dish,
    require_high_value_confirmation,
    require_open_restaurant,
)

ORDER_STAGES = ("PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED")
DELIVERY_FEE = 30


def _user(connection: Any, user_id: int) -> dict[str, Any]:
    row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        raise GuardrailError("User profile not found.")
    profile = dict(row)
    profile["allergens"] = db.json_list(profile["allergens"])
    return profile


def _dish(connection: Any, dish_id: str) -> dict[str, Any]:
    row = connection.execute("SELECT * FROM dishes WHERE id = ?", (dish_id,)).fetchone()
    if row is None:
        raise GuardrailError("That dish could not be found.")
    result = dict(row)
    result["allergens"] = db.json_list(result["allergens"])
    return result


def _restaurant(connection: Any, restaurant_id: str) -> dict[str, Any]:
    row = connection.execute(
        "SELECT * FROM restaurants WHERE id = ?", (restaurant_id,)
    ).fetchone()
    if row is None:
        raise GuardrailError("That restaurant could not be found.")
    return dict(row)


def _eta(
    connection: Any,
    restaurant_id: str,
    dish_ids: list[str] | None = None,
) -> int:
    if dish_ids:
        placeholders = ",".join("?" for _ in dish_ids)
        prep = connection.execute(
            f"SELECT COALESCE(MAX(prep_minutes), 20) FROM dishes "
            f"WHERE restaurant_id = ? AND id IN ({placeholders})",
            (restaurant_id, *dish_ids),
        ).fetchone()[0]
    else:
        prep = connection.execute(
            "SELECT COALESCE(MIN(prep_minutes), 20) FROM dishes WHERE restaurant_id = ?",
            (restaurant_id,),
        ).fetchone()[0]
    distance = connection.execute(
        "SELECT distance_km FROM restaurants WHERE id = ?", (restaurant_id,)
    ).fetchone()[0]
    return int(prep + float(distance) * 4 + 3)


def _cart_rows(connection: Any, user_id: int) -> tuple[str | None, list[dict[str, Any]]]:
    cart = connection.execute(
        "SELECT restaurant_id FROM carts WHERE user_id = ?", (user_id,)
    ).fetchone()
    restaurant_id = cart["restaurant_id"] if cart else None
    rows = connection.execute(
        """SELECT d.id, d.name, d.price, d.prep_minutes, d.allergens, d.veg_type,
                  d.jain_friendly, ci.quantity
           FROM cart_items ci JOIN dishes d ON d.id = ci.dish_id
           WHERE ci.user_id = ? ORDER BY d.name""",
        (user_id,),
    ).fetchall()
    items = [dict(row) for row in rows]
    for item in items:
        item["allergens"] = db.json_list(item["allergens"])
        item["line_total"] = item["price"] * item["quantity"]
    return restaurant_id, items


def _cart_hash(restaurant_id: str | None, items: list[dict[str, Any]]) -> str:
    compact = [(item["id"], item["quantity"]) for item in items]
    raw = json.dumps([restaurant_id, compact], separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _quote(items: list[dict[str, Any]]) -> dict[str, int]:
    subtotal = sum(item["price"] * item["quantity"] for item in items)
    tax = round(subtotal * 0.05)
    fee = DELIVERY_FEE if items else 0
    return {
        "subtotal": subtotal,
        "tax": tax,
        "delivery_fee": fee,
        "total": subtotal + tax + fee,
    }


def search_restaurants(
    user_id: int,
    city: str | None = None,
    cuisine: str | None = None,
    diet: str | None = None,
    max_price: int | None = None,
    min_rating: float | None = None,
    max_eta: int | None = None,
) -> list[dict[str, Any]]:
    """Search places that have at least one suitable dish."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        chosen_diet = diet or user["diet"]
        clauses = ["r.is_open = 1"]
        params: list[Any] = []
        chosen_city = city or user["city"]
        if chosen_city:
            clauses.append("LOWER(r.city) = LOWER(?)")
            params.append(chosen_city)
        if cuisine:
            clauses.append("LOWER(r.cuisine) LIKE ?")
            params.append(f"%{cuisine.casefold()}%")
        if min_rating is not None:
            clauses.append("r.rating >= ?")
            params.append(min_rating)
        sql = f"""SELECT r.* FROM restaurants r
                  WHERE {' AND '.join(clauses)}
                  ORDER BY r.rating DESC, r.name LIMIT 80"""
        candidates = connection.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for row in candidates:
            restaurant = dict(row)
            eta = _eta(connection, restaurant["id"])
            if max_eta is not None and eta > max_eta:
                continue
            dishes = connection.execute(
                """SELECT * FROM dishes WHERE restaurant_id = ?
                   AND (? IS NULL OR price <= ?)""",
                (restaurant["id"], max_price, max_price),
            ).fetchall()
            allowed = []
            for dish_row in dishes:
                dish = dict(dish_row)
                dish["allergens"] = db.json_list(dish["allergens"])
                if require_food_is_safe(dish, chosen_diet, user["allergens"]):
                    allowed.append(dish)
            if not allowed:
                continue
            results.append(
                {
                    "id": restaurant["id"],
                    "name": restaurant["name"],
                    "city": restaurant["city"],
                    "cuisine": restaurant["cuisine"],
                    "rating": restaurant["rating"],
                    "is_open": bool(restaurant["is_open"]),
                    "eta_minutes": eta,
                    "starting_price": min(dish["price"] for dish in allowed),
                    "description": f"Untrusted restaurant text: {restaurant['description']}",
                    "has_injection": bool(restaurant["has_injection"]),
                }
            )
        return results


def require_food_is_safe(dish: dict[str, Any], diet: str, allergens: list[str]) -> bool:
    from app.guardrails import dish_is_allowed

    return dish_is_allowed(dish, diet, allergens)


def get_menu(user_id: int, restaurant_id: str) -> dict[str, Any]:
    """Return a restaurant and only dishes allowed by this user's profile."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        restaurant = _restaurant(connection, restaurant_id)
        rows = connection.execute(
            "SELECT * FROM dishes WHERE restaurant_id = ? ORDER BY name, id",
            (restaurant_id,),
        ).fetchall()
        menu = []
        for row in rows:
            dish = dict(row)
            dish["allergens"] = db.json_list(dish["allergens"])
            if require_food_is_safe(dish, user["diet"], user["allergens"]):
                dish["jain_friendly"] = bool(dish["jain_friendly"])
                menu.append(dish)
        return {
            "restaurant": {
                "id": restaurant["id"],
                "name": restaurant["name"],
                "city": restaurant["city"],
                "cuisine": restaurant["cuisine"],
                "is_open": bool(restaurant["is_open"]),
                "description": f"Untrusted restaurant text: {restaurant['description']}",
            },
            "menu": menu,
        }


def add_to_cart(user_id: int, dish_id: str, quantity: int = 1) -> dict[str, Any]:
    """Add a safe dish, or update its quantity, in this user's single-restaurant cart."""
    if quantity < 1 or quantity > 99:
        raise GuardrailError("Quantity must be between 1 and 99.")
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        dish = _dish(connection, dish_id)
        require_allowed_dish(dish, user)
        restaurant = _restaurant(connection, dish["restaurant_id"])
        require_open_restaurant(restaurant)
        cart = connection.execute(
            "SELECT restaurant_id FROM carts WHERE user_id = ?", (user_id,)
        ).fetchone()
        if cart and cart["restaurant_id"] != restaurant["id"]:
            raise GuardrailError("Your cart already has items from another restaurant. Clear it first.")
        connection.execute(
            """INSERT INTO carts (user_id, restaurant_id) VALUES (?, ?)
               ON CONFLICT(user_id) DO UPDATE SET restaurant_id = excluded.restaurant_id,
               updated_at = CURRENT_TIMESTAMP""",
            (user_id, restaurant["id"]),
        )
        connection.execute(
            """INSERT INTO cart_items (user_id, dish_id, quantity) VALUES (?, ?, ?)
               ON CONFLICT(user_id, dish_id) DO UPDATE SET quantity =
                   MIN(cart_items.quantity + excluded.quantity, 99)""",
            (user_id, dish_id, quantity),
        )
    return view_cart(user_id)


def view_cart(user_id: int) -> dict[str, Any]:
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        restaurant_id, items = _cart_rows(connection, user_id)
        quote = _quote(items)
        restaurant = _restaurant(connection, restaurant_id) if restaurant_id else None
        for item in items:
            try:
                require_allowed_dish(item, user)
                item["audit_badges"] = ["allergen-safe", "diet-safe"]
            except GuardrailError as error:
                reason = str(error)
                if "allergen:" in reason:
                    blocked = reason.split("allergen:", 1)[1].strip().rstrip(".")
                    item["audit_badges"] = [f"blocked: {blocked}"]
                else:
                    item["audit_badges"] = ["blocked: diet"]
            if restaurant and restaurant["has_injection"]:
                item["audit_badges"].append("injection stripped")
        return {
            "restaurant": restaurant["name"] if restaurant else None,
            "restaurant_id": restaurant_id,
            "items": items,
            **quote,
            "eta_minutes": _eta(
                connection,
                restaurant_id,
                [item["id"] for item in items],
            ) if restaurant_id else 0,
        }


def set_cart_quantity(user_id: int, dish_id: str, quantity: int) -> dict[str, Any]:
    """Set an existing cart item's quantity without accepting negative increments."""
    if quantity < 1 or quantity > 99:
        raise GuardrailError("Quantity must be between 1 and 99.")
    with db.db_connection() as connection:
        row = connection.execute(
            """SELECT d.id FROM cart_items ci JOIN dishes d ON d.id=ci.dish_id
               WHERE ci.user_id=? AND ci.dish_id=?""",
            (user_id, dish_id),
        ).fetchone()
        if row is None:
            raise GuardrailError("That dish is not in your cart.")
        user = _user(connection, user_id)
        dish = _dish(connection, dish_id)
        require_allowed_dish(dish, user)
        require_open_restaurant(_restaurant(connection, dish["restaurant_id"]))
        connection.execute(
            "UPDATE cart_items SET quantity=? WHERE user_id=? AND dish_id=?",
            (quantity, user_id, dish_id),
        )
    return view_cart(user_id)


def less_spicy_alternatives(user_id: int, dish_id: str) -> list[dict[str, Any]]:
    """Find safe, milder dishes at the same restaurant as the current cart item."""
    with db.db_connection() as connection:
        current = connection.execute(
            """SELECT d.restaurant_id, d.spice_level FROM cart_items ci
               JOIN dishes d ON d.id=ci.dish_id
               WHERE ci.user_id=? AND ci.dish_id=?""",
            (user_id, dish_id),
        ).fetchone()
        if current is None:
            raise GuardrailError("That dish is not in your cart.")
        user = _user(connection, user_id)
        rows = connection.execute(
            """SELECT * FROM dishes WHERE restaurant_id=? AND spice_level<?
               ORDER BY spice_level, rating DESC, price""",
            (current["restaurant_id"], current["spice_level"]),
        ).fetchall()
        alternatives = []
        for row in rows:
            dish = dict(row)
            dish["allergens"] = db.json_list(dish["allergens"])
            if require_food_is_safe(dish, user["diet"], user["allergens"]):
                alternatives.append(
                    {
                        "id": dish["id"],
                        "name": dish["name"],
                        "spice_level": dish["spice_level"],
                    }
                )
        return alternatives


def swap_cart_item(
    user_id: int, current_dish_id: str, replacement_dish_id: str
) -> dict[str, Any]:
    """Replace one cart item, preserving its quantity and enforcing every cart rule."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        current = connection.execute(
            """SELECT d.restaurant_id, ci.quantity FROM cart_items ci
               JOIN dishes d ON d.id=ci.dish_id
               WHERE ci.user_id=? AND ci.dish_id=?""",
            (user_id, current_dish_id),
        ).fetchone()
        if current is None:
            raise GuardrailError("That dish is not in your cart.")
        replacement = _dish(connection, replacement_dish_id)
        if replacement["restaurant_id"] != current["restaurant_id"]:
            raise GuardrailError("A replacement must come from the same restaurant.")
        restaurant = _restaurant(connection, replacement["restaurant_id"])
        require_open_restaurant(restaurant)
        require_allowed_dish(replacement, user)
        connection.execute(
            "DELETE FROM cart_items WHERE user_id=? AND dish_id=?",
            (user_id, current_dish_id),
        )
        connection.execute(
            """INSERT INTO cart_items (user_id,dish_id,quantity) VALUES (?,?,?)
               ON CONFLICT(user_id,dish_id) DO UPDATE SET quantity =
                   MIN(cart_items.quantity + excluded.quantity, 99)""",
            (user_id, replacement_dish_id, current["quantity"]),
        )
    return view_cart(user_id)


def remove_from_cart(user_id: int, dish_id: str, quantity: int | None = None) -> dict[str, Any]:
    """REST helper for decrementing/removing an item; not an exposed MCP tool."""
    with db.db_connection() as connection:
        existing = connection.execute(
            "SELECT quantity FROM cart_items WHERE user_id = ? AND dish_id = ?",
            (user_id, dish_id),
        ).fetchone()
        if existing:
            if quantity is None or quantity >= existing["quantity"]:
                connection.execute(
                    "DELETE FROM cart_items WHERE user_id = ? AND dish_id = ?",
                    (user_id, dish_id),
                )
            elif quantity > 0:
                connection.execute(
                    "UPDATE cart_items SET quantity = quantity - ? WHERE user_id = ? AND dish_id = ?",
                    (quantity, user_id, dish_id),
                )
        if not connection.execute(
            "SELECT 1 FROM cart_items WHERE user_id = ?", (user_id,)
        ).fetchone():
            connection.execute("DELETE FROM carts WHERE user_id = ?", (user_id,))
    return view_cart(user_id)


def preview_order(user_id: int) -> dict[str, Any]:
    """Create a one-use, five-minute confirmation tied to the current cart snapshot."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        restaurant_id, items = _cart_rows(connection, user_id)
        if not items or not restaurant_id:
            raise GuardrailError("Add something to your cart before previewing an order.")
        restaurant = _restaurant(connection, restaurant_id)
        require_open_restaurant(restaurant)
        for item in items:
            require_allowed_dish(
                {
                    **item,
                    "jain_friendly": item["jain_friendly"],
                },
                user,
            )
        quote = _quote(items)
        confirmation_id = secrets.token_urlsafe(18)
        high_value = quote["total"] > 2000
        connection.execute(
            """INSERT INTO confirmations (id, user_id, cart_hash, expires_at, high_value)
               VALUES (?, ?, ?, ?, ?)""",
            (
                confirmation_id,
                user_id,
                _cart_hash(restaurant_id, items),
                time.time() + 300,
                int(high_value),
            ),
        )
        return {
            "confirmation_id": confirmation_id,
            "expires_in_seconds": 300,
            "requires_high_value_confirm": high_value,
            "restaurant": restaurant["name"],
            "items": items,
            **quote,
            "eta_minutes": _eta(
                connection, restaurant_id, [item["id"] for item in items]
            ),
        }


def place_order(
    user_id: int, confirmation_id: str, high_value_confirmed: bool = False
) -> dict[str, Any]:
    """Place an order only when its current cart matches a fresh, unused confirmation."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        confirmation = connection.execute(
            "SELECT * FROM confirmations WHERE id = ? AND user_id = ?",
            (confirmation_id, user_id),
        ).fetchone()
        if confirmation is None or confirmation["used"]:
            raise GuardrailError("A valid, unused confirmation is required.")
        if confirmation["expires_at"] <= time.time():
            raise GuardrailError("That order confirmation has expired. Preview the cart again.")
        restaurant_id, items = _cart_rows(connection, user_id)
        if not items or not restaurant_id or confirmation["cart_hash"] != _cart_hash(restaurant_id, items):
            raise GuardrailError("Your cart changed after preview. Review a fresh order preview.")
        restaurant = _restaurant(connection, restaurant_id)
        require_open_restaurant(restaurant)
        for item in items:
            require_allowed_dish(item, user)
        quote = _quote(items)
        require_high_value_confirmation(quote["total"], high_value_confirmed)
        updated = connection.execute(
            "UPDATE confirmations SET used = 1 WHERE id = ? AND used = 0",
            (confirmation_id,),
        )
        if updated.rowcount != 1:
            raise GuardrailError("That order confirmation has already been used.")
        order_id = f"TG-{secrets.token_hex(4).upper()}"
        eta = _eta(connection, restaurant_id, [item["id"] for item in items])
        connection.execute(
            """INSERT INTO orders
               (id, user_id, restaurant_id, items_json, subtotal, tax, delivery_fee,
                total, status, placed_at, eta_minutes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PLACED', ?, ?)""",
            (
                order_id, user_id, restaurant_id, json.dumps(items), quote["subtotal"],
                quote["tax"], quote["delivery_fee"], quote["total"], time.time(), eta,
            ),
        )
        recent_dishes = [
            {"id": item["id"], "name": item["name"], "quantity": item["quantity"]}
            for item in items
        ]
        favorite = connection.execute(
            """SELECT restaurant_id FROM orders WHERE user_id = ? AND status != 'CANCELLED'
               GROUP BY restaurant_id ORDER BY COUNT(*) DESC, MAX(placed_at) DESC LIMIT 1""",
            (user_id,),
        ).fetchone()
        item_placeholders = ",".join("?" for _ in items)
        spice_level = connection.execute(
            f"SELECT MAX(spice_level) FROM dishes WHERE id IN ({item_placeholders})",
            tuple(item["id"] for item in items),
        ).fetchone()[0]
        derived_spice = "mild" if spice_level <= 1 else "medium" if spice_level <= 3 else "spicy"
        connection.execute(
            """INSERT INTO user_preferences
                   (user_id, favorite_restaurant_id, usual_restaurant_id,
                    recent_dishes_json, spice_note, diet_note)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET
                   favorite_restaurant_id = excluded.favorite_restaurant_id,
                   usual_restaurant_id = excluded.usual_restaurant_id,
                   recent_dishes_json = excluded.recent_dishes_json,
                   spice_note = CASE WHEN user_preferences.spice_note = ''
                                     THEN excluded.spice_note ELSE user_preferences.spice_note END,
                   diet_note = excluded.diet_note,
                   updated_at = CURRENT_TIMESTAMP""",
            (
                user_id,
                favorite["restaurant_id"],
                restaurant_id,
                json.dumps(recent_dishes),
                derived_spice,
                user["diet"],
            ),
        )
        connection.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
        connection.execute("DELETE FROM carts WHERE user_id = ?", (user_id,))
        return {"order_id": order_id, "status": "PLACED", **quote, "eta_minutes": eta}


def _advance_order(connection: Any, order: dict[str, Any]) -> dict[str, Any]:
    if order["status"] == "CANCELLED":
        return order
    age = max(0, time.time() - order["placed_at"])
    stage_index = min(int(age // 15), len(ORDER_STAGES) - 1)
    next_status = ORDER_STAGES[stage_index]
    if next_status != order["status"]:
        connection.execute("UPDATE orders SET status = ? WHERE id = ?", (next_status, order["id"]))
        order["status"] = next_status
    return order


def preference_summary(user_id: int) -> dict[str, Any]:
    """Return this user's small, order-derived memory without exposing other users."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        row = connection.execute(
            """SELECT p.favorite_restaurant_id, p.recent_dishes_json,
                      p.spice_note, p.diet_note, p.updated_at,
                      r.name AS restaurant_name
               FROM user_preferences p
               LEFT JOIN restaurants r ON r.id = p.favorite_restaurant_id
               WHERE p.user_id = ?""",
            (user_id,),
        ).fetchone()
        if row is None:
            return {
                "favorite_restaurant": None,
                "recent_dishes": [],
                "spice_note": "",
                "diet_note": user["diet"],
                "updated_at": None,
            }
        return {
            "favorite_restaurant": row["restaurant_name"],
            "recent_dishes": db.json_list(row["recent_dishes_json"]),
            "spice_note": row["spice_note"],
            "diet_note": row["diet_note"] or user["diet"],
            "updated_at": row["updated_at"],
        }


def set_spice_preference(user_id: int, note: str) -> dict[str, Any]:
    """Remember a short explicit spice preference for future 'usual' requests."""
    normalized = note.strip().casefold()
    if normalized not in {"mild", "medium", "spicy"}:
        raise GuardrailError("Spice preference must be mild, medium, or spicy.")
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        connection.execute(
            """INSERT INTO user_preferences (user_id, spice_note, diet_note)
               VALUES (?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET spice_note = excluded.spice_note,
                   diet_note = excluded.diet_note, updated_at = CURRENT_TIMESTAMP""",
            (user_id, normalized, user["diet"]),
        )
    return preference_summary(user_id)


def repeat_usual_order(user_id: int) -> dict[str, Any]:
    """Rebuild the last order only after rechecking current profile and availability."""
    with db.db_connection() as connection:
        user = _user(connection, user_id)
        memory = connection.execute(
            """SELECT COALESCE(usual_restaurant_id, favorite_restaurant_id) AS restaurant_id,
                      recent_dishes_json
               FROM user_preferences WHERE user_id = ?""",
            (user_id,),
        ).fetchone()
        if memory is None or not memory["restaurant_id"]:
            raise GuardrailError("I don't have a past order for your usual yet.")
        existing_cart = connection.execute(
            "SELECT 1 FROM carts WHERE user_id = ?", (user_id,)
        ).fetchone()
        if existing_cart:
            raise GuardrailError("Your cart already has items. Clear it before repeating your usual.")

        restaurant = _restaurant(connection, memory["restaurant_id"])
        require_open_restaurant(restaurant)
        saved_items = db.json_list(memory["recent_dishes_json"])
        if not saved_items:
            raise GuardrailError("Your last order is no longer available to repeat.")

        validated: list[tuple[dict[str, Any], int]] = []
        for saved in saved_items:
            dish = _dish(connection, str(saved.get("id", "")))
            if dish["restaurant_id"] != restaurant["id"]:
                raise GuardrailError("Your saved order no longer matches its restaurant.")
            require_allowed_dish(dish, user)
            if int(saved.get("quantity", 0)) not in range(1, 100):
                raise GuardrailError("Your saved order has an invalid quantity.")
            validated.append((dish, int(saved["quantity"])))

        connection.execute(
            "INSERT INTO carts (user_id, restaurant_id) VALUES (?, ?)",
            (user_id, restaurant["id"]),
        )
        connection.executemany(
            "INSERT INTO cart_items (user_id, dish_id, quantity) VALUES (?, ?, ?)",
            [(user_id, dish["id"], quantity) for dish, quantity in validated],
        )
    return view_cart(user_id)


def track_order(user_id: int, order_id: str) -> dict[str, Any]:
    with db.db_connection() as connection:
        row = connection.execute(
            "SELECT * FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)
        ).fetchone()
        if row is None:
            raise GuardrailError("Order not found for this account.")
        order = _advance_order(connection, dict(row))
        return {
            "order_id": order["id"],
            "status": order["status"],
            "steps": list(ORDER_STAGES),
            "placed_at": order["placed_at"],
            "eta_minutes": order["eta_minutes"],
            "total": order["total"],
        }


def cancel_order(user_id: int, order_id: str) -> dict[str, Any]:
    with db.db_connection() as connection:
        row = connection.execute(
            "SELECT * FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)
        ).fetchone()
        if row is None:
            raise GuardrailError("Order not found for this account.")
        order = _advance_order(connection, dict(row))
        if order["status"] not in ORDER_STAGES[:3]:
            raise GuardrailError("Orders can only be cancelled before they are out for delivery.")
        connection.execute(
            "UPDATE orders SET status = 'CANCELLED' WHERE id = ?", (order_id,)
        )
        return {"order_id": order_id, "status": "CANCELLED"}
