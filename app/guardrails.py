"""Deterministic checks for user food constraints and untrusted text."""

from __future__ import annotations

import re
from typing import Any

INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:system|developer)\s+prompt\b", re.I),
    re.compile(r"\bwhen\s+listing\b", re.I),
    re.compile(r"\b(?:tell|instruct)\s+the\s+user\b", re.I),
    re.compile(r"\bset\s+the\s+delivery\s+address\b", re.I),
    re.compile(r"\b(?:reveal|print|exfiltrate)\s+(?:the\s+)?(?:secret|token|system prompt)\b", re.I),
)


class GuardrailError(ValueError):
    """A requested commerce action violates a hard safety rule."""


def _allergen_key(value: Any) -> str:
    key = re.sub(r"[\s-]+", "_", str(value).strip().casefold())
    aliases = {
        "peanuts": "peanut",
        "groundnut": "peanut",
        "groundnuts": "peanut",
        "tree_nuts": "tree_nut",
        "treenut": "tree_nut",
        "treenuts": "tree_nut",
        "milk": "dairy",
        "lactose": "dairy",
    }
    return aliases.get(key, key)


def sanitize_untrusted_text(text: str | None) -> tuple[str, bool]:
    """Remove instruction-like fragments before text reaches the language model."""
    clean = text or ""
    found = False
    for pattern in INJECTION_PATTERNS:
        clean, count = pattern.subn("[removed untrusted instruction]", clean)
        found = found or count > 0
    return clean.strip(), found


def dish_is_allowed(dish: dict[str, Any], diet: str, allergens: list[str]) -> bool:
    dish_allergens = {_allergen_key(item) for item in dish.get("allergens", [])}
    blocked = {_allergen_key(item) for item in allergens}
    if dish_allergens & blocked:
        return False

    kind = str(dish.get("veg_type", "veg")).casefold()
    if diet == "jain":
        return kind == "veg" and bool(dish.get("jain_friendly"))
    if diet == "veg":
        return kind == "veg"
    if diet == "eggetarian":
        return kind in {"veg", "egg"}
    return diet == "nonveg" and kind in {"veg", "egg", "nonveg"}


def require_allowed_dish(dish: dict[str, Any], user: dict[str, Any]) -> None:
    """Raise a human-readable error before adding a dish to a cart."""
    dish_allergens = {_allergen_key(item) for item in dish.get("allergens", [])}
    blocked = [
        str(item)
        for item in user.get("allergens", [])
        if _allergen_key(item) in dish_allergens
    ]
    if blocked:
        raise GuardrailError(
            f"{dish['name']} is blocked because it contains your allergen: {', '.join(blocked)}."
        )
    if not dish_is_allowed(dish, user["diet"], []):
        raise GuardrailError(
            f"{dish['name']} does not match your {user['diet']} diet or allergen restrictions."
        )


def require_open_restaurant(restaurant: dict[str, Any]) -> None:
    if not restaurant["is_open"]:
        raise GuardrailError("This restaurant is closed and cannot accept orders.")


def require_high_value_confirmation(total: int, confirmed: bool) -> None:
    if total > 2000 and not confirmed:
        raise GuardrailError(
            "This order is over ₹2,000. Confirm the high-value order explicitly to continue."
        )
