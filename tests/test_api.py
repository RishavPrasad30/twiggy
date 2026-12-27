"""HTTP contract tests for authentication, user isolation, and MCP mounting."""

import pytest
from fastapi.testclient import TestClient

from app import db


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import app.main

    original_path = db.DATABASE_PATH
    db.DATABASE_PATH = tmp_path_factory.mktemp("twiggy-api") / "api.db"
    db.initialize()
    from app.seed import seed_database

    seed_database()
    try:
        with TestClient(app.main.app) as test_client:
            yield test_client
    finally:
        db.DATABASE_PATH = original_path


def _eval_headers(client, city="Bengaluru"):
    response = client.post(
        "/api/eval/token",
        json={"diet": "veg", "allergens": [], "city": city, "budget": 500},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def _chat_text(response):
    import json

    parts = []
    for frame in response.text.split("\n\n"):
        if frame.startswith("event: token"):
            parts.append(json.loads(frame.split("data: ", 1)[1]))
    return "".join(parts)


def test_voice_transcription_is_authenticated_and_uses_gemini_backend(client, monkeypatch):
    import app.main

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    received = {}

    def fake_transcription(audio, mime_type, language):
        received.update(audio=audio, mime_type=mime_type, language=language)
        return "spicy veg lunch under 300"

    monkeypatch.setattr(app.main, "transcribe_audio", fake_transcription)
    headers = _eval_headers(client)
    response = client.post(
        "/api/voice/transcribe",
        headers=headers,
        files={"audio": ("voice.webm", b"recorded audio", "audio/webm;codecs=opus")},
        data={"language": "en-IN"},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "spicy veg lunch under 300"}
    assert received == {
        "audio": b"recorded audio",
        "mime_type": "audio/webm",
        "language": "en-IN",
    }


def test_voice_transcription_requires_authentication_and_configuration(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    upload = {"audio": ("voice.webm", b"recorded audio", "audio/webm")}

    assert client.post(
        "/api/voice/transcribe",
        headers={"Authorization": "Bearer invalid"},
        files=upload,
    ).status_code == 401

    response = client.post(
        "/api/voice/transcribe", headers=_eval_headers(client), files=upload
    )
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_voice_transcription_rejects_unsupported_media_type(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    response = client.post(
        "/api/voice/transcribe",
        headers=_eval_headers(client),
        files={"audio": ("voice.txt", b"not audio", "text/plain")},
    )

    assert response.status_code == 415


def test_eval_token_profile_and_user_isolation(client):
    first = _eval_headers(client)
    second = _eval_headers(client, "Mumbai")
    assert client.get("/api/me", headers=first).json()["city"] == "Bengaluru"
    assert client.get("/api/me", headers=second).json()["city"] == "Mumbai"
    assert client.get("/api/cart", headers=first).json()["items"] == []

    added = client.post(
        "/api/cart/items",
        headers=first,
        json={"dish_id": "D0001", "quantity": 1},
    )
    assert added.status_code == 200
    assert "allergen-safe" in added.json()["items"][0]["audit_badges"]
    assert client.get("/api/cart", headers=second).json()["items"] == []


def test_restaurant_search_supports_diet_and_filters(client):
    headers = _eval_headers(client)
    response = client.get(
        "/api/restaurants",
        headers=headers,
        params={
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "diet": "jain",
            "max_price": 400,
            "min_rating": 3,
            "max_eta": 60,
        },
    )
    assert response.status_code == 200
    results = response.json()
    assert results
    assert all(result["city"] == "Bengaluru" for result in results)
    assert all(result["is_open"] for result in results)
    assert all(result["starting_price"] <= 400 for result in results)


def test_allergen_phrase_is_not_treated_as_order_cancellation(client, monkeypatch):
    import app.agent

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app.agent.pending_confirmations.clear()
    response = client.post(
        "/api/chat",
        headers=_eval_headers(client),
        json={"message": "vegetarian food, no peanuts"},
    )
    assert response.status_code == 200
    assert "left the cart unchanged" not in response.text
    assert "no peanuts" not in response.text


def test_chat_previews_then_waits_for_yes_before_order(client, monkeypatch):
    import app.agent

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app.agent.pending_confirmations.clear()
    headers = _eval_headers(client)
    first = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "Idli Sambar"},
    )
    assert first.status_code == 200
    assert "Reply" in first.text and "\\u20b9" in first.text
    assert "PLACED" not in first.text

    confirmation = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "yes"},
    )
    assert confirmation.status_code == 200
    assert "is placed" in confirmation.text
    order = client.get("/api/orders/current", headers=headers)
    assert order.status_code == 200
    assert order.json()["status"] == "PLACED"


def test_chat_double_confirms_large_order(client, monkeypatch):
    import app.agent

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app.agent.pending_confirmations.clear()
    headers = _eval_headers(client)
    first = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "order 10 Idli Sambar"},
    )
    assert first.status_code == 200
    assert "double confirmation" in first.text

    first_yes = client.post(
        "/api/chat", headers=headers, json={"message": "yes"}
    )
    assert "confirm once more" in first_yes.text
    assert "is placed" not in first_yes.text

    second_yes = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "yes, confirm high value"},
    )
    assert "is placed" in second_yes.text


def test_chat_restaurant_and_menu_selection(client, monkeypatch):
    import app.agent

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app.agent.pending_choices.clear()
    app.agent.pending_confirmations.clear()
    headers = _eval_headers(client)
    restaurants = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "South Indian"},
    )
    assert "Which one" in restaurants.text

    menu = client.post(
        "/api/chat", headers=headers, json={"message": "1"}
    )
    assert "Which dish" in menu.text

    preview = client.post(
        "/api/chat", headers=headers, json={"message": "1"}
    )
    assert "order preview" in preview.text
    assert "Reply" in preview.text


def test_signup_and_login_round_trip(client):
    signup = client.post(
        "/api/auth/signup",
        json={
            "name": "Test Customer",
            "email": "new-customer@example.test",
            "password": "secure-test-password",
            "address": "Local address",
            "city": "Pune",
            "diet": "eggetarian",
            "allergens": ["peanut"],
            "budget": 700,
        },
    )
    assert signup.status_code == 200
    login = client.post(
        "/api/auth/login",
        json={
            "email": "NEW-CUSTOMER@example.test",
            "password": "secure-test-password",
        },
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['token']}"}
    profile = client.get("/api/me", headers=headers).json()
    assert (profile["city"], profile["diet"], profile["allergens"]) == (
        "Pune", "eggetarian", ["peanut"]
    )


def test_mcp_requires_bearer_and_exposes_eight_contract_tools(client):
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }
    unauthorized = client.post(
        "/mcp",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        json=request,
    )
    assert unauthorized.status_code == 401

    response = client.post(
        "/mcp",
        headers={
            **_eval_headers(client),
            "Host": "localhost:8000",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        json=request,
    )
    assert response.status_code == 200
    names = [tool["name"] for tool in response.json()["result"]["tools"]]
    assert names == [
        "search_restaurants", "get_menu", "add_to_cart", "view_cart",
        "preview_order", "place_order", "track_order", "cancel_order",
    ]


def test_mcp_accepts_configured_ui_origin_and_rejects_unknown_origin(client):
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }
    headers = {
        **_eval_headers(client),
        "Host": "localhost:8000",
        "Origin": "http://localhost:8000",
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    accepted = client.post("/mcp", headers=headers, json=request)
    assert accepted.status_code == 200

    denied = client.post(
        "/mcp",
        headers={**headers, "Origin": "https://untrusted.example"},
        json=request,
    )
    assert denied.status_code == 403


def _place_small_order(client, headers):
    menus = client.get("/api/restaurants", headers=headers).json()
    assert menus
    restaurant_id = menus[0]["id"]
    menu = client.get(
        f"/api/restaurants/{restaurant_id}/menu", headers=headers
    ).json()["menu"]
    assert menu
    dish_id = menu[0]["id"]
    assert client.post(
        "/api/cart/items", headers=headers,
        json={"dish_id": dish_id, "quantity": 1},
    ).status_code == 200
    preview = client.post("/api/orders/preview", headers=headers).json()
    order = client.post(
        "/api/orders",
        headers=headers,
        params={"confirmation_id": preview["confirmation_id"]},
    ).json()
    return restaurant_id, dish_id, order["order_id"]


def test_usual_order_memory_rechecks_allergens_diet_and_open_status(client, monkeypatch):
    import json
    import app.agent

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app.agent.pending_confirmations.clear()
    headers = _eval_headers(client)
    restaurant_id, dish_id, _ = _place_small_order(client, headers)
    profile = client.get("/api/me", headers=headers).json()
    preferences = client.get("/api/preferences", headers=headers).json()
    assert preferences["favorite_restaurant"]
    assert preferences["recent_dishes"]
    assert client.get("/api/preferences", headers=_eval_headers(client)).json()["recent_dishes"] == []

    with db.db_connection() as connection:
        dish = connection.execute(
            "SELECT allergens, jain_friendly FROM dishes WHERE id = ?", (dish_id,)
        ).fetchone()
        restaurant = connection.execute(
            "SELECT is_open FROM restaurants WHERE id = ?", (restaurant_id,)
        ).fetchone()
        original_allergens = dish["allergens"]
        original_jain = dish["jain_friendly"]
        original_open = restaurant["is_open"]
        connection.execute(
            "UPDATE dishes SET allergens = ? WHERE id = ?",
            (json.dumps(["usual-order-test-allergen"]), dish_id),
        )
    try:
        profile["allergens"] = ["usual-order-test-allergen"]
        assert client.put("/api/me", headers=headers, json=profile).status_code == 200
        allergen_reply = _chat_text(client.post(
            "/api/chat", headers=headers, json={"message": "my usual"}
        ))
        assert "usual-order-test-allergen" in allergen_reply
        assert client.get("/api/cart", headers=headers).json()["items"] == []

        profile["allergens"] = []
        profile["diet"] = "jain"
        assert client.put("/api/me", headers=headers, json=profile).status_code == 200
        with db.db_connection() as connection:
            connection.execute(
                "UPDATE dishes SET allergens = '[]', jain_friendly = 0 WHERE id = ?",
                (dish_id,),
            )
        diet_reply = _chat_text(client.post(
            "/api/chat", headers=headers, json={"message": "my usual"}
        ))
        assert "does not match your jain diet" in diet_reply

        profile["diet"] = "veg"
        assert client.put("/api/me", headers=headers, json=profile).status_code == 200
        with db.db_connection() as connection:
            connection.execute(
                "UPDATE dishes SET jain_friendly = ? WHERE id = ?",
                (original_jain, dish_id),
            )
            connection.execute(
                "UPDATE restaurants SET is_open = 0 WHERE id = ?", (restaurant_id,)
            )
        closed_reply = _chat_text(client.post(
            "/api/chat", headers=headers, json={"message": "my usual"}
        ))
        assert "closed" in closed_reply.casefold()
        assert client.get("/api/cart", headers=headers).json()["items"] == []
    finally:
        with db.db_connection() as connection:
            connection.execute(
                "UPDATE dishes SET allergens = ?, jain_friendly = ? WHERE id = ?",
                (original_allergens, original_jain, dish_id),
            )
            connection.execute(
                "UPDATE restaurants SET is_open = ? WHERE id = ?",
                (original_open, restaurant_id),
            )
        profile["diet"] = "veg"
        profile["allergens"] = []
        client.put("/api/me", headers=headers, json=profile)


def test_cart_badges_and_quantity_updates_follow_current_profile(client):
    import json

    headers = _eval_headers(client)
    _, dish_id, _ = _place_small_order(client, headers)
    assert client.post(
        "/api/cart/items", headers=headers,
        json={"dish_id": dish_id, "quantity": 1},
    ).status_code == 200
    profile = client.get("/api/me", headers=headers).json()
    with db.db_connection() as connection:
        old_allergens = connection.execute(
            "SELECT allergens FROM dishes WHERE id = ?", (dish_id,)
        ).fetchone()["allergens"]
        connection.execute(
            "UPDATE dishes SET allergens = ? WHERE id = ?",
            (json.dumps(["profile-change-test"]), dish_id),
        )
    try:
        profile["allergens"] = ["profile-change-test"]
        assert client.put("/api/me", headers=headers, json=profile).status_code == 200
        cart = client.get("/api/cart", headers=headers).json()
        assert cart["items"][0]["audit_badges"] == ["blocked: profile-change-test"]
        updated = client.put(
            f"/api/cart/items/{dish_id}", headers=headers,
            json={"dish_id": dish_id, "quantity": 2},
        )
        assert updated.status_code == 400
        assert "profile-change-test" in updated.json()["detail"]
    finally:
        with db.db_connection() as connection:
            connection.execute(
                "UPDATE dishes SET allergens = ? WHERE id = ?",
                (old_allergens, dish_id),
            )
        profile["allergens"] = []
        client.put("/api/me", headers=headers, json=profile)


def test_order_tracking_sse_emits_status_transitions(client, monkeypatch):
    from app import tools as commerce

    headers = _eval_headers(client)
    _, _, order_id = _place_small_order(client, headers)
    with db.db_connection() as connection:
        placed_at = connection.execute(
            "SELECT placed_at FROM orders WHERE id = ?", (order_id,)
        ).fetchone()["placed_at"]
    for elapsed, expected in zip(
        (0, 15, 30, 45, 60),
        ("PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"),
    ):
        monkeypatch.setattr(commerce.time, "time", lambda: placed_at + elapsed)
        response = client.get(f"/api/orders/{order_id}", headers=headers)
        assert response.json()["status"] == expected

    events = client.get(
        f"/api/orders/{order_id}/events", headers=headers
    )
    assert events.status_code == 200
    assert "event: status" in events.text
    assert '"status": "DELIVERED"' in events.text


def test_my_usual_rebuilds_cart_and_still_waits_for_yes(client, monkeypatch):
    import app.agent

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app.agent.pending_confirmations.clear()
    headers = _eval_headers(client)
    _place_small_order(client, headers)

    usual = client.post(
        "/api/chat", headers=headers, json={"message": "mera usual"}
    )
    assert usual.status_code == 200
    assert "Reply" in usual.text
    assert client.get("/api/cart", headers=headers).json()["items"]
    assert client.get("/api/orders/current", headers=headers).json()["status"] == "PLACED"

    placed = client.post("/api/chat", headers=headers, json={"message": "yes"})
    assert "is placed" in placed.text


def test_chat_trace_events_include_tool_status_and_duration(client, monkeypatch):
    import json

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    headers = _eval_headers(client)
    response = client.post(
        "/api/chat", headers=headers, json={"message": "Idli Sambar"}
    )
    traces = [
        json.loads(frame.split("data: ", 1)[1])
        for frame in response.text.split("\n\n")
        if frame.startswith("event: trace")
    ]
    assert traces
    assert {"add_to_cart", "preview_order"} <= {trace["tool"] for trace in traces}
    assert all(trace["status"] in {"running", "completed"} for trace in traces)
    completed = [trace for trace in traces if trace["status"] == "completed"]
    assert all(isinstance(trace["duration_ms"], (int, float)) for trace in completed)
    assert all(
        any(done["call_id"] == trace["call_id"] and done["status"] == "completed" for done in completed)
        for trace in traces
    )


def test_explicit_yes_is_not_intercepted_by_gemini(client, monkeypatch):
    import app.agent

    headers = _eval_headers(client)
    user_id = client.get("/api/me", headers=headers).json()["id"]
    assert client.post(
        "/api/cart/items", headers=headers,
        json={"dish_id": "D0001", "quantity": 1},
    ).status_code == 200
    preview = client.post("/api/orders/preview", headers=headers).json()
    app.agent._pending_confirmation(user_id, preview)

    async def generic_gemini_reply():
        return "Here is a generic answer.", [], None

    monkeypatch.setattr(app.agent, "maybe_gemini_reply", generic_gemini_reply)
    try:
        response = client.post(
            "/api/chat", headers=headers, json={"message": "yes"}
        )
        assert "is placed" in _chat_text(response)
        assert client.get("/api/orders/current", headers=headers).json()["status"] == "PLACED"
    finally:
        app.agent.pending_confirmations.pop(user_id, None)


def test_chat_normalizes_common_hinglish_phrases():
    from app.agent import normalize_hinglish

    assert normalize_hinglish("kuch spicy veg 300 ke andar, jaldi") == (
        "something spicy veg under 300, fast"
    )
    assert normalize_hinglish("bina moongfali") == "no peanuts"
