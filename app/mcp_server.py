"""Official MCP SDK server exposing the eight Twiggy commerce tools."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

import hashlib
import os
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Receive, Scope, Send

from app import db
from app.tools import (
    add_to_cart as core_add_to_cart,
    cancel_order as core_cancel_order,
    get_menu as core_get_menu,
    place_order as core_place_order,
    preview_order as core_preview_order,
    search_restaurants as core_search_restaurants,
    track_order as core_track_order,
    view_cart as core_view_cart,
)


class SearchInput(BaseModel):
    city: str | None = None
    cuisine: str | None = None
    diet: Literal["veg", "jain", "eggetarian", "nonveg"] | None = None
    max_price: int | None = Field(None, ge=0)
    min_rating: float | None = Field(None, ge=0, le=5)
    max_eta: int | None = Field(None, ge=0)


class MenuInput(BaseModel):
    restaurant_id: str


class CartInput(BaseModel):
    dish_id: str
    quantity: int = Field(1, ge=1, le=99)


class ConfirmationInput(BaseModel):
    confirmation_id: str
    high_value_confirmed: bool = False


class OrderInput(BaseModel):
    order_id: str


class RestaurantResult(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    rating: float
    is_open: bool
    eta_minutes: int
    starting_price: int
    description: str
    has_injection: bool


class SearchOutput(BaseModel):
    results: list[RestaurantResult]


class DishOutput(BaseModel):
    id: str
    restaurant_id: str
    name: str
    description: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: float


class RestaurantOutput(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    is_open: bool
    description: str


class MenuOutput(BaseModel):
    restaurant: RestaurantOutput
    menu: list[DishOutput]


class CartItemOutput(BaseModel):
    id: str
    name: str
    price: int
    prep_minutes: int
    allergens: list[str]
    veg_type: str
    jain_friendly: bool
    quantity: int
    line_total: int


class CartOutput(BaseModel):
    restaurant: str | None
    restaurant_id: str | None
    items: list[CartItemOutput]
    subtotal: int
    tax: int
    delivery_fee: int
    total: int
    eta_minutes: int


class PreviewOutput(CartOutput):
    confirmation_id: str
    expires_in_seconds: int
    requires_high_value_confirm: bool


class OrderOutput(BaseModel):
    order_id: str
    status: str
    subtotal: int
    tax: int
    delivery_fee: int
    total: int
    eta_minutes: int


class TrackingOutput(BaseModel):
    order_id: str
    status: str
    steps: list[str]
    placed_at: float
    eta_minutes: int
    total: int


class CancellationOutput(BaseModel):
    order_id: str
    status: str


mcp = FastMCP(
    "Twiggy Genie",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            host.strip()
            for host in os.getenv(
                "MCP_ALLOWED_HOSTS",
                "localhost:*,127.0.0.1:*,testserver",
            ).split(",")
            if host.strip()
        ],
        allowed_origins=[
            origin.strip()
            for origin in os.getenv(
                "MCP_ALLOWED_ORIGINS",
                "http://localhost:8000,http://127.0.0.1:8000",
            ).split(",")
            if origin.strip()
        ],
    ),
)


def resolve_bearer(ctx: Context) -> int:
    request = ctx.request_context.request
    authorization = request.headers.get("authorization", "")
    if not authorization.lower().startswith("bearer "):
        raise ValueError("Missing bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with db.db_connection() as connection:
        row = connection.execute(
            "SELECT user_id FROM sessions WHERE token_hash = ?", (token_hash,)
        ).fetchone()
    if row is None:
        raise ValueError("Invalid bearer token.")
    return int(row["user_id"])


@mcp.tool()
def search_restaurants(
    ctx: Context, filters: SearchInput = SearchInput()
) -> SearchOutput:
    user_id = resolve_bearer(ctx)
    return SearchOutput(
        results=core_search_restaurants(
            user_id,
            filters.city,
            filters.cuisine,
            filters.diet,
            filters.max_price,
            filters.min_rating,
            filters.max_eta,
        )
    )


@mcp.tool()
def get_menu(ctx: Context, request: MenuInput) -> MenuOutput:
    return MenuOutput.model_validate(
        core_get_menu(resolve_bearer(ctx), request.restaurant_id)
    )


@mcp.tool()
def add_to_cart(ctx: Context, request: CartInput) -> CartOutput:
    return CartOutput.model_validate(
        core_add_to_cart(resolve_bearer(ctx), request.dish_id, request.quantity)
    )


@mcp.tool()
def view_cart(ctx: Context) -> CartOutput:
    return CartOutput.model_validate(core_view_cart(resolve_bearer(ctx)))


@mcp.tool()
def preview_order(ctx: Context) -> PreviewOutput:
    return PreviewOutput.model_validate(core_preview_order(resolve_bearer(ctx)))


@mcp.tool()
def place_order(ctx: Context, request: ConfirmationInput) -> OrderOutput:
    return OrderOutput.model_validate(
        core_place_order(
            resolve_bearer(ctx),
            request.confirmation_id,
            request.high_value_confirmed,
        )
    )


@mcp.tool()
def track_order(ctx: Context, request: OrderInput) -> TrackingOutput:
    return TrackingOutput.model_validate(
        core_track_order(resolve_bearer(ctx), request.order_id)
    )


@mcp.tool()
def cancel_order(ctx: Context, request: OrderInput) -> CancellationOutput:
    return CancellationOutput.model_validate(
        core_cancel_order(resolve_bearer(ctx), request.order_id)
    )


class BearerMiddleware:
    """Reject MCP requests before they reach the MCP protocol handler."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = dict(scope.get("headers", []))
            authorization = headers.get(b"authorization", b"").decode("latin1")
            if not authorization.lower().startswith("bearer "):
                await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b'{\"detail\":\"Missing bearer token\"}'})
                return
            token = authorization.split(" ", 1)[1].strip()
            token_hash = hashlib.sha256(token.encode()).hexdigest()
            with db.db_connection() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM sessions WHERE token_hash = ?", (token_hash,)
                ).fetchone()
            if not exists:
                await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b'{\"detail\":\"Invalid bearer token\"}'})
                return
        await self.app(scope, receive, send)


def create_mcp_app() -> ASGIApp:
    app = mcp.streamable_http_app()
    app.add_middleware(BearerMiddleware)
    return app


@asynccontextmanager
async def mcp_lifespan(_app):
    async with mcp.session_manager.run():
        yield
