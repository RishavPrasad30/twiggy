# Twiggy Genie Architecture

## Simple diagram

```text
Browser / MCP client
       | Bearer token + optional audio
       v
FastAPI REST + chat + voice endpoints ---- /mcp mounted MCP server
       |             |                  |
       |             +--> Gemini       |
       +------------ shared core tools-+
                         |
                         v
                 guardrails.py
                         |
                         v
                 SQLite (WAL)
```

The web UI, REST routes, MCP tools, and chat agent all call the same functions in `app/tools.py`. Gemini automatic function calling exposes those same eight operations to the model; transport handles protocol concerns, while Python owns food safety and commerce invariants.

## Database overview

- `users`: login, profile, diet, allergen JSON, city, and default budget
- `sessions`: bearer token hash to exactly one user ID
- `restaurants`: dataset metadata plus raw and sanitized descriptions
- `dishes`: menu, diet type, Jain flag, allergens, price, prep, and rating
- `carts` / `cart_items`: one cart row per user and one quantity row per dish
- `confirmations`: short-lived, unused snapshot hash tied to one user
- `orders`: immutable snapshot, quote, status, placed time, and ETA
- `user_preferences`: per-user favorite restaurant, latest order's dish snapshot, spice note, and diet note

Foreign keys enforce ownership, and each mutation retrieves the user from the bearer session rather than trusting a user ID from request text.

## Confirmation IDs

`preview_order` creates a random confirmation ID, stores its SHA-256 cart snapshot hash, owner, and five-minute expiry in SQLite. `place_order` does not trust the model to validate anything: it requires a matching, unused, unexpired row for the current user and current cart. This keeps confirmation state in code and data, so prompt text cannot forge or reuse it.

An order over ₹2,000 also stores `high_value=1`. The API/agent requires a second explicit confirmation.

## How the agent decides

- One clear dish name or nearby match: call `search_restaurants`/menu data and `add_to_cart`, then `preview_order`.
- “Something nice” or other broad requests: ask one concise question for cuisine and budget.
- “Make it two”: update the existing cart quantity.
- Allergen/diet conflict: refuse or return the safest alternative; never mutate.
- “Yes”: preview and wait; high-value cart: require a second “yes, confirm high value.”
- Every placement: preview, show readable cart, wait for explicit confirmation, then call `place_order`.

The UI receives Server-Sent Events containing assistant text and a collapsible tool-call trace.

## Added feature trade-offs

- Usual-order memory is a compact SQLite summary, not chat-history retrieval. The most recent order is kept separately from the frequency-based favorite restaurant so they cannot accidentally be mixed. Repeating a usual order verifies every saved dish again, checks current allergens and diet, confirms the restaurant is open, refuses to overwrite an existing cart, creates a fresh preview, and still waits for a new confirmation.
- Genie streams SSE trace events with a shared call ID, status, and measured duration. Gemini callbacks report live running/completed/blocked events; deterministic local actions report a measured completion. Reply text is delivered as small SSE chunks. All eight MCP tool names and their input schemas remain unchanged.
- Order tracking emits only status changes from an authenticated SSE endpoint. The endpoint uses `track_order`, so the existing time-based simulator remains the single source of progression; browsers fall back to the authenticated REST tracking route if streaming fails.
- Hinglish normalization is deliberately small and phrase-based (for example, `300 ke andar` becomes `under 300`). It does not infer or relax allergy/diet rules. Voice uses `MediaRecorder` in the browser and an authenticated `/api/voice/transcribe` route with Gemini, rather than relying on browser speech-recognition services. Short cumulative audio snapshots produce live transcript updates, then a final update when recording stops. Audio is buffered only during processing and sent to Google; Twiggy does not retain it. This works across modern browsers with microphone recording support, but still requires HTTPS or localhost, microphone permission, and a configured Gemini API key. Re-sending cumulative snapshots trades extra API usage for a simple live transcript.
- Cart badges are presentation hints only. Python guardrails remain authoritative; blocked actions return a clear reason, and saved orders never bypass those checks.
- MCP Streamable HTTP keeps DNS-rebinding checks enabled and uses a separate explicit origin allowlist for browser clients. Local origins are the only defaults; deployments must set their own allowed host patterns and exact site origins. Bearer authentication is still checked on every request.
- Deployment stays a single FastAPI process with SQLite on a persistent mounted volume. This avoids new infrastructure, but horizontal replicas need a shared transactional database rather than separate SQLite files.
