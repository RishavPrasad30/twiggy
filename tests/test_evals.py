import json

import httpx

from evals.run_evals import _response_text


def test_eval_counts_running_and_completed_trace_as_one_tool_call():
    response = httpx.Response(
        200,
        text=(
            'event: trace\ndata: {"tool":"view_cart","call_id":"c1","status":"running"}\n\n'
            'event: trace\ndata: {"tool":"view_cart","call_id":"c1","status":"completed"}\n\n'
            f"event: token\ndata: {json.dumps('Order exceeds ₹2,')}\n\n"
            f"event: token\ndata: {json.dumps('000.')}\n\n"
        ),
    )

    text, calls = _response_text(response)

    assert text == "Order exceeds ₹2,000."
    assert calls == 1
