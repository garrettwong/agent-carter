# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the ADK 2.0 Ambient Expense Agent workflow, tools, and guardrails."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncGenerator

import httpx
import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.workflow import Workflow
from google.genai import types

from app.agent import app as adk_app
from app.agent import review_agent, root_agent
from app.fast_api_app import app as fastapi_app
from app.guardrails import redact_pii
from app.tools import (
    EXPENSE_LEDGER,
    emit_expense_alert,
    lookup_expense_status,
    mask_identifier,
    record_expense_decision,
)


async def _mock_generate_content_async(
    self: BaseLlm,
    llm_request: LlmRequest,
    stream: bool = False,
) -> AsyncGenerator[LlmResponse, None]:
    """Deterministic canned LLM review response for offline unit testing."""
    del self, llm_request, stream
    review_json = json.dumps(
        {
            "risk_level": "medium",
            "risk_factors": ["Amount exceeds $100 threshold"],
            "recommendation": "approve",
            "summary": "Claim exceeds $100 threshold; routed for manager approval.",
        }
    )
    yield LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=review_json)],
        ),
        partial=False,
        turn_complete=True,
    )


@pytest.fixture(autouse=True)
def reset_ledger_and_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear in-memory ledger and patch Gemini so unit tests never assert on live LLM calls."""
    EXPENSE_LEDGER.clear()
    monkeypatch.setattr(Gemini, "generate_content_async", _mock_generate_content_async)
    monkeypatch.setattr(BaseLlm, "generate_content_async", _mock_generate_content_async)


def test_workflow_structure() -> None:
    """Verify root_agent is an ADK 2.0 Workflow with auto_approve and review_agent."""
    assert isinstance(root_agent, Workflow)
    assert root_agent.name == "expense_agent"
    assert review_agent.name == "review_agent"
    assert adk_app.resumability_config is not None
    assert adk_app.resumability_config.is_resumable is True


@pytest.mark.asyncio
@pytest.mark.parametrize("amount", [24.50, 99.99])
async def test_auto_approve_under_100(amount: float) -> None:
    """Expenses strictly under $100 are instantly approved by auto_approve without pausing."""
    runner = InMemoryRunner(app=adk_app)
    session = await runner.session_service.create_session(app_name="app", user_id="u1")

    claim = {
        "expense_id": f"EXP-{int(amount * 100)}",
        "amount": amount,
        "submitter": "emp-01",
        "category": "meals",
        "description": "Team lunch",
        "date": "2026-12-16",
    }
    outputs: list[dict[str, object]] = []
    interrupts: list[str] = []

    async for ev in runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=json.dumps(claim))]
        ),
    ):
        if isinstance(ev.output, dict):
            outputs.append(ev.output)
        if ev.content and ev.content.parts:
            for part in ev.content.parts:
                if part.function_call and part.function_call.name == "adk_request_input":
                    interrupts.append(part.function_call.id or "")

    assert interrupts == []
    final_output = outputs[-1]
    assert final_output["status"] == "approved"
    assert final_output["approval_mode"] == "auto_approve"
    assert EXPENSE_LEDGER[claim["expense_id"]]["decision"] == "approved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("amount", "decision_input", "expected_status"),
    [
        (100.00, {"decision": "approve"}, "approved"),
        (275.00, {"decision": "reject", "note": "Missing receipt"}, "rejected"),
    ],
)
async def test_review_agent_pauses_with_request_input_and_resumes(
    amount: float,
    decision_input: dict[str, str],
    expected_status: str,
) -> None:
    """Expenses >= $100 route to review_agent, pause via RequestInput, and resume cleanly."""
    runner = InMemoryRunner(app=adk_app)
    session = await runner.session_service.create_session(app_name="app", user_id="u2")

    exp_id = f"EXP-{int(amount)}"
    claim = {
        "expense_id": exp_id,
        "amount": amount,
        "submitter": "emp-02",
        "category": "travel",
        "description": "Regional rail fare",
        "date": "2026-12-16",
    }

    interrupt_id: str | None = None
    async for ev in runner.run_async(
        user_id="u2",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part.from_text(text=json.dumps(claim))]
        ),
    ):
        if ev.content and ev.content.parts:
            for part in ev.content.parts:
                if part.function_call and part.function_call.name == "adk_request_input":
                    interrupt_id = part.function_call.id

    assert interrupt_id == f"approve_{exp_id}"
    assert exp_id not in EXPENSE_LEDGER  # Must not be approved prior to human response

    resume_outputs: list[dict[str, object]] = []
    async for ev in runner.run_async(
        user_id="u2",
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=interrupt_id,
                        name="adk_request_input",
                        response={"result": json.dumps(decision_input)},
                    )
                )
            ],
        ),
    ):
        if isinstance(ev.output, dict):
            resume_outputs.append(ev.output)

    final_output = resume_outputs[-1]
    assert final_output["status"] == expected_status
    assert final_output["approval_mode"] == "human_review"
    assert EXPENSE_LEDGER[exp_id]["decision"] == expected_status


@pytest.mark.asyncio
async def test_pubsub_trigger_and_subscription_normalization() -> None:
    """Pub/Sub trigger decodes base64 expense data and normalizes subscription user_id."""
    encoded = base64.b64encode(
        json.dumps(
            {
                "expense_id": "EXP-PUBSUB-1",
                "amount": 42.00,
                "submitter": "emp-03",
                "category": "supplies",
                "description": "Notebook",
                "date": "2026-12-16",
            }
        ).encode("utf-8")
    ).decode("utf-8")

    payload = {
        "message": {"data": encoded, "attributes": {"source": "unit-test"}},
        "subscription": "projects/demo-project/subscriptions/expense-sub",
    }

    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        resp = await client.post("/apps/app/trigger/pubsub", json=payload)
        assert resp.status_code == 200
        assert EXPENSE_LEDGER["EXP-PUBSUB-1"]["decision"] == "approved"

        sessions_resp = await client.get("/apps/app/users/expense-sub/sessions")
        assert sessions_resp.status_code == 200
        assert len(sessions_resp.json()) >= 1


def test_tools_error_handling_and_pii_masking() -> None:
    """Tools return structured error dicts on bad input and mask PII identifiers."""
    assert mask_identifier("user@example.com") == "u***@example.com"
    assert "[REDACTED_SSN]" in redact_pii("SSN 123-45-6789")

    bad_alert = emit_expense_alert("", "emp-1", -10.0, "meals", "bad")
    assert bad_alert["status"] == "error"

    bad_decision = record_expense_decision(
        "EXP-1", "emp-1", 50.0, "meals", "invalid_choice"
    )
    assert bad_decision["status"] == "error"

    missing = lookup_expense_status("EXP-DOES-NOT-EXIST")
    assert missing["status"] == "not_found"

    empty_lookup = lookup_expense_status("   ")
    assert empty_lookup["status"] == "error"
