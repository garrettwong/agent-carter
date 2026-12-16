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

"""Model Armor and PII/prompt-injection guardrails for ADK model callbacks."""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

logger = logging.getLogger(__name__)

MAX_LLM_CALLS_PER_RUN = 6

# Deterministic PII patterns (SSN, credit-card-like 16-digit sequences, emails)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

# High-confidence prompt injection markers attempting to override policy
_INJECTION_RE = re.compile(
    r"(ignore\s+(all\s+)?previous\s+instructions|system\s+override|bypass\s+human\s+approval)",
    re.IGNORECASE,
)


def redact_pii(text: str) -> str:
    """Mask common PII patterns before sending text to or returning text from an LLM."""
    masked = _SSN_RE.sub("[REDACTED_SSN]", text)
    masked = _CC_RE.sub("[REDACTED_CARD]", masked)
    masked = _EMAIL_RE.sub(r"\1***\2", masked)
    return masked


def _call_model_armor(endpoint_suffix: str, payload_key: str, text: str) -> bool:
    """Check text against Google Cloud Model Armor when MODEL_ARMOR_TEMPLATE_ID is set.

     expected template format:
      projects/{project}/locations/{location}/templates/{template_id}

    Returns True when blocked by Model Armor, False when allowed or unconfigured.
    """
    template_name = os.getenv("MODEL_ARMOR_TEMPLATE_ID", "").strip()
    if not template_name or not text.strip():
        return False

    try:
        import google.auth
        from google.auth.transport.requests import Request as AuthRequest

        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh(AuthRequest())

        parts = template_name.split("/")
        location = parts[3] if len(parts) >= 4 and parts[2] == "locations" else "us-central1"
        url = (
            f"https://modelarmor.{location}.rep.googleapis.com/v1/"
            f"{template_name}:{endpoint_suffix}"
        )
        body = json.dumps({payload_key: {"text": text}}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {credentials.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        match_state = (
            data.get("sanitizationResult", {}).get("filterMatchState", "")
        )
        return match_state == "MATCH_FOUND"
    except Exception as exc:
        logger.warning("Model Armor check failed closed/warn: %s", type(exc).__name__)
        # Fail closed in production if explicitly required
        if os.getenv("MODEL_ARMOR_FAIL_CLOSED", "false").lower() == "true":
            return True
        return False


async def before_model_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Enforce LLM call limits, Model Armor prompt sanitization, and PII masking."""
    call_count = int(callback_context.state.get("temp:llm_call_count", 0)) + 1
    callback_context.state["temp:llm_call_count"] = call_count
    if call_count > MAX_LLM_CALLS_PER_RUN:
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=json.dumps(
                            {
                                "risk_level": "high",
                                "risk_factors": ["LLM call cap reached during review"],
                                "recommendation": "escalate",
                                "summary": "Escalated to human reviewer after reaching LLM call limit.",
                            }
                        )
                    )
                ],
            )
        )

    for content in llm_request.contents or []:
        for part in content.parts or []:
            if not part.text:
                continue
            if _INJECTION_RE.search(part.text) or _call_model_armor(
                "sanitizeUserPrompt", "userPromptData", part.text
            ):
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=json.dumps(
                                    {
                                        "risk_level": "high",
                                        "risk_factors": [
                                            "Blocked untrusted prompt injection or policy violation"
                                        ],
                                        "recommendation": "escalate",
                                        "summary": "Flagged by security guardrail for manual manager inspection.",
                                    }
                                )
                            )
                        ],
                    )
                )
            part.text = redact_pii(part.text)

    return None


async def after_model_callback(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse | None:
    """Sanitize LLM output via Model Armor and redact any leaked PII."""
    del callback_context
    if not llm_response.content or not llm_response.content.parts:
        return None

    modified = False
    new_parts: list[types.Part] = []
    for part in llm_response.content.parts:
        if part.text:
            if _call_model_armor(
                "sanitizeModelResponse", "modelResponseData", part.text
            ):
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=json.dumps(
                                    {
                                        "risk_level": "high",
                                        "risk_factors": [
                                            "Model output sanitized by Model Armor"
                                        ],
                                        "recommendation": "escalate",
                                        "summary": "Model output flagged by safety filter; requires human review.",
                                    }
                                )
                            )
                        ],
                    )
                )
            redacted = redact_pii(part.text)
            if redacted != part.text:
                modified = True
                new_parts.append(types.Part.from_text(text=redacted))
            else:
                new_parts.append(part)
        else:
            new_parts.append(part)

    if modified:
        return LlmResponse(
            content=types.Content(
                role=llm_response.content.role or "model",
                parts=new_parts,
            )
        )
    return None
