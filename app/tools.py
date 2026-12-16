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

"""Validated tools and in-memory audit ledger for the Ambient Expense Agent."""

from __future__ import annotations

import json
import math
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

# In-memory ledger for local prototype state (keyed by expense_id).
EXPENSE_LEDGER: dict[str, dict[str, object]] = {}

_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def mask_identifier(value: str) -> str:
    """Mask email addresses or employee identifiers before logging or persistence."""
    cleaned = value.strip()
    if not cleaned:
        return "unknown"
    if "@" in cleaned:
        return _EMAIL_RE.sub(r"\1***\3", cleaned)
    return cleaned


class ExpenseAlertInput(BaseModel):
    """Validated input schema for emit_expense_alert."""

    expense_id: str = Field(min_length=1, max_length=128)
    submitter: str = Field(min_length=1, max_length=128)
    amount: float = Field(gt=0, le=1_000_000)
    category: str = Field(min_length=1, max_length=64)
    risk_summary: str = Field(min_length=1, max_length=1000)


class ExpenseDecisionInput(BaseModel):
    """Validated input schema for record_expense_decision."""

    expense_id: str = Field(min_length=1, max_length=128)
    submitter: str = Field(min_length=1, max_length=128)
    amount: float = Field(gt=0, le=1_000_000)
    category: str = Field(min_length=1, max_length=64)
    decision: Literal["approved", "rejected"]
    approval_mode: Literal["auto_approve", "human_review"]
    reviewer_note: str = Field(default="", max_length=1000)


def emit_expense_alert(
    expense_id: str,
    submitter: str,
    amount: float,
    category: str,
    risk_summary: str,
) -> dict[str, object]:
    """Emit a structured review alert log for a high-value expense (>= $100).

    Args:
        expense_id: Unique identifier of the expense claim.
        submitter: Identifier of the employee who submitted the claim.
        amount: Expense amount in USD.
        category: Expense category (e.g., travel, meals, equipment).
        risk_summary: Brief explanation of why the expense needs human review.

    Returns:
        A status dictionary confirming the alert or describing a validation error.
    """
    if math.isnan(amount) or math.isinf(amount):
        return {
            "status": "error",
            "message": "Amount must be a finite positive number.",
        }
    try:
        validated = ExpenseAlertInput(
            expense_id=expense_id.strip(),
            submitter=submitter.strip(),
            amount=amount,
            category=category.strip(),
            risk_summary=risk_summary.strip(),
        )
    except ValidationError as exc:
        return {
            "status": "error",
            "message": f"Invalid alert parameters: {exc.errors()[0]['msg']}",
        }

    masked_submitter = mask_identifier(validated.submitter)
    log_entry = {
        "severity": "WARNING",
        "alert_type": "expense_review",
        "expense_id": validated.expense_id,
        "submitter": masked_submitter,
        "amount": round(validated.amount, 2),
        "category": validated.category,
        "risk_summary": validated.risk_summary,
        "message": (
            f"Expense review alert [{validated.expense_id}]: "
            f"${validated.amount:.2f} ({validated.category}) from {masked_submitter} "
            f"— {validated.risk_summary}"
        ),
    }
    print(json.dumps(log_entry), flush=True)
    return {
        "status": "alert_emitted",
        "expense_id": validated.expense_id,
        "submitter": masked_submitter,
        "amount": round(validated.amount, 2),
    }


def record_expense_decision(
    expense_id: str,
    submitter: str,
    amount: float,
    category: str,
    decision: str,
    approval_mode: str = "auto_approve",
    reviewer_note: str = "",
) -> dict[str, object]:
    """Record an expense approval or rejection in the ledger and audit log.

    Args:
        expense_id: Unique identifier of the expense claim.
        submitter: Identifier of the employee who submitted the claim.
        amount: Expense amount in USD.
        category: Expense category.
        decision: Either 'approved' or 'rejected'.
        approval_mode: Either 'auto_approve' or 'human_review'.
        reviewer_note: Optional audit note explaining the decision.

    Returns:
        A dictionary containing the persisted ledger record or an error message.
    """
    if math.isnan(amount) or math.isinf(amount):
        return {
            "status": "error",
            "message": "Amount must be a finite positive number.",
        }
    try:
        validated = ExpenseDecisionInput(
            expense_id=expense_id.strip(),
            submitter=submitter.strip(),
            amount=amount,
            category=category.strip(),
            decision=decision.strip().lower(),  # type: ignore[arg-type]
            approval_mode=approval_mode.strip().lower(),  # type: ignore[arg-type]
            reviewer_note=reviewer_note.strip(),
        )
    except ValidationError as exc:
        return {
            "status": "error",
            "message": f"Invalid decision parameters: {exc.errors()[0]['msg']}",
        }

    masked_submitter = mask_identifier(validated.submitter)
    record: dict[str, object] = {
        "expense_id": validated.expense_id,
        "submitter": masked_submitter,
        "amount": round(validated.amount, 2),
        "category": validated.category,
        "decision": validated.decision,
        "approval_mode": validated.approval_mode,
        "reviewer_note": validated.reviewer_note,
    }
    EXPENSE_LEDGER[validated.expense_id] = record

    log_entry = {
        "severity": "INFO" if validated.decision == "approved" else "WARNING",
        "event_type": "expense_decision",
        **record,
        "message": (
            f"Expense {validated.expense_id} (${validated.amount:.2f}) "
            f"{validated.decision} via {validated.approval_mode}"
        ),
    }
    print(json.dumps(log_entry), flush=True)
    return {"status": validated.decision, "record": record}


def lookup_expense_status(expense_id: str) -> dict[str, object]:
    """Look up the recorded decision status for an expense claim by ID.

    Args:
        expense_id: Unique identifier of the expense claim to look up.

    Returns:
        The recorded ledger entry, or a structured not_found / error dictionary.
    """
    cleaned_id = expense_id.strip()
    if not cleaned_id:
        return {
            "status": "error",
            "message": "expense_id is empty; provide a valid expense ID.",
        }
    record = EXPENSE_LEDGER.get(cleaned_id)
    if record is None:
        return {
            "status": "not_found",
            "message": f"No recorded decision found for expense_id '{cleaned_id}'.",
        }
    return {"status": "success", "record": record}
