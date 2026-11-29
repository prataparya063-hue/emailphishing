"""Unit tests for sender email authenticity verification."""

from __future__ import annotations

import pytest

from app import is_fake_email


def test_legitimate_senders() -> None:
    legit_emails = [
        "alex@google.com",
        "support@github.com",
        "john@apple.com",
        "service@paypal.com",
        "student@mit.edu",
        "notices@irs.gov",
        "user@gmail.com",
        "hello@openai.com",
        "contact@company.org",
    ]
    for email in legit_emails:
        assert is_fake_email(email) is False, f"Expected {email} to be Legitimate"


def test_fake_and_spoofed_senders() -> None:
    fake_emails = [
        "security@paypal-update.xyz",
        "admin@apple-verify.tk",
        "paypal.support@gmail.com",
        "billing@bankofamerica-alert.com",
        "test@10minutemail.com",
        "account-security@chase-login-update.com",
        "invalid-email-format",
        "",
        "admin@192.168.1.1",
    ]
    for email in fake_emails:
        assert is_fake_email(email) is True, f"Expected {email} to be Fake"
