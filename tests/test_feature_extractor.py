"""Unit tests for email structural and linguistic feature extraction."""

from __future__ import annotations

import pytest

from src.feature_extractor import (
    FEATURE_COLUMNS,
    extract_batch_features,
    extract_email_features,
    get_email_risk_signals,
    is_ip_url,
)


def test_is_ip_url() -> None:
    assert is_ip_url("http://192.168.1.1/login.php") is True
    assert is_ip_url("https://10.0.0.5:8080/path") is True
    assert is_ip_url("https://www.google.com/search") is False
    assert is_ip_url("http://paypal.com.verify.tk") is False


def test_extract_email_features_schema_and_types() -> None:
    subject = "URGENT: Verify your PayPal account"
    body = "Dear Customer, please login at http://192.168.1.1/paypal to update your password! <form action='post'></form>"
    sender = "security@paypal-update.xyz"

    feats = extract_email_features(subject, body, sender)

    assert list(feats.keys()) == FEATURE_COLUMNS
    assert len(feats) == 16
    assert feats["HasUrl"] == 1
    assert feats["HasIpUrl"] == 1
    assert feats["UrgencyWordCount"] >= 1
    assert feats["CredentialWordCount"] >= 1
    assert feats["SuspiciousTldCount"] == 0
    assert feats["SubjectCapsRatio"] > 0.1
    assert feats["ExclamationCount"] >= 1


def test_get_email_risk_signals_triggers() -> None:
    subject = "URGENT ACTION REQUIRED"
    body = "Your account is locked and suspended! Visit http://127.0.0.1/verify to enter your password and banking info immediately! <form action='submit'></form>"
    sender = "alert@gmail.com"

    signals = get_email_risk_signals(subject, body, sender)

    assert any("raw IP address URL" in s for s in signals)
    assert any("HTML form" in s for s in signals)
    assert any("urgency" in s.lower() for s in signals)
    assert any("free webmail" in s for s in signals)


def test_extract_clean_legitimate_email() -> None:
    subject = "Weekly project standup notes"
    body = "Hello team, let us meet tomorrow at 10 AM to discuss documentation and milestones."
    sender = "pm@company.org"

    feats = extract_email_features(subject, body, sender)
    signals = get_email_risk_signals(subject, body, sender)

    assert feats["HasIpUrl"] == 0
    assert feats["UrgencyWordCount"] == 0
    assert feats["CredentialWordCount"] == 0
    assert len(signals) == 0
