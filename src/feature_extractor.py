"""Optimized deterministic email lexical, structural, and linguistic feature extraction.

Combines high-signal, non-redundant threat indicators (pruned of zero-variance
and collinear features) with TF-IDF text representations. Features vectorized
batch extraction for high-throughput training and sub-millisecond live inference.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack, spmatrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

# Precompiled threat intelligence vocabularies
URGENCY_WORDS: tuple[str, ...] = (
    "urgent",
    "immediately",
    "action required",
    "suspended",
    "suspension",
    "expire",
    "expiration",
    "terminated",
    "warning",
    "alert",
    "locked",
    "compromised",
    "threat",
    "unauthorized",
    "attention",
    "restrict",
    "deadline",
    "48 hours",
    "24 hours",
)

FINANCIAL_WORDS: tuple[str, ...] = (
    "bank",
    "invoice",
    "wire",
    "transfer",
    "payment",
    "account",
    "fund",
    "funds",
    "dollar",
    "dollars",
    "claim",
    "prize",
    "lottery",
    "reward",
    "million",
    "billion",
    "beneficiary",
    "inheritance",
    "deposit",
    "compensation",
    "refund",
)

CREDENTIAL_WORDS: tuple[str, ...] = (
    "password",
    "credentials",
    "credential",
    "login",
    "signin",
    "log in",
    "sign in",
    "security update",
    "reset",
    "authenticate",
    "verify",
    "verification",
    "validate",
    "identity",
    "ssn",
    "social security",
    "pin",
    "security code",
    "re-activate",
)

SUSPICIOUS_TLDS: tuple[str, ...] = (
    ".xyz",
    ".top",
    ".tk",
    ".ml",
    ".ga",
    ".cf",
    ".gq",
    ".cc",
    ".club",
    ".work",
    ".stream",
    ".men",
    ".date",
    ".faith",
    ".bid",
    ".racing",
    ".kim",
    ".click",
)

FREE_MAIL_DOMAINS: tuple[str, ...] = (
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "aol.com",
    "mail.ru",
    "yandex.com",
    "protonmail.com",
)

# Precompiled regular expressions for speed
_RE_URL = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_HTML_FORM = re.compile(r"<(form|input|button|action=)", re.IGNORECASE)
_RE_IP_HOST = re.compile(r"^https?://(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})", re.IGNORECASE)

_URGENCY_PATTERN = re.compile(r"\b(" + "|".join(re.escape(w) for w in URGENCY_WORDS) + r")\b", re.IGNORECASE)
_FINANCIAL_PATTERN = re.compile(r"\b(" + "|".join(re.escape(w) for w in FINANCIAL_WORDS) + r")\b", re.IGNORECASE)
_CREDENTIAL_PATTERN = re.compile(r"\b(" + "|".join(re.escape(w) for w in CREDENTIAL_WORDS) + r")\b", re.IGNORECASE)

# 16 Optimized, non-collinear features (removed zero-variance HasHtmlForm and collinear BodyLength & SubjectWordCount)
FEATURE_COLUMNS: list[str] = [
    "SubjectLength",
    "BodyWordCount",
    "SubjectCapsRatio",
    "BodyCapsRatio",
    "ExclamationCount",
    "QuestionCount",
    "DollarCount",
    "UrgencyWordCount",
    "FinancialWordCount",
    "CredentialWordCount",
    "UrlCount",
    "HasUrl",
    "HasIpUrl",
    "HtmlTagCount",
    "SuspiciousTldCount",
    "SenderIsFreeMail",
]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "SubjectLength": "Total character length of email subject line",
    "BodyWordCount": "Information token count in email body (collinearity-pruned)",
    "SubjectCapsRatio": "Proportion of capital letters in subject line (urgency indicator)",
    "BodyCapsRatio": "Proportion of capital letters in email body",
    "ExclamationCount": "Frequency of exclamation marks '!' across subject & body",
    "QuestionCount": "Frequency of question marks '?' across subject & body",
    "DollarCount": "Count of currency symbols '$' across subject & body",
    "UrgencyWordCount": "Count of psychological urgency triggers ('urgent', 'suspended', 'immediate')",
    "FinancialWordCount": "Count of monetary scam triggers ('bank', 'wire', 'transfer', 'prize')",
    "CredentialWordCount": "Count of credential harvesting targets ('password', 'login', 'verify')",
    "UrlCount": "Total number of hyperlink URLs found in the email",
    "HasUrl": "Binary indicator for presence of one or more clickable links",
    "HasIpUrl": "Binary flag indicating embedded URL points directly to raw IP address",
    "HtmlTagCount": "Count of HTML/DOM tags embedded in raw email body",
    "SuspiciousTldCount": "Count of URLs hosted on suspicious top-level domains (.xyz, .tk, .top)",
    "SenderIsFreeMail": "Binary flag if sender uses public free webmail (gmail/yahoo) for official alerts",
}


def clean_text_field(val: Any) -> str:
    """Normalize null or malformed fields to safe strings."""
    if val is None or pd.isna(val):
        return ""
    return str(val)


def is_ip_url(url: str) -> bool:
    """Check if URL points to a raw IPv4 address."""
    clean = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    host = clean.split("/")[0].split(":")[0]
    return bool(re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", host))


def extract_email_features(
    subject: str,
    body: str,
    sender: str = "",
    urls_field: Any = None,
) -> dict[str, float | int]:
    """Extract the 16 optimized non-redundant structural/linguistic features."""
    subj = clean_text_field(subject)
    bdy = clean_text_field(body)
    snd = clean_text_field(sender)

    subj_len = len(subj)
    bdy_words = len(bdy.split())

    subj_caps = sum(1 for ch in subj if ch.isupper()) / max(1, subj_len)
    bdy_caps = sum(1 for ch in bdy if ch.isupper()) / max(1, len(bdy))

    full_text = f"{subj}\n{bdy}"

    exclamations = full_text.count("!")
    questions = full_text.count("?")
    dollars = full_text.count("$")

    urgency_cnt = len(_URGENCY_PATTERN.findall(full_text))
    financial_cnt = len(_FINANCIAL_PATTERN.findall(full_text))
    credential_cnt = len(_CREDENTIAL_PATTERN.findall(full_text))

    found_urls = _RE_URL.findall(full_text)
    if urls_field is not None and not pd.isna(urls_field):
        try:
            extra_count = int(urls_field)
            url_count = max(len(found_urls), extra_count)
        except (ValueError, TypeError):
            url_count = len(found_urls)
    else:
        url_count = len(found_urls)

    has_url = int(url_count > 0)
    has_ip = int(any(is_ip_url(u) for u in found_urls))

    html_tags = len(_RE_HTML_TAG.findall(bdy))

    suspicious_tld_cnt = sum(
        1 for u in found_urls if any(tld in u.lower() for tld in SUSPICIOUS_TLDS)
    )

    sender_lower = snd.lower()
    is_freemail = int(any(domain in sender_lower for domain in FREE_MAIL_DOMAINS))

    return {
        "SubjectLength": subj_len,
        "BodyWordCount": bdy_words,
        "SubjectCapsRatio": round(subj_caps, 4),
        "BodyCapsRatio": round(bdy_caps, 4),
        "ExclamationCount": exclamations,
        "QuestionCount": questions,
        "DollarCount": dollars,
        "UrgencyWordCount": urgency_cnt,
        "FinancialWordCount": financial_cnt,
        "CredentialWordCount": credential_cnt,
        "UrlCount": url_count,
        "HasUrl": has_url,
        "HasIpUrl": has_ip,
        "HtmlTagCount": html_tags,
        "SuspiciousTldCount": suspicious_tld_cnt,
        "SenderIsFreeMail": is_freemail,
    }


def extract_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """High-speed vectorized batch extraction of the 16 optimized features."""
    subjs = df["subject"].fillna("").astype(str)
    bodies = df["body"].fillna("").astype(str)
    senders = df["sender"].fillna("").astype(str) if "sender" in df.columns else pd.Series([""] * len(df))
    urls_col = df["urls"] if "urls" in df.columns else pd.Series([0] * len(df))

    # Fast list comprehension pipelines
    subj_list = subjs.tolist()
    body_list = bodies.tolist()
    sender_list = senders.tolist()
    urls_list = urls_col.tolist()

    records: list[dict[str, float | int]] = []
    for s, b, snd, u in zip(subj_list, body_list, sender_list, urls_list):
        records.append(extract_email_features(s, b, snd, u))

    return pd.DataFrame(records, columns=FEATURE_COLUMNS, index=df.index)


def get_email_risk_signals(subject: str, body: str, sender: str = "") -> list[str]:
    """Generate explainable threat reason signals triggered by email contents."""
    feats = extract_email_features(subject, body, sender)
    signals: list[str] = []

    if feats["HasIpUrl"]:
        signals.append("Contains raw IP address URL (e.g. http://192.168.x.x) bypassing domain validation")
    if _RE_HTML_FORM.search(body):
        signals.append("Contains embedded HTML form/input tags designed to harvest credentials")
    if feats["SuspiciousTldCount"] > 0:
        signals.append(f"Contains {feats['SuspiciousTldCount']} link(s) hosted on high-risk TLDs (.xyz, .tk, .top)")
    if feats["CredentialWordCount"] >= 2:
        signals.append(f"Repeated credential verification/login keywords ({feats['CredentialWordCount']} occurrences)")
    if feats["UrgencyWordCount"] >= 2:
        signals.append(f"Urgent psychological coercion detected ({feats['UrgencyWordCount']} urgency triggers)")
    if feats["FinancialWordCount"] >= 3:
        signals.append(f"High-frequency financial/wire scam keywords ({feats['FinancialWordCount']} terms)")
    if feats["SubjectCapsRatio"] > 0.35 and feats["SubjectLength"] > 10:
        signals.append(f"Aggressive ALL-CAPS subject line ({feats['SubjectCapsRatio']:.0%} uppercase)")
    if feats["ExclamationCount"] >= 4:
        signals.append(f"Excessive exclamation marks ({feats['ExclamationCount']} '!') used to induce panic")
    if feats["SenderIsFreeMail"] and (feats["CredentialWordCount"] > 0 or feats["UrgencyWordCount"] > 0):
        signals.append("Sender uses free webmail (gmail/yahoo) while communicating security/account alerts")
    if feats["DollarCount"] >= 3:
        signals.append(f"Multiple currency/money symbols ({feats['DollarCount']} '$')")

    return signals


class HybridEmailVectorizer(BaseEstimator, TransformerMixin):
    """Combines TF-IDF text representations with scaled non-redundant structural features."""

    def __init__(self, max_features: int = 2500, ngram_range: tuple[int, int] = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words="english",
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()

    def fit(self, X: pd.DataFrame, y: Any = None) -> HybridEmailVectorizer:
        text_series = X["subject"].fillna("") + " " + X["body"].fillna("")
        self.tfidf.fit(text_series)
        tab_feats = extract_batch_features(X)
        self.scaler.fit(tab_feats)
        return self

    def transform(self, X: pd.DataFrame) -> spmatrix:
        text_series = X["subject"].fillna("") + " " + X["body"].fillna("")
        X_text = self.tfidf.transform(text_series)
        tab_feats = extract_batch_features(X)
        X_tab = self.scaler.transform(tab_feats)
        return hstack([X_text, X_tab], format="csr")
