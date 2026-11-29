"""Ultra-minimal Streamlit web application for checking sender email authenticity.

Provides exclusively a single input field for the sender email and a clear
verdict output indicating whether it is Fake or Legitimate, with zero unnecessary data.
"""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

# Legitimate enterprise, governmental, and institutional domains
OFFICIAL_DOMAINS: dict[str, set[str]] = {
    "paypal": {"paypal.com"},
    "apple": {"apple.com", "icloud.com"},
    "amazon": {"amazon.com", "amazon.co.uk", "amazon.in", "amazon.de", "amazon.ca", "amazon.fr"},
    "google": {"google.com", "gmail.com"},
    "microsoft": {"microsoft.com", "outlook.com", "live.com", "hotmail.com", "msn.com", "office.com"},
    "netflix": {"netflix.com"},
    "bankofamerica": {"bankofamerica.com"},
    "chase": {"chase.com", "jpmorganchase.com"},
    "wellsfargo": {"wellsfargo.com"},
    "citi": {"citi.com", "citibank.com"},
    "irs": {"irs.gov"},
    "facebook": {"facebook.com", "fb.com", "meta.com"},
    "instagram": {"instagram.com"},
    "twitter": {"twitter.com", "x.com"},
    "linkedin": {"linkedin.com"},
    "github": {"github.com"},
    "openai": {"openai.com"},
    "stripe": {"stripe.com"},
    "dropbox": {"dropbox.com"},
    "adobe": {"adobe.com"},
    "ebay": {"ebay.com"},
}

# High-risk top-level domains commonly abused in phishing campaigns
SUSPICIOUS_TLDS: set[str] = {
    ".xyz",
    ".top",
    ".tk",
    ".ml",
    ".ga",
    ".cf",
    ".gq",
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
    ".party",
    ".cc",
    ".buzz",
    ".icu",
    ".cam",
    ".sbs",
    ".rest",
}

# Temporary throwaway disposable email service domains
DISPOSABLE_DOMAINS: set[str] = {
    "tempmail.com",
    "10minutemail.com",
    "guerrillamail.com",
    "mailinator.com",
    "throwawaymail.com",
    "yopmail.com",
    "sharklasers.com",
    "dispostable.com",
    "temp-mail.org",
    "trashmail.com",
}

# Free public webmail providers
FREE_MAIL_DOMAINS: set[str] = {
    "gmail.com",
    "yahoo.com",
    "hotmail.com",
    "outlook.com",
    "aol.com",
    "mail.ru",
}


def is_fake_email(raw_sender: str) -> bool:
    """Evaluate whether a sender email address is Fake or Legitimate."""
    clean = raw_sender.strip().lower()
    if not clean:
        return True

    # Validate standard email structure: username@domain.tld
    match = re.search(r"[\w\.-]+@([\w\.-]+\.[a-zA-Z]{2,})", clean)
    if not match:
        return True

    domain = match.group(1).lower()
    user = clean[: match.start(1) - 1].split()[-1] if match.start(1) > 1 else ""

    # Check 1: Raw IP address domain
    if re.match(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$", domain):
        return True

    # Check 2: Disposable/temporary email domain
    if domain in DISPOSABLE_DOMAINS:
        return True

    # Check 3: High-risk suspicious top-level domain
    for tld in SUSPICIOUS_TLDS:
        if domain.endswith(tld):
            return True

    # Check 4: Brand impersonation & spoofing
    for brand, legit_domains in OFFICIAL_DOMAINS.items():
        if brand in domain:
            if not any(domain == d or domain.endswith("." + d) for d in legit_domains):
                return True
        if brand in user and domain in FREE_MAIL_DOMAINS:
            return True

    # Check 5: Deceptive domain structure (excessive hyphens)
    if domain.count("-") >= 2:
        return True

    return False


def main() -> None:
    st.set_page_config(
        page_title="Sender Email Verifier",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("🛡️ Sender Email Verifier")

    sender_input = st.text_input(
        "Sender Email",
        placeholder="Enter sender email (e.g., alex@google.com)",
    )

    if st.button("Check Email", type="primary", use_container_width=True):
        if not sender_input.strip():
            st.warning("Please enter a sender email address.")
        else:
            if is_fake_email(sender_input):
                st.error("## 🚨 Fake")
            else:
                st.success("## ✅ Legitimate")


if __name__ == "__main__":
    main()
