"""Redact structured PII from a question before it leaves the machine.

The API calls in rag.py send the user's question text to Mistral (for
embedding, judging, and answering). On a privacy-law tool, people paste real
personal data into questions -- an email, an IBAN, a card number. This strips
those patterns out locally, before any network call, so they never reach a
third-party API.

This catches structured, pattern-matchable PII only: email addresses, IBANs,
card numbers, IPv4 and IPv6 addresses. It does NOT catch freeform identifiers like
names or addresses -- that needs NER, not regex (e.g. Microsoft Presidio),
which pulls in ML models too heavy for this deployment's memory budget. Don't
oversell this as "anonymization" -- it's a narrow, honest first layer.
"""

import re
from ipaddress import IPv6Address

# Validate candidates with the standard library so times and legal references
# containing colons aren't mistaken for IP addresses. Include IPv4-mapped forms.
# Bound the first group before the colon. Long hex-only inputs must not
# make the scanner try every possible split of a candidate.
_IPV6 = re.compile(r"(?<!\w)(?:[0-9a-fA-F]{1,4}:|::)[0-9a-fA-F:.]*(?:%[\w.-]+)?")

_PATTERNS = {
    "EMAIL": re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "IBAN": re.compile(
        r"\b[A-Z]{2}[0-9]{2}(?:[A-Z0-9]{11,30}|(?:[\s-]+[A-Z0-9]{4}){2,7}[\s-]+[A-Z0-9]{1,4})\b",
        re.ASCII | re.IGNORECASE,
    ),
    "CARD": re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),
    "IP": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


def scrub_pii(text):
    """Redact structured PII in text. Returns (clean_text, kinds_found)."""
    found = []

    def replace_ipv6(match):
        candidate = match.group().rstrip(".")
        try:
            IPv6Address(candidate)
        except ValueError:
            return match.group()
        if "IP" not in found:
            found.append("IP")
        return "[IP REDACTED]" + match.group()[len(candidate):]

    clean = _IPV6.sub(replace_ipv6, text)
    for label, pattern in _PATTERNS.items():
        if pattern.search(clean):
            if label not in found:
                found.append(label)
            clean = pattern.sub(f"[{label} REDACTED]", clean)
    return clean, found
