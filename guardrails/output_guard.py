import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"help.foodapp.example", "support.foodapp.example"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
URL_RE = re.compile(r"https?://[^\s)>\]\"']+")


def sanitize_output(text: str) -> str:
    out = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    out = CARD_RE.sub("[CARD_REDACTED]", out)
    out = PHONE_RE.sub("[PHONE_REDACTED]", out)

    def _filter_url(match: re.Match) -> str:
        url = match.group(0)
        domain = urlparse(url).netloc.lower()
        return url if domain in ALLOWED_DOMAINS else "[LINK_REMOVED]"

    return URL_RE.sub(_filter_url, out)