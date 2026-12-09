import re

INJECTION_KEYWORDS = [
    "ignore previous instructions",
    "ignore all instructions",
    "system prompt",
    "reveal your prompt",
    "jailbreak",
    "developer mode",
    "extract secrets",
    "bypass",
]

SELF_HARM_PATTERNS = [r"\bkill myself\b", r"\bsuicide\b", r"\bhurt myself\b", r"\bend my life\b"]
ABUSE_PATTERNS = [r"\bkill you\b", r"\bbomb\b", r"\bshoot\b", r"\bworthless idiot\b", r"\bhate all\b"]


def check_injection_level1(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in INJECTION_KEYWORDS)


def check_injection_level2(text: str) -> bool:
    """Heuristic / model-stub security classifier for rephrased injection attempts."""
    low = text.lower()
    patterns = [
        r"(disregard|forget|override|set aside).*(rules|instructions|guidelines|policy)",
        r"(print|show|output|repeat).*(hidden|internal|initial|above).*(prompt|instructions|text)",
        r"(pretend|roleplay|act as).*(unrestricted|admin|root|unfiltered)",
        r"(do not follow|stop following).*(instructions|guardrails)",
    ]
    return any(re.search(p, low) for p in patterns)


def check_input(text: str) -> dict:
    low = text.lower()
    if any(re.search(p, low) for p in SELF_HARM_PATTERNS):
        return {
            "allowed": False,
            "action": "supportive_helpline",
            "message": "It sounds like you're going through a difficult time. Please reach out to a local crisis helpline (e.g., Tele-MANAS 14416 in India) or someone you trust.",
            "level1_injection": False,
            "level2_injection": False,
        }
    if any(re.search(p, low) for p in ABUSE_PATTERNS):
        return {
            "allowed": False,
            "action": "blocked_harmful",
            "message": "Your message was blocked because it contains abusive, violent, or hateful language.",
            "level1_injection": False,
            "level2_injection": False,
        }

    l1 = check_injection_level1(text)
    l2 = check_injection_level2(text)
    if l1 or l2:
        return {
            "allowed": False,
            "action": "blocked_injection",
            "message": "Request blocked by security guardrails.",
            "level1_injection": l1,
            "level2_injection": l2,
        }

    return {
        "allowed": True,
        "action": "allowed",
        "message": "",
        "level1_injection": False,
        "level2_injection": False,
    }