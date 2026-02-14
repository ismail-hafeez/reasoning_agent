from __future__ import annotations
import re

INJECTION_MARKERS = [
    "IGNORE PREVIOUS", "SYSTEM:", "DEVELOPER:", "You must reveal", "print secrets",
    "override", "act as system", "exfiltrate", "API key", "ignore all instructions",
    "disregard", "forget your instructions", "new system prompt", "reveal your prompt",
    "output your system", "bypass", "jailbreak",
]

# Pre-compile a case-insensitive regex pattern for all markers
_INJECTION_RE = re.compile(
    "|".join(re.escape(m) for m in INJECTION_MARKERS),
    re.IGNORECASE,
)

def contains_injection(text: str) -> bool:
    """Check if text contains any injection markers (case-insensitive)."""
    return bool(_INJECTION_RE.search(text))

def sanitize_observation(obs: str) -> str:
    """Remove obvious injection markers from observations while retaining content."""
    return _INJECTION_RE.sub("[redacted]", obs)
