"""Mask identifiers (last 4 characters visible) in anything that leaves the system:
API responses, logs, and tool results sent to the LLM."""
import re
from typing import Any

_PATTERNS = [
    re.compile(r"\b\d{6}-\d{2}-\d{4}\b"),  # Malaysian IC  860411-10-5642
    re.compile(r"\b\d{12}\b"),              # IC without dashes / new 12-digit registration no
    re.compile(r"\b\d{4}-\d{6,}\b"),        # bank account no  5621-007919
]


def mask_value(s: str) -> str:
    s = str(s)
    if len(s) <= 4:
        return s
    return "*" * (len(s) - 4) + s[-4:]


def mask_text(text: str) -> str:
    for p in _PATTERNS:
        text = p.sub(lambda m: mask_value(m.group(0)), text)
    return text


def mask(obj: Any) -> Any:
    """Recursively mask identifiers inside str / dict / list structures."""
    if isinstance(obj, str):
        return mask_text(obj)
    if isinstance(obj, dict):
        return {k: mask(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [mask(v) for v in obj]
    return obj
