import re


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters consistently across pipelines."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()