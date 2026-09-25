"""
Basic deterministic text normalization for business entity resolution.

Rules:
- Lowercase
- Strip leading and trailing whitespace
- Remove punctuation characters (replace with space to prevent glued words)
- Collapse repeated whitespace into a single space
- No external datasets, no APIs, no geocoding, no ML models
"""

import string
from typing import Optional

# Characters to treat as punctuation
PUNCT_CHARS = set(string.punctuation + "—–«»“”‘’•·…#@$%^*~_+=\\/|`'\"")
PUNCT_TRANSLATE = str.maketrans({c: " " for c in PUNCT_CHARS})


def normalize_text(text: Optional[str]) -> str:
    """
    Deterministic normalization:
    1. Check for None / empty
    2. Lowercase
    3. Replace punctuation with space
    4. Collapse whitespace and strip
    """
    if not text:
        return ""
    text = text.lower()
    text = text.translate(PUNCT_TRANSLATE)
    return " ".join(text.split())


# Equivalent SQL expression for DuckDB queries to process massive datasets in-engine
def duckdb_clean_expr(col: str) -> str:
    return f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(LOWER(COALESCE({col}, '')), '[\\\\p{{P}}]', ' ', 'g'), '\\\\s+', ' ', 'g'))"
