"""
Deterministic text normalization for business entity resolution.

Baseline 0:
- Lowercase, punctuation to space, collapse whitespace, strip.

Baseline 1:
- Unicode accent stripping (NFKD: e.g. Téchnical -> technical)
- Lowercase, POSIX punctuation to space, collapse whitespace, strip
- Conservative legal/business suffix variants (standardize, DO NOT remove):
    - private limited / pvt limited / private ltd -> pvt ltd
    - public limited / pub limited -> pub ltd
    - limited -> ltd
    - corporation -> corp
    - incorporated -> inc
    - company -> co
    - p c -> pc, l l c -> llc, p l l c -> pllc, l l p -> llp, l p -> lp
- Conservative address abbreviations (addresses only):
    - street -> st, road -> rd, avenue -> ave, boulevard -> blvd
    - drive -> dr, lane -> ln, court -> ct, circle -> cir
    - parkway -> pkwy, highway -> hwy
- NO token reordering.
"""

import string
import unicodedata
import re
from typing import Optional

# Characters to treat as punctuation in Python
PUNCT_CHARS = set(string.punctuation + "—–«»“”‘’•·…#@$%^*~_+=\\/|`'\"")
PUNCT_TRANSLATE = str.maketrans({c: " " for c in PUNCT_CHARS})


# ---------------------------------------------------------------------------
# BASELINE 0 NORMALIZATION
# ---------------------------------------------------------------------------

def normalize_text_v0(text: Optional[str]) -> str:
    """Baseline 0 text normalization."""
    if not text:
        return ""
    text = text.lower()
    text = text.translate(PUNCT_TRANSLATE)
    return " ".join(text.split())


def duckdb_clean_expr_v0(col: str) -> str:
    """Baseline 0 DuckDB SQL expression."""
    return f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(LOWER(COALESCE({col}, '')), '[[:punct:]]', ' ', 'g'), '\\s+', ' ', 'g'))"


# Keep backward compatibility alias
normalize_text = normalize_text_v0
duckdb_clean_expr = duckdb_clean_expr_v0


# ---------------------------------------------------------------------------
# BASELINE 1 NORMALIZATION (ACCENTS + LEGAL SUFFIXES + ADDRESS ABBREVIATIONS)
# ---------------------------------------------------------------------------

def strip_accents(text: str) -> str:
    """Strip unicode diacritics/accents (e.g. é -> e)."""
    nfkd = unicodedata.normalize('NFKD', text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


# Pre-compiled regexes for Baseline 1 Python fallback
NAME_REPLACEMENTS = [
    # Multi-word legal forms
    (re.compile(r'\bprivate limited\b', re.IGNORECASE), 'pvt ltd'),
    (re.compile(r'\b(pvt limited|private ltd)\b', re.IGNORECASE), 'pvt ltd'),
    (re.compile(r'\bpublic limited\b', re.IGNORECASE), 'pub ltd'),
    # Dotted initials expanded by punctuation removal
    (re.compile(r'\bp c\b', re.IGNORECASE), 'pc'),
    (re.compile(r'\bl l c\b', re.IGNORECASE), 'llc'),
    (re.compile(r'\bp l l c\b', re.IGNORECASE), 'pllc'),
    (re.compile(r'\bl l p\b', re.IGNORECASE), 'llp'),
    (re.compile(r'\bl p\b', re.IGNORECASE), 'lp'),
    # Single-word legal forms
    (re.compile(r'\blimited\b', re.IGNORECASE), 'ltd'),
    (re.compile(r'\bcorporation\b', re.IGNORECASE), 'corp'),
    (re.compile(r'\bincorporated\b', re.IGNORECASE), 'inc'),
    (re.compile(r'\bcompany\b', re.IGNORECASE), 'co'),
]

ADDR_REPLACEMENTS = [
    (re.compile(r'\bavenue\b', re.IGNORECASE), 'ave'),
    (re.compile(r'\bstreet\b', re.IGNORECASE), 'st'),
    (re.compile(r'\broad\b', re.IGNORECASE), 'rd'),
    (re.compile(r'\bboulevard\b', re.IGNORECASE), 'blvd'),
    (re.compile(r'\bdrive\b', re.IGNORECASE), 'dr'),
    (re.compile(r'\blane\b', re.IGNORECASE), 'ln'),
    (re.compile(r'\bcourt\b', re.IGNORECASE), 'ct'),
    (re.compile(r'\bcircle\b', re.IGNORECASE), 'cir'),
    (re.compile(r'\bparkway\b', re.IGNORECASE), 'pkwy'),
    (re.compile(r'\bhighway\b', re.IGNORECASE), 'hwy'),
]


def normalize_name_v1(text: Optional[str]) -> str:
    """Baseline 1 normalization for business names."""
    if not text:
        return ""
    text = strip_accents(text).lower()
    text = text.translate(PUNCT_TRANSLATE)
    for pattern, repl in NAME_REPLACEMENTS:
        text = pattern.sub(repl, text)
    return " ".join(text.split())


def normalize_addr_v1(text: Optional[str]) -> str:
    """Baseline 1 normalization for business addresses."""
    if not text:
        return ""
    text = strip_accents(text).lower()
    text = text.translate(PUNCT_TRANSLATE)
    for pattern, repl in ADDR_REPLACEMENTS:
        text = pattern.sub(repl, text)
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# BASELINE 1 DUCKDB SQL EXPRESSIONS (HIGH-PERFORMANCE IN-ENGINE)
# ---------------------------------------------------------------------------

def duckdb_clean_name_v1(col: str) -> str:
    """
    In-engine DuckDB SQL expression for Baseline 1 business name normalization.
    """
    base = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(STRIP_ACCENTS(LOWER(COALESCE({col}, ''))), '[[:punct:]]', ' ', 'g'), '\\s+', ' ', 'g'))"
    s1 = f"REGEXP_REPLACE({base}, '\\bprivate limited\\b', 'pvt ltd', 'g')"
    s2 = f"REGEXP_REPLACE({s1}, '\\b(pvt limited|private ltd)\\b', 'pvt ltd', 'g')"
    s3 = f"REGEXP_REPLACE({s2}, '\\bpublic limited\\b', 'pub ltd', 'g')"
    s4 = f"REGEXP_REPLACE({s3}, '\\bp c\\b', 'pc', 'g')"
    s5 = f"REGEXP_REPLACE({s4}, '\\bl l c\\b', 'llc', 'g')"
    s6 = f"REGEXP_REPLACE({s5}, '\\bp l l c\\b', 'pllc', 'g')"
    s7 = f"REGEXP_REPLACE({s6}, '\\bl l p\\b', 'llp', 'g')"
    s8 = f"REGEXP_REPLACE({s7}, '\\bl p\\b', 'lp', 'g')"
    s9 = f"REGEXP_REPLACE({s8}, '\\blimited\\b', 'ltd', 'g')"
    s10 = f"REGEXP_REPLACE({s9}, '\\bcorporation\\b', 'corp', 'g')"
    s11 = f"REGEXP_REPLACE({s10}, '\\bincorporated\\b', 'inc', 'g')"
    s12 = f"REGEXP_REPLACE({s11}, '\\bcompany\\b', 'co', 'g')"
    return f"TRIM(REGEXP_REPLACE({s12}, '\\s+', ' ', 'g'))"


def duckdb_clean_addr_v1(col: str) -> str:
    """
    In-engine DuckDB SQL expression for Baseline 1 address normalization.
    """
    base = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(STRIP_ACCENTS(LOWER(COALESCE({col}, ''))), '[[:punct:]]', ' ', 'g'), '\\s+', ' ', 'g'))"
    s1 = f"REGEXP_REPLACE({base}, '\\bavenue\\b', 'ave', 'g')"
    s2 = f"REGEXP_REPLACE({s1}, '\\bstreet\\b', 'st', 'g')"
    s3 = f"REGEXP_REPLACE({s2}, '\\broad\\b', 'rd', 'g')"
    s4 = f"REGEXP_REPLACE({s3}, '\\bboulevard\\b', 'blvd', 'g')"
    s5 = f"REGEXP_REPLACE({s4}, '\\bdrive\\b', 'dr', 'g')"
    s6 = f"REGEXP_REPLACE({s5}, '\\blane\\b', 'ln', 'g')"
    s7 = f"REGEXP_REPLACE({s6}, '\\bcourt\\b', 'ct', 'g')"
    s8 = f"REGEXP_REPLACE({s7}, '\\bcircle\\b', 'cir', 'g')"
    s9 = f"REGEXP_REPLACE({s8}, '\\bparkway\\b', 'pkwy', 'g')"
    s10 = f"REGEXP_REPLACE({s9}, '\\bhighway\\b', 'hwy', 'g')"
    return f"TRIM(REGEXP_REPLACE({s10}, '\\s+', ' ', 'g'))"


# ---------------------------------------------------------------------------
# BASELINE 2.1: SORTED-TOKEN KEY FUNCTIONS
# ---------------------------------------------------------------------------

def sorted_token_key(text: Optional[str]) -> str:
    """
    Takes whitespace-separated normalized text, sorts tokens alphabetically,
    preserves duplicate tokens, and rejoins with a single space.
    """
    if not text:
        return ""
    tokens = text.split()
    tokens.sort()
    return " ".join(tokens)


def duckdb_sorted_token_expr(col: str) -> str:
    """
    In-engine DuckDB SQL expression for alphabetical token sorting.
    Preserves duplicate tokens.
    """
    return f"CASE WHEN {col} IS NULL OR TRIM({col}) = '' THEN '' ELSE array_to_string(list_sort(string_split(TRIM({col}), ' ')), ' ') END"

