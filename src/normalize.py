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

try:
    import unidecode
    HAS_UNIDECODE = True
except ImportError:
    HAS_UNIDECODE = False


def transliterate_text(text: Optional[str]) -> str:
    """Transliterate non-ASCII scripts (Indic, European, etc.) to Latin ASCII."""
    if not text:
        return ""
    if HAS_UNIDECODE:
        return unidecode.unidecode(text)
    return text


def register_duckdb_unidecode(con) -> None:
    """Register Python unidecode as a native DuckDB scalar UDF."""
    if HAS_UNIDECODE:
        def unidecode_udf(text):
            return unidecode.unidecode(text) if text else ""
        try:
            con.create_function("unidecode_udf", unidecode_udf, return_type="VARCHAR")
        except Exception:
            pass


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
    # French corporate suffixes (open-set country support)
    (re.compile(r'\bsociete a responsabilite limitee\b', re.IGNORECASE), 'sarl'),
    (re.compile(r'\bsociete par actions simplifiee\b', re.IGNORECASE), 'sas'),
    (re.compile(r'\bsociete civile immobiliere\b', re.IGNORECASE), 'sci'),
    (re.compile(r'\bsociete anonyme\b', re.IGNORECASE), 'sa'),
    (re.compile(r'\bentreprise unipersonnelle a responsabilite limitee\b', re.IGNORECASE), 'eurl'),
    (re.compile(r'\bselarl\b', re.IGNORECASE), 'selarl'),
    (re.compile(r'\bsarl\b', re.IGNORECASE), 'sarl'),
    (re.compile(r'\bsas\b', re.IGNORECASE), 'sas'),
    (re.compile(r'\bsci\b', re.IGNORECASE), 'sci'),
    (re.compile(r'\beurl\b', re.IGNORECASE), 'eurl'),
    (re.compile(r'\bgie\b', re.IGNORECASE), 'gie'),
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
    Includes French corporate suffixes for open-set country generalization.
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
    # French corporate suffixes
    s13 = f"REGEXP_REPLACE({s12}, '\\bsociete a responsabilite limitee\\b', 'sarl', 'g')"
    s14 = f"REGEXP_REPLACE({s13}, '\\bsociete par actions simplifiee\\b', 'sas', 'g')"
    s15 = f"REGEXP_REPLACE({s14}, '\\bsociete civile immobiliere\\b', 'sci', 'g')"
    s16 = f"REGEXP_REPLACE({s15}, '\\bsociete anonyme\\b', 'sa', 'g')"
    s17 = f"REGEXP_REPLACE({s16}, '\\bentreprise unipersonnelle a responsabilite limitee\\b', 'eurl', 'g')"
    return f"TRIM(REGEXP_REPLACE({s17}, '\\s+', ' ', 'g'))"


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


# ---------------------------------------------------------------------------
# ADVANCED BLOCKING HELPERS (Phase 7 blocking improvements)
# ---------------------------------------------------------------------------

# Legal suffixes to strip for core-name key (more aggressive than normalization)
_LEGAL_SUFFIX_PATTERN = re.compile(
    r'\b(pvt|private|pub|public|ltd|limited|corp|corporation|inc|incorporated|'
    r'co|company|llc|pllc|llp|lp|pc|plc|lpa|pa|na|nv|bv|gmbh|ag|sa|sl|srl|'
    r'pty|ent|enterprises|enterprise|holdings|holding|group|grp|solutions|services|'
    r'associates|partners|international|intl|industries|industry|consulting|'
    r'consultants|technologies|technology|tech|management|mgmt|ventures|venture|'
    r'sarl|sas|sci|eurl|selarl|gie)\b',
    re.IGNORECASE
)

# Website/domain pattern: strip .com/.net/.org/.in etc. and surrounding noise
_WEBSITE_PATTERN = re.compile(
    r'(www\.)?([a-z0-9\-]+)\.(com|net|org|in|co|io|biz|info|gov|edu|us|uk|au)(/\S*)?',
    re.IGNORECASE
)


def extract_core_name(norm_name: str) -> str:
    """
    Strips all legal suffixes from a normalized name to get the 'core' business name.
    Used for blocking only — never replaces the stored normalized name.
    Handles website-only names by stripping domain extension.
    """
    if not norm_name:
        return ""
    # If name looks like a website, extract the domain stem
    m = _WEBSITE_PATTERN.search(norm_name)
    if m:
        norm_name = m.group(2).replace('-', ' ')
    # Strip legal suffixes
    core = _LEGAL_SUFFIX_PATTERN.sub('', norm_name)
    core = " ".join(core.split())
    # Must be at least 3 chars to be useful
    return core if len(core) >= 3 else norm_name


def strip_website_to_core(text: Optional[str]) -> str:
    """
    If a business name is a website URL, extract the domain stem as the name.
    E.g. 'boltonsterlingchicago.com' -> 'boltonsterlingchicago'
    Returns original text if not a website.
    """
    if not text:
        return ""
    norm = strip_accents(text).lower().strip()
    m = _WEBSITE_PATTERN.search(norm)
    if m:
        return m.group(2).replace('-', ' ').replace('.', ' ')
    return norm


def extract_numeric_anchors(text: Optional[str]) -> list:
    """
    Extracts 4-6 digit numeric sequences from an address.
    These represent: US ZIP codes (5-digit), India PIN codes (6-digit),
    street numbers, flat/plot numbers — all strong location anchors.
    Returns list of numeric strings.
    """
    if not text:
        return []
    # Extract all 4-6 digit sequences
    nums = re.findall(r'\b(\d{4,6})\b', text)
    # Filter out only 4-digit years (1900-2026). Keep 5-6 digit sequences
    # (ZIPs, PINs, street numbers) including leading-zero ZIPs like "02138".
    return [n for n in nums if not (len(n) == 4 and 1900 <= int(n) <= 2026)]


def duckdb_core_name_expr(col: str) -> str:
    """
    DuckDB SQL expression that strips common legal suffixes from a normalized name.
    Used for the core-name blocking pass.
    Returns the stripped name; if empty after stripping, returns original.
    """
    # Chain REGEXP_REPLACE calls to strip legal suffixes
    suffixes = [
        r'\bpvt\b', r'\bprivate\b', r'\bpub\b', r'\bpublic\b',
        r'\bltd\b', r'\blimited\b', r'\bcorp\b', r'\bcorporation\b',
        r'\binc\b', r'\bincorporated\b', r'\bco\b', r'\bcompany\b',
        r'\bllc\b', r'\bpllc\b', r'\bllp\b', r'\blp\b', r'\bpc\b',
        r'\bplc\b', r'\bpa\b', r'\bpty\b', r'\bent\b',
        r'\benterprises?\b', r'\bholdings?\b', r'\bgroup\b',
        r'\bsolutions\b', r'\bservices\b', r'\bassociates\b',
        r'\bpartners\b', r'\binternational\b', r'\bindustries?\b',
        r'\bconsulting\b', r'\btechnologies\b', r'\btech\b',
        r'\bmanagement\b', r'\bventures?\b',
    ]
    expr = col
    for suffix in suffixes:
        expr = f"REGEXP_REPLACE({expr}, '{suffix}', '', 'g')"
    # Collapse whitespace and trim
    expr = f"TRIM(REGEXP_REPLACE({expr}, '\\\\s+', ' ', 'g'))"
    # If result is empty or too short, fall back to original col
    return f"CASE WHEN LENGTH({expr}) >= 3 THEN {expr} ELSE {col} END"


def duckdb_numeric_anchor_expr(col: str) -> str:
    """
    DuckDB SQL expression that extracts 4-6 digit numeric sequences from an address,
    filtered to exclude years (1900-2026), joined as a single string key.
    Returns empty string if no such anchor exists.
    """
    # Extract 4-6 digit sequences, filtering out only 4-digit years (1900-2026).
    # 5-6 digit sequences are always kept (ZIPs, PINs, street numbers), including
    # leading-zero ZIPs like "01234" whose INTEGER cast (1234) is not a year.
    return (
        f"COALESCE(("
        f"  SELECT STRING_AGG(m, '-') "
        f"  FROM ("
        f"    SELECT UNNEST(regexp_extract_all(COALESCE({col}, ''), '\\\\b(\\\\d{{4,6}})\\\\b', 1)) AS m"
        f"  ) sub "
        f"  WHERE NOT (LENGTH(m) = 4 AND CAST(m AS INTEGER) BETWEEN 1900 AND 2026)"
        f"  LIMIT 3"
        f"), '')"
    )


# ---------------------------------------------------------------------------
# V4 NORMALIZATION (UPSTREAM TRANSLITERATION + UNIGRAM LEGAL SUFFIXES + SAFE STOPWORDS)
# ---------------------------------------------------------------------------

NAME_STOPWORDS_SAFE_SET = {'the', 'and', 'of'}


def strip_name_stopwords_safe(name: Optional[str]) -> str:
    """Safe bounded stopword stripping: strip 'the', 'and', 'of' only if remaining tokens >= 2."""
    if not name:
        return ""
    tokens = name.split()
    filtered = [t for t in tokens if t.lower() not in NAME_STOPWORDS_SAFE_SET]
    if len(filtered) >= 2:
        return " ".join(filtered)
    return name


def duckdb_clean_name_v4(col: str) -> str:
    """
    In-engine DuckDB SQL expression for V4 business name normalization:
    - Upstream transliteration via unidecode_udf on non-ASCII characters
    - Domain extension regex splitting (.com, .org, .in, etc. -> 'domain')
    - Unicode accent stripping and punctuation removal
    - Multi-word legal forms: private limited -> pvt ltd, public limited -> pub ltd
    - Dotted initials: p c -> pc, l l c -> llc, etc.
    - Isolated unigrams: private -> pvt, public -> pub, limited -> ltd,
      corporation -> corp, incorporated -> inc, company -> co
    - French corporate forms: sarl, sas, sci, sa, eurl
    - Safe stopword stripping: removes 'the', 'and', 'of' only if >= 2 tokens remain
    """
    translit = f"CASE WHEN REGEXP_MATCHES(COALESCE({col}, ''), '[^\\x00-\\x7F]') THEN unidecode_udf({col}) ELSE COALESCE({col}, '') END"
    domain_split = f"REGEXP_REPLACE({translit}, '([a-zA-Z0-9]+)\\.(com|net|org|in|co|io|biz|info|gov|edu|us|uk|au)\\b', '\\1', 'g')"
    base = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(STRIP_ACCENTS(LOWER({domain_split})), '[[:punct:]]', ' ', 'g'), '\\s+', ' ', 'g'))"
    s1 = f"REGEXP_REPLACE({base}, '\\bprivate limited\\b', 'pvt ltd', 'g')"
    s2 = f"REGEXP_REPLACE({s1}, '\\b(pvt limited|private ltd)\\b', 'pvt ltd', 'g')"
    s3 = f"REGEXP_REPLACE({s2}, '\\bpublic limited\\b', 'pub ltd', 'g')"
    s4 = f"REGEXP_REPLACE({s3}, '\\bp c\\b', 'pc', 'g')"
    s5 = f"REGEXP_REPLACE({s4}, '\\bl l c\\b', 'llc', 'g')"
    s6 = f"REGEXP_REPLACE({s5}, '\\bp l l c\\b', 'pllc', 'g')"
    s7 = f"REGEXP_REPLACE({s6}, '\\bl l p\\b', 'llp', 'g')"
    s8 = f"REGEXP_REPLACE({s7}, '\\bl p\\b', 'lp', 'g')"
    # Standardize transliterated Indic corporate unigrams and abbreviations across all 9 Indic scripts:
    # Devanagari, Gujarati, Bengali, Gurmukhi, Kannada, Telugu, Tamil, Malayalam, Odia
    s8a = f"REGEXP_REPLACE({s8}, '\\b(elelpii|elelpi|el el pii)\\b', 'llp', 'g')"
    s8b = f"REGEXP_REPLACE({s8a}, '\\b(praa li|praah lih|prai li|pi litt|praa lii)\\b', 'pvt ltd', 'g')"
    s9 = f"REGEXP_REPLACE({s8b}, '\\b(praaivett|praaibhett|praiveett|praaiiveett|piraiveett|praivrrrr|praivet|private)\\b', 'pvt', 'g')"
    s10 = f"REGEXP_REPLACE({s9}, '\\bpublic\\b', 'pub', 'g')"
    s11 = f"REGEXP_REPLACE({s10}, '\\b(limittedd|limitteedd|limittett|limirrrrdd|limited)\\b', 'ltd', 'g')"
    s12 = f"REGEXP_REPLACE({s11}, '\\bcorporation\\b', 'corp', 'g')"
    s13 = f"REGEXP_REPLACE({s12}, '\\bincorporated\\b', 'inc', 'g')"
    s14 = f"REGEXP_REPLACE({s13}, '\\b(knpnii|kompaani|knpni|knpenii|kmpennni|kmpni|kmpaanii|company)\\b', 'co', 'g')"
    s15 = f"REGEXP_REPLACE({s14}, '\\bsociete a responsabilite limitee\\b', 'sarl', 'g')"
    s16 = f"REGEXP_REPLACE({s15}, '\\bsociete par actions simplifiee\\b', 'sas', 'g')"
    s17 = f"REGEXP_REPLACE({s16}, '\\bsociete civile immobiliere\\b', 'sci', 'g')"
    s18 = f"REGEXP_REPLACE({s17}, '\\bsociete anonyme\\b', 'sa', 'g')"
    s19 = f"REGEXP_REPLACE({s18}, '\\bentreprise unipersonnelle a responsabilite limitee\\b', 'eurl', 'g')"
    cleaned = f"TRIM(REGEXP_REPLACE({s19}, '\\s+', ' ', 'g'))"
    return f"""(CASE 
        WHEN ARRAY_LENGTH(LIST_FILTER(STRING_SPLIT({cleaned}, ' '), x -> x NOT IN ('the', 'and', 'of'))) >= 2
        THEN ARRAY_TO_STRING(LIST_FILTER(STRING_SPLIT({cleaned}, ' '), x -> x NOT IN ('the', 'and', 'of')), ' ')
        ELSE {cleaned}
    END)"""


def duckdb_clean_addr_v4(col: str) -> str:
    """
    In-engine DuckDB SQL expression for V4 address normalization:
    - Upstream transliteration via unidecode_udf on non-ASCII characters
    - Comprehensive street/unit/building abbreviation standardization (USPS / Universal)
    """
    translit = f"CASE WHEN REGEXP_MATCHES(COALESCE({col}, ''), '[^\\x00-\\x7F]') THEN unidecode_udf({col}) ELSE COALESCE({col}, '') END"
    base = f"TRIM(REGEXP_REPLACE(REGEXP_REPLACE(STRIP_ACCENTS(LOWER({translit})), '[[:punct:]]', ' ', 'g'), '\\s+', ' ', 'g'))"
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
    s11 = f"REGEXP_REPLACE({s10}, '\\bplace\\b', 'pl', 'g')"
    s12 = f"REGEXP_REPLACE({s11}, '\\bsuite\\b', 'ste', 'g')"
    s13 = f"REGEXP_REPLACE({s12}, '\\bapartment\\b', 'apt', 'g')"
    s14 = f"REGEXP_REPLACE({s13}, '\\bbuilding\\b', 'bldg', 'g')"
    s15 = f"REGEXP_REPLACE({s14}, '\\bfloor\\b', 'fl', 'g')"
    s16 = f"REGEXP_REPLACE({s15}, '\\bsquare\\b', 'sq', 'g')"
    s17 = f"REGEXP_REPLACE({s16}, '\\bterrace\\b', 'ter', 'g')"
    return f"TRIM(REGEXP_REPLACE({s17}, '\\s+', ' ', 'g'))"


def duckdb_core_nospace_expr(col: str) -> str:
    """Returns space-stripped core name for website and merged-token matching."""
    return f"REPLACE(COALESCE({col}, ''), ' ', '')"


