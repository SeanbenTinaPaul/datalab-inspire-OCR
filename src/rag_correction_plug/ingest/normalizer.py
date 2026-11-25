"""Thai & analytical chemistry text normalization and custom PyThaiNLP tokenization."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from pythainlp.corpus.common import thai_words
from pythainlp.tokenize import word_tokenize
from pythainlp.util import dict_trie

from rag_correction_plug.runtime import NumeralStyle

THAI_DIGITS = "๐๑๒๓๔๕๖๗๘๙"
ARABIC_DIGITS = "0123456789"
THAI_TO_ARABIC_TRANS = str.maketrans(THAI_DIGITS, ARABIC_DIGITS)
SUBSCRIPT_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")

_THAI_DIGIT_RE = re.compile(r"[๐-๙]")
_ARABIC_DIGIT_RE = re.compile(r"[0-9]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_PROTECTED_TOKEN_RE = re.compile(
    r"(?:"
    r"ISO/IEC\s*\d+(?::\d+)?"
    r"|CAS\s*\d{2,7}-\d{2}-\d"
    r"|\b\d{2,7}-\d{2}-\d\b"
    r"|\b(?:HPLC-MS/MS|LC-MS/MS|GC-MS/MS|LC/MS|LC-MS|ICP-MS|ICP-OES|UV-Vis|AR\s+grade|HPLC\s+grade|LC/MS\s+grade|LC-MS\s+grade)\b"
    r"|\b(?:Florfenicol-D3|Thiamphenicol-methyl-d3|2-Nitrobenzaldehyde|n-Hexane)\b"
    r"|(?:µg|mg|ng|pg|g|kg|ml|mL|uL|µL)\s*/\s*(?:L|mL|kg|g|100g)\b"
    r"|[A-Z][a-z]?(?:\d+)?(?:[A-Z][a-z]?\d*|\([A-Za-z0-9]+\)\d*)+[+-]?"
    r")"
)


def detect_numeral_style(text: str) -> NumeralStyle:
    """Detect whether text uses Thai digits, Arabic digits, mixed, or none."""
    has_thai = bool(_THAI_DIGIT_RE.search(text))
    has_arabic = bool(_ARABIC_DIGIT_RE.search(text))
    if has_thai and has_arabic:
        return "mixed"
    if has_thai:
        return "thai"
    if has_arabic:
        return "arabic"
    return "none"


def normalize_chem_thai_text(text: str, *, preserve_thai_digits: bool = False) -> str:
    """Normalize Unicode, Thai numerals, chemical symbols, dashes, and analytical units."""
    if not text:
        return ""
    out = unicodedata.normalize("NFC", text)
    out = _ZERO_WIDTH_RE.sub("", out)
    out = out.translate(SUBSCRIPT_TRANS)
    if not preserve_thai_digits:
        out = out.translate(THAI_TO_ARABIC_TRANS)
    # Unify Greek mu (U+03BC) and micro sign (U+00B5) -> U+00B5 (µ)
    out = out.replace("\u03bc", "\u00b5")
    # Unify typographic dashes / minus -> ASCII '-'
    out = _DASH_RE.sub("-", out)
    # Normalize degree variants
    out = out.replace("ºC", "°C").replace("℃", "°C")
    # Common unit spacing & ASCII micro substitutions
    out = re.sub(r"\bug\s*/\s*(L|ml|mL|kg|g)\b", r"µg/\1", out)
    out = re.sub(r"\buL\b", "µL", out)
    out = re.sub(r"\b(µg|mg|ng|pg)\s*/\s*(L|mL|ml|kg|g)\b", lambda m: f"{m.group(1)}/{m.group(2)}", out)
    # Normalize collapse of repeated spaces/tabs (preserving newlines)
    out = re.sub(r"[^\S\r\n]+", " ", out)
    return out.strip()


def load_custom_words(dict_path: Path | None) -> set[str]:
    """Load custom analytical chemistry & Thai domain words from disk."""
    words: set[str] = set()
    if dict_path and dict_path.exists():
        for raw_line in dict_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            words.add(unicodedata.normalize("NFC", line))
            norm = normalize_chem_thai_text(line)
            if norm:
                words.add(norm)
    return words


class ThaiChemTokenizer:
    """Thread-safe PyThaiNLP (`newmm`) + read-only `Trie` tokenizer preserving codes & formulas."""

    def __init__(self, custom_dict_path: Path | None = None) -> None:
        # Build custom Trie once before any concurrent calls (PyThaiNLP thread-safety contract)
        combined = set(thai_words()) | load_custom_words(custom_dict_path)
        self._trie = dict_trie(combined)

    def tokenize(self, text: str) -> list[str]:
        """Normalize and tokenize mixed Thai/English/chemical text without splitting codes or formulas."""
        cleaned = BeautifulSoup(text, "lxml").get_text(" ", strip=True) if "<" in text and ">" in text else text
        normalized = normalize_chem_thai_text(cleaned, preserve_thai_digits=False)
        if not normalized:
            return []

        tokens: list[str] = []
        cursor = 0
        for match in _PROTECTED_TOKEN_RE.finditer(normalized):
            if match.start() > cursor:
                tokens.extend(self._tokenize_segment(normalized[cursor : match.start()]))
            protected = re.sub(r"\s+", " ", match.group(0)).strip()
            if protected:
                tokens.append(protected)
                # Also emit compact no-space form for ISO/CAS exact matching
                compact = protected.replace(" ", "")
                if compact != protected:
                    tokens.append(compact)
            cursor = match.end()

        if cursor < len(normalized):
            tokens.extend(self._tokenize_segment(normalized[cursor:]))

        return [tok for tok in tokens if tok and not tok.isspace()]

    def _tokenize_segment(self, segment: str) -> list[str]:
        raw_tokens = word_tokenize(segment, custom_dict=self._trie, engine="newmm", keep_whitespace=False)
        out: list[str] = []
        for tok in raw_tokens:
            stripped = tok.strip(" ,;:\"'()[]{}<>|")
            if stripped:
                out.append(stripped)
        return out

    def to_bm25_string(self, text: str) -> str:
        """Return space-delimited tokens suitable for whitespace FTS indexing."""
        return " ".join(self.tokenize(text))


def build_dual_text_fields(
    raw_markdown_html: str,
    tokenizer: ThaiChemTokenizer,
) -> tuple[str, str, NumeralStyle]:
    """Generate `(raw_content, bm25_tokens, numeral_style)` for a chunk."""
    style = detect_numeral_style(raw_markdown_html)
    raw_content = unicodedata.normalize("NFC", raw_markdown_html).strip()
    bm25_tokens = tokenizer.to_bm25_string(raw_content)
    return raw_content, bm25_tokens, style
