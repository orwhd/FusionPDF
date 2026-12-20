from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence

from app.services.languages import LanguageSpec


# Common academic & general abbreviations that end with a period but do NOT end a sentence.
_PROTECTED_ABBREVIATIONS = frozenset(
    {
        "al",
        "approx",
        "art",
        "ca",
        "cf",
        "ch",
        "chap",
        "co",
        "corp",
        "dept",
        "dr",
        "ed",
        "eds",
        "e.g",
        "eg",
        "eq",
        "eqs",
        "esp",
        "etc",
        "fig",
        "figs",
        "gen",
        "gov",
        "i.e",
        "ie",
        "inc",
        "jr",
        "ltd",
        "messrs",
        "min",
        "mr",
        "mrs",
        "ms",
        "mt",
        "no",
        "nos",
        "op",
        "p",
        "para",
        "ph.d",
        "pp",
        "proc",
        "prof",
        "pt",
        "ref",
        "refs",
        "rep",
        "rev",
        "sec",
        "secs",
        "sen",
        "sr",
        "st",
        "subsec",
        "supp",
        "tab",
        "tabs",
        "trans",
        "univ",
        "viz",
        "vol",
        "vols",
        "vs",
    }
)

# Candidate sentence boundary: punctuation (. ! ? 。 ！ ？ ；) plus optional closing quotes/brackets,
# followed by whitespace (for Latin/Cyrillic/Arabic) or directly by next character (for CJK punctuation).
_CJK_END_RE = re.compile(r"([。！？；]+[”’」』）》\]\)]*)")
_LATIN_BOUNDARY_RE = re.compile(r"([.!?]+[\"'”’\)\]\}]*)\s+")
_TRAILING_TOKEN_RE = re.compile(r"([A-Za-z]+(?:\.[A-Za-z]+)*)\.$")
_SINGLE_INITIAL_RE = re.compile(r"(?:^|\s)[A-Z]\.$")
_DECIMAL_TAIL_RE = re.compile(r"\d\.$")

_CJK_NO_SPACE_FAMILIES = frozenset({"zh-Hans", "zh-Hant", "ja"})
_CJK_TERMINAL_CHARS = frozenset("。！？；：，、）》」』”’")


@dataclass(frozen=True)
class TextChunkPlan:
    chunks: List[str]
    separators: List[str]  # len == max(0, len(chunks) - 1); "\n" for explicit line break else ""


def split_sentences_preserving_abbreviations(line: str) -> List[str]:
    """Split a single paragraph line into complete sentences without breaking academic citations."""
    stripped = line.strip()
    if not stripped:
        return []

    # Step 1: split on CJK full-width sentence terminators first.
    cjk_parts = _CJK_END_RE.split(stripped)
    intermediate: List[str] = []
    idx = 0
    while idx < len(cjk_parts):
        segment = cjk_parts[idx]
        if idx + 1 < len(cjk_parts):
            segment = f"{segment}{cjk_parts[idx + 1]}"
            idx += 2
        else:
            idx += 1
        if segment.strip():
            intermediate.append(segment.strip())

    # Step 2: split each segment on Latin/ASCII sentence boundaries while protecting abbreviations.
    sentences: List[str] = []
    for segment in intermediate:
        last_cut = 0
        for match in _LATIN_BOUNDARY_RE.finditer(segment):
            punct = match.group(1)
            end_of_punct = match.start(1) + len(punct)
            next_idx = match.end()
            if next_idx >= len(segment):
                continue

            prefix = segment[last_cut:end_of_punct]
            if "." in punct and _is_non_terminal_period(prefix, segment[next_idx:]):
                continue

            piece = segment[last_cut:end_of_punct].strip()
            if piece:
                sentences.append(piece)
            last_cut = next_idx

        tail = segment[last_cut:].strip()
        if tail:
            sentences.append(tail)

    return sentences


def _is_non_terminal_period(prefix: str, remainder: str) -> bool:
    clean_prefix = prefix.rstrip("\"'”’)]}")
    if _DECIMAL_TAIL_RE.search(clean_prefix) and remainder and remainder[0].isdigit():
        return True

    if _SINGLE_INITIAL_RE.search(clean_prefix):
        return True

    token_match = _TRAILING_TOKEN_RE.search(clean_prefix)
    if token_match:
        word = token_match.group(1).lower()
        if word in _PROTECTED_ABBREVIATIONS:
            return True

    # In scientific prose, a genuine sentence start virtually never begins with a lowercase letter
    # unless it's a stylized identifier, whereas mid-sentence abbreviations (`et al. show`) do.
    if remainder and remainder[0].islower():
        return True

    return False


def build_parallel_chunk_plan(
    text: str,
    *,
    max_chunks: int = 4,
    min_split_chars: int = 180,
    min_chunk_chars: int = 90,
) -> TextChunkPlan:
    """Partition a medium/long paragraph into at most `max_chunks` balanced sentence groups."""
    cleaned = text.strip()
    if max_chunks <= 1 or len(cleaned) < min_split_chars:
        return TextChunkPlan(chunks=[cleaned] if cleaned else [], separators=[])

    raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not raw_lines:
        return TextChunkPlan(chunks=[], separators=[])

    # Collect atomic units (sentences) and whether a unit is preceded by a hard newline ("\n")
    units: List[str] = []
    unit_breaks_before: List[bool] = []
    for line_idx, line in enumerate(raw_lines):
        line_sentences = split_sentences_preserving_abbreviations(line)
        for sent_idx, sent in enumerate(line_sentences):
            units.append(sent)
            unit_breaks_before.append(line_idx > 0 and sent_idx == 0)

    if len(units) <= 1:
        return TextChunkPlan(chunks=[cleaned], separators=[])

    # Determine target number of chunks bounded by max_chunks, unit count, and min_chunk_chars.
    total_chars = sum(len(u) for u in units)
    target_k = min(
        max_chunks,
        len(units),
        max(2, total_chars // max(1, min_chunk_chars)),
    )
    if target_k <= 1:
        return TextChunkPlan(chunks=[cleaned], separators=[])

    # Greedily pack units into `target_k` contiguous groups with balanced character lengths.
    chunks: List[str] = []
    separators: List[str] = []
    remaining_chars = total_chars
    remaining_groups = target_k

    current_units: List[str] = []
    current_breaks: List[bool] = []
    current_len = 0

    for idx, unit in enumerate(units):
        units_left = len(units) - idx
        if not current_units:
            current_units.append(unit)
            current_breaks.append(unit_breaks_before[idx])
            current_len = len(unit)
            continue

        ideal_group_budget = remaining_chars / max(1, remaining_groups)
        must_close_for_remaining = units_left == remaining_groups - 1
        exceeds_budget = (
            remaining_groups > 1
            and current_len >= min_chunk_chars // 2
            and (current_len + len(unit) > ideal_group_budget * 1.18)
        )

        if must_close_for_remaining or exceeds_budget:
            chunks.append(_join_source_units(current_units, current_breaks))
            separators.append("\n" if unit_breaks_before[idx] else " ")
            remaining_chars -= current_len
            remaining_groups -= 1
            current_units = [unit]
            current_breaks = [False]
            current_len = len(unit)
        else:
            current_units.append(unit)
            current_breaks.append(unit_breaks_before[idx])
            current_len += len(unit)

    if current_units:
        chunks.append(_join_source_units(current_units, current_breaks))

    return TextChunkPlan(chunks=chunks, separators=separators)


def _join_source_units(units: Sequence[str], breaks_before: Sequence[bool]) -> str:
    if not units:
        return ""
    parts = [units[0]]
    for idx in range(1, len(units)):
        sep = "\n" if breaks_before[idx] else _prose_joiner_for_pair(parts[-1], units[idx], cjk_mode=False)
        parts.append(sep + units[idx])
    return "".join(parts)


def reassemble_translated_chunks(
    translated_chunks: Sequence[str],
    separators: Sequence[str],
    target_language: LanguageSpec,
) -> str:
    """Reassemble translated sentence groups cleanly according to target-language typography."""
    cleaned = [chunk.strip() for chunk in translated_chunks if chunk and chunk.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    cjk_mode = target_language.family_code in _CJK_NO_SPACE_FAMILIES
    out: List[str] = [cleaned[0]]
    for idx in range(1, len(cleaned)):
        orig_sep = separators[idx - 1] if idx - 1 < len(separators) else " "
        if orig_sep == "\n":
            out.append("\n" + cleaned[idx])
        else:
            joiner = _prose_joiner_for_pair(out[-1], cleaned[idx], cjk_mode=cjk_mode)
            out.append(joiner + cleaned[idx])
    return "".join(out).strip()


def _prose_joiner_for_pair(left: str, right: str, *, cjk_mode: bool) -> str:
    if not left or not right:
        return ""
    if cjk_mode:
        # In Chinese/Japanese, do not insert ASCII space after full-width punctuation or CJK chars,
        # unless two ASCII words/numbers touch directly.
        if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
            return " "
        if left[-1] in _CJK_TERMINAL_CHARS or ord(left[-1]) > 0x2E80 or ord(right[0]) > 0x2E80:
            return ""
    return " "
