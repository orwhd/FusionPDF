from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Protocol, Sequence, Tuple

import fitz

from app.services.languages import detect_source_language


ExtractionMode = Literal["native_text", "fallback_text", "needs_fallback"]

_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u00a0": " ",
    }
)
_ZERO_WIDTH_RE = re.compile(r"[\u00ad\u200b\u200c\u200d\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_LIST_ITEM_START_RE = re.compile(
    r"^(?:[•●○▪▫‣·*\-–—]|\(?\d{1,3}[.)]|[A-Za-z][.)])\s+"
)
_HYPHENATED_TAIL_RE = re.compile(r"[A-Za-z\u00C0-\u024F]-$")
_LOWERCASE_HEAD_RE = re.compile(r"^[a-z\u00DF-\u024F]")


def _is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0x3000 <= cp <= 0x303F
        or 0xFF00 <= cp <= 0xFFEF
    )


def _is_cjk_lexical_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x3040 <= cp <= 0x30FF
        or 0xAC00 <= cp <= 0xD7AF
    )


_CJK_STOP_PARTICLES = frozenset("的了是在和与及或对将把被从向于为以而但并等之其所")


class FallbackExtractor(Protocol):
    """Phase 2 extension hook for OCR or multimodal vision extraction."""

    def extract_from_crop(
        self,
        crop_path: Path,
        page_number: int,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[str]: ...


@dataclass(frozen=True)
class ExtractedWordBox:
    text: str
    bbox: Tuple[float, float, float, float]


@dataclass(frozen=True)
class ExtractedBlockContent:
    text: str
    mode: ExtractionMode
    char_count: int
    garble_ratio: float
    detected_language: str
    fallback_reason: Optional[str] = None
    words: Tuple[ExtractedWordBox, ...] = ()


@dataclass(frozen=True)
class _ExtractedLine:
    text: str
    bbox: Tuple[float, float, float, float]

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])


@dataclass
class _MutableWordToken:
    text: str
    bbox: Tuple[float, float, float, float]
    trailing_hyphen: bool = False


def _union_bboxes(
    boxes: Sequence[Tuple[float, float, float, float]],
    clip_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> Optional[Tuple[float, float, float, float]]:
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    if clip_bbox is not None:
        x0 = max(clip_bbox[0], x0)
        y0 = max(clip_bbox[1], y0)
        x1 = min(clip_bbox[2], x1)
        y1 = min(clip_bbox[3], y1)
    if x1 - x0 < 0.5 or y1 - y0 < 0.5:
        return None
    return (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))


def _tokenize_line_chars(
    line_chars: Sequence[Tuple[str, Optional[Tuple[float, float, float, float]]]],
    clip_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> List[_MutableWordToken]:
    raw_groups: List[List[Tuple[str, Tuple[float, float, float, float]]]] = []
    current_group: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for ch, box in line_chars:
        if ch.isspace() or box is None:
            if current_group:
                raw_groups.append(current_group)
                current_group = []
        else:
            current_group.append((ch, box))
    if current_group:
        raw_groups.append(current_group)

    tokens: List[_MutableWordToken] = []
    total_groups = len(raw_groups)
    for group_idx, group in enumerate(raw_groups):
        is_last_group = group_idx == total_groups - 1
        sub_runs: List[Tuple[bool, List[Tuple[str, Tuple[float, float, float, float]]]]] = []
        for ch, box in group:
            is_cjk = _is_cjk_char(ch)
            if sub_runs and sub_runs[-1][0] == is_cjk:
                sub_runs[-1][1].append((ch, box))
            else:
                sub_runs.append((is_cjk, [(ch, box)]))

        total_subs = len(sub_runs)
        for sub_idx, (is_cjk, items) in enumerate(sub_runs):
            is_line_end = is_last_group and (sub_idx == total_subs - 1)
            if not is_cjk:
                trailing_hyphen = (
                    is_line_end
                    and len(items) >= 2
                    and items[-1][0] == "-"
                    and items[-2][0].isalpha()
                )
                start = 0
                end = len(items)
                while start < end and not items[start][0].isalnum():
                    start += 1
                while end > start and not items[end - 1][0].isalnum():
                    end -= 1
                trimmed = items[start:end]
                if not trimmed:
                    continue
                word_str = "".join(ch for ch, _ in trimmed)
                if not any(ch.isalpha() for ch in word_str):
                    continue
                merged_box = _union_bboxes([box for _, box in trimmed], clip_bbox)
                if merged_box is not None:
                    tokens.append(
                        _MutableWordToken(
                            text=word_str,
                            bbox=merged_box,
                            trailing_hyphen=trailing_hyphen,
                        )
                    )
            else:
                # Split CJK runs on punctuation and common single-char stop particles,
                # then segment longer phrases into 2-3 character lexical units.
                cjk_clauses: List[List[Tuple[str, Tuple[float, float, float, float]]]] = []
                clause: List[Tuple[str, Tuple[float, float, float, float]]] = []
                for ch, box in items:
                    if not _is_cjk_lexical_char(ch) or ch in _CJK_STOP_PARTICLES:
                        if clause:
                            cjk_clauses.append(clause)
                            clause = []
                    else:
                        clause.append((ch, box))
                if clause:
                    cjk_clauses.append(clause)

                for seg in cjk_clauses:
                    n = len(seg)
                    pos = 0
                    while pos < n:
                        rem = n - pos
                        step = 3 if rem == 3 else (2 if rem >= 2 else 1)
                        piece = seg[pos : pos + step]
                        pos += step
                        word_str = "".join(ch for ch, _ in piece)
                        merged_box = _union_bboxes([box for _, box in piece], clip_bbox)
                        if merged_box is not None:
                            tokens.append(
                                _MutableWordToken(text=word_str, bbox=merged_box)
                            )
    return tokens


def synthesize_word_boxes_for_line(
    line_text: str,
    line_bbox: Tuple[float, float, float, float],
    clip_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> List[ExtractedWordBox]:
    normalized = _ZERO_WIDTH_RE.sub("", line_text.translate(_LIGATURE_MAP)).strip()
    if not normalized:
        return []
    lx0, ly0, lx1, ly1 = (
        float(line_bbox[0]),
        float(line_bbox[1]),
        float(line_bbox[2]),
        float(line_bbox[3]),
    )
    width = max(1.0, lx1 - lx0)
    weights = [1.8 if _is_cjk_char(ch) else (0.55 if ch.isspace() else 1.0) for ch in normalized]
    total_w = sum(weights) or 1.0
    cursor = lx0
    chars_stream: List[Tuple[str, Optional[Tuple[float, float, float, float]]]] = []
    for ch, w in zip(normalized, weights):
        next_x = cursor + (w / total_w) * width
        if ch.isspace():
            chars_stream.append((" ", None))
        else:
            chars_stream.append((ch, (cursor, ly0, next_x, ly1)))
        cursor = next_x
    return [
        ExtractedWordBox(text=tok.text, bbox=tok.bbox)
        for tok in _tokenize_line_chars(chars_stream, clip_bbox=clip_bbox)
    ]


class BlockExtractor:
    """Extract clean, layout-aware paragraph text and word coordinates from PDF text layers."""

    def __init__(
        self,
        *,
        max_garble_ratio: float = 0.08,
        fallback_extractor: Optional[FallbackExtractor] = None,
    ) -> None:
        self.max_garble_ratio = max_garble_ratio
        self.fallback_extractor = fallback_extractor

    def extract_from_page(
        self, page: fitz.Page, bbox: Tuple[float, float, float, float]
    ) -> ExtractedBlockContent:
        clip_rect = fitz.Rect(*bbox)
        clip_tuple = (
            float(clip_rect.x0),
            float(clip_rect.y0),
            float(clip_rect.x1),
            float(clip_rect.y1),
        )
        try:
            raw_dict = page.get_text("rawdict", clip=clip_rect, sort=True)
        except Exception:
            raw_dict = page.get_text("dict", clip=clip_rect, sort=True)
        lines = self._collect_lines(raw_dict)
        reconstructed = self._join_lines(lines)
        evaluated = self._evaluate_text(reconstructed)
        if evaluated.mode != "native_text":
            return evaluated
        words = self._collect_words(raw_dict, clip_tuple)
        return ExtractedBlockContent(
            text=evaluated.text,
            mode=evaluated.mode,
            char_count=evaluated.char_count,
            garble_ratio=evaluated.garble_ratio,
            detected_language=evaluated.detected_language,
            fallback_reason=evaluated.fallback_reason,
            words=words,
        )

    def resolve_fallback_if_available(
        self,
        extracted: ExtractedBlockContent,
        *,
        crop_path: Optional[Path],
        page_number: int,
        bbox: Tuple[float, float, float, float],
    ) -> ExtractedBlockContent:
        if (
            extracted.mode != "needs_fallback"
            or self.fallback_extractor is None
            or crop_path is None
            or not crop_path.is_file()
        ):
            return extracted

        rich_extract = getattr(
            self.fallback_extractor, "extract_words_and_text_from_crop", None
        )
        words: Tuple[ExtractedWordBox, ...] = ()
        if callable(rich_extract):
            recovered, words = rich_extract(crop_path, page_number, bbox)
        else:
            recovered = self.fallback_extractor.extract_from_crop(
                crop_path, page_number, bbox
            )
        if not recovered or not recovered.strip():
            return extracted

        cleaned = self.normalize_raw_text(recovered)
        if not words and cleaned:
            words = tuple(synthesize_word_boxes_for_line(cleaned, bbox, clip_bbox=bbox))
        lang = detect_source_language(cleaned).gemma_code
        return ExtractedBlockContent(
            text=cleaned,
            mode="fallback_text",
            char_count=len(cleaned),
            garble_ratio=0.0,
            detected_language=lang,
            fallback_reason=None,
            words=words,
        )

    @classmethod
    def normalize_raw_text(cls, text: str) -> str:
        translated = _ZERO_WIDTH_RE.sub("", text.translate(_LIGATURE_MAP))
        normalized_lines = [
            _MULTI_SPACE_RE.sub(" ", line).strip()
            for line in translated.splitlines()
        ]
        return "\n".join(line for line in normalized_lines if line)

    @staticmethod
    def _span_raw_text(span: dict) -> str:
        direct = span.get("text")
        if isinstance(direct, str) and direct:
            return direct
        chars = span.get("chars")
        if isinstance(chars, list) and chars:
            return "".join(str(ch.get("c", "")) for ch in chars if isinstance(ch, dict))
        return ""

    def _collect_lines(self, raw_dict: dict) -> List[_ExtractedLine]:
        collected: List[_ExtractedLine] = []
        for block in raw_dict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = self._join_spans(spans)
                if not line_text:
                    continue
                line_bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                collected.append(
                    _ExtractedLine(
                        text=line_text,
                        bbox=(
                            float(line_bbox[0]),
                            float(line_bbox[1]),
                            float(line_bbox[2]),
                            float(line_bbox[3]),
                        ),
                    )
                )
        return collected

    def _collect_words(
        self, raw_dict: dict, clip_bbox: Tuple[float, float, float, float]
    ) -> Tuple[ExtractedWordBox, ...]:
        per_line_tokens: List[List[_MutableWordToken]] = []
        for block in raw_dict.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_chars: List[
                    Tuple[str, Optional[Tuple[float, float, float, float]]]
                ] = []
                prev_x1: Optional[float] = None
                prev_size: float = 10.0

                for span in spans:
                    size = float(span.get("size") or prev_size or 10.0)
                    chars = span.get("chars")
                    if isinstance(chars, list) and chars:
                        for char_item in chars:
                            if not isinstance(char_item, dict):
                                continue
                            raw_c = str(char_item.get("c", ""))
                            if not raw_c:
                                continue
                            norm = _ZERO_WIDTH_RE.sub(
                                "", raw_c.translate(_LIGATURE_MAP)
                            )
                            if not norm:
                                continue
                            cb = char_item.get("bbox", (0.0, 0.0, 0.0, 0.0))
                            cx0, cy0, cx1, cy1 = (
                                float(cb[0]),
                                float(cb[1]),
                                float(cb[2]),
                                float(cb[3]),
                            )
                            if line_chars and prev_x1 is not None:
                                prev_ch = line_chars[-1][0]
                                gap = cx0 - prev_x1
                                if (
                                    not prev_ch.isspace()
                                    and not norm[0].isspace()
                                    and gap > max(1.5, size * 0.22)
                                    and not (
                                        _is_cjk_char(prev_ch) and _is_cjk_char(norm[0])
                                    )
                                ):
                                    line_chars.append((" ", None))
                            if norm.isspace():
                                line_chars.append((" ", None))
                            else:
                                for expanded_ch in norm:
                                    line_chars.append(
                                        (expanded_ch, (cx0, cy0, cx1, cy1))
                                    )
                            prev_x1 = cx1
                    else:
                        span_text = _ZERO_WIDTH_RE.sub(
                            "", self._span_raw_text(span).translate(_LIGATURE_MAP)
                        )
                        if not span_text:
                            continue
                        sb = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
                        sx0, sy0, sx1, sy1 = (
                            float(sb[0]),
                            float(sb[1]),
                            float(sb[2]),
                            float(sb[3]),
                        )
                        if line_chars and prev_x1 is not None:
                            prev_ch = line_chars[-1][0]
                            gap = sx0 - prev_x1
                            if (
                                not prev_ch.isspace()
                                and not span_text[0].isspace()
                                and gap > max(1.5, size * 0.22)
                                and not (
                                    _is_cjk_char(prev_ch)
                                    and _is_cjk_char(span_text[0])
                                )
                            ):
                                line_chars.append((" ", None))
                        width = max(1.0, sx1 - sx0)
                        step = width / max(1, len(span_text))
                        for idx, ch in enumerate(span_text):
                            cx0 = sx0 + idx * step
                            cx1 = cx0 + step
                            if ch.isspace():
                                line_chars.append((" ", None))
                            else:
                                line_chars.append((ch, (cx0, sy0, cx1, sy1)))
                        prev_x1 = sx1
                    prev_size = size

                line_tokens = _tokenize_line_chars(line_chars, clip_bbox=clip_bbox)
                if line_tokens:
                    per_line_tokens.append(line_tokens)

        for idx in range(len(per_line_tokens) - 1):
            prev_tokens = per_line_tokens[idx]
            next_tokens = per_line_tokens[idx + 1]
            if (
                prev_tokens
                and next_tokens
                and prev_tokens[-1].trailing_hyphen
                and _LOWERCASE_HEAD_RE.match(next_tokens[0].text)
            ):
                rejoined = prev_tokens[-1].text + next_tokens[0].text
                prev_tokens[-1].text = rejoined
                next_tokens[0].text = rejoined

        return tuple(
            ExtractedWordBox(text=tok.text, bbox=tok.bbox)
            for line_toks in per_line_tokens
            for tok in line_toks
        )

    @classmethod
    def _join_spans(cls, spans: Sequence[dict]) -> str:
        parts: List[str] = []
        prev_x1: Optional[float] = None
        prev_size: float = 10.0

        for span in spans:
            raw_text = cls._span_raw_text(span)
            if not raw_text:
                continue
            text = _ZERO_WIDTH_RE.sub("", raw_text.translate(_LIGATURE_MAP))
            if not text:
                continue
            bbox = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
            x0 = float(bbox[0])
            x1 = float(bbox[2])
            size = float(span.get("size") or prev_size or 10.0)

            if parts and prev_x1 is not None:
                prev_tail = parts[-1][-1]
                curr_head = text[0]
                gap = x0 - prev_x1
                if (
                    not prev_tail.isspace()
                    and not curr_head.isspace()
                    and gap > max(1.5, size * 0.22)
                    and not (_is_cjk_char(prev_tail) and _is_cjk_char(curr_head))
                ):
                    parts.append(" ")

            parts.append(text)
            prev_x1 = x1
            prev_size = size

        return _MULTI_SPACE_RE.sub(" ", "".join(parts)).strip()

    @staticmethod
    def _join_lines(lines: Sequence[_ExtractedLine]) -> str:
        if not lines:
            return ""

        segments: List[str] = [lines[0].text]
        for index in range(1, len(lines)):
            prev_line = lines[index - 1]
            curr_line = lines[index]
            curr_text = curr_line.text
            if not curr_text:
                continue

            vertical_gap = curr_line.bbox[1] - prev_line.bbox[3]
            reference_height = max(prev_line.height, curr_line.height)

            if _LIST_ITEM_START_RE.match(curr_text):
                segments.append("\n" + curr_text)
                continue

            if vertical_gap > reference_height * 0.9:
                segments.append("\n\n" + curr_text)
                continue

            current_tail = segments[-1]
            if _HYPHENATED_TAIL_RE.search(current_tail) and _LOWERCASE_HEAD_RE.match(
                curr_text
            ):
                segments[-1] = current_tail[:-1] + curr_text
                continue

            if _is_cjk_char(current_tail[-1]) and _is_cjk_char(curr_text[0]):
                segments[-1] = current_tail + curr_text
            else:
                segments.append(" " + curr_text)

        return "".join(segments).strip()

    def _evaluate_text(self, text: str) -> ExtractedBlockContent:
        non_space = [ch for ch in text if not ch.isspace()]
        if not non_space:
            return ExtractedBlockContent(
                text="",
                mode="needs_fallback",
                char_count=0,
                garble_ratio=1.0,
                detected_language="en",
                fallback_reason="empty_text_layer",
            )

        garble_chars = 0
        meaningful_chars = 0
        for ch in non_space:
            cp = ord(ch)
            if (
                ch == "\ufffd"
                or (cp < 0x20 and ch not in "\n\r\t")
                or (0xE000 <= cp <= 0xF8FF)
            ):
                garble_chars += 1
            elif ch.isalnum() or _is_cjk_char(ch):
                meaningful_chars += 1

        garble_ratio = garble_chars / len(non_space)
        if meaningful_chars == 0 or garble_ratio > self.max_garble_ratio:
            return ExtractedBlockContent(
                text=text,
                mode="needs_fallback",
                char_count=len(text),
                garble_ratio=garble_ratio,
                detected_language="en",
                fallback_reason="garbled_font_encoding",
            )

        detected = detect_source_language(text)
        return ExtractedBlockContent(
            text=text,
            mode="native_text",
            char_count=len(text),
            garble_ratio=garble_ratio,
            detected_language=detected.gemma_code,
            fallback_reason=None,
        )
