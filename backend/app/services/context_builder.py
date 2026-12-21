from __future__ import annotations

import re
import statistics
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import fitz

from app.services.documents import DocumentStore, StoredBlock
from app.services.extractor import BlockExtractor


TranslationMode = Literal["paragraph", "sentence", "word"]

_ARXIV_STAMP_RE = re.compile(r"^arXiv:\d{4}\.\d+", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?;。！？；])\s+|(?<=[。！？；])"
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class _DocumentAnchor:
    title: str
    overview: str


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _truncate_head(text: str, limit: int) -> str:
    cleaned = _collapse_ws(text)
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit].rsplit(" ", 1)[0]
    return (cut if len(cut) >= limit // 2 else cleaned[:limit]).rstrip(" ,;:") + "..."


def _truncate_tail(text: str, limit: int) -> str:
    cleaned = _collapse_ws(text)
    if len(cleaned) <= limit:
        return cleaned
    tail = cleaned[-limit:]
    parts = tail.split(" ", 1)
    trimmed = parts[1] if len(parts) > 1 and len(parts[1]) >= limit // 2 else tail
    return "..." + trimmed.lstrip(" ,;:")


def extract_enclosing_sentence(
    paragraph_text: str, focus_word: str, max_chars: int = 320
) -> str:
    cleaned_para = _collapse_ws(paragraph_text)
    if not cleaned_para:
        return ""
    target = focus_word.strip()
    if not target:
        return _truncate_head(cleaned_para, max_chars)

    raw_sentences = [
        s.strip().rstrip(";；").strip()
        for s in _SENTENCE_SPLIT_RE.split(cleaned_para)
        if s and s.strip().rstrip(";；").strip()
    ]
    if not raw_sentences:
        return _truncate_head(cleaned_para, max_chars)

    escaped = re.escape(target)
    exact_re = re.compile(rf"(?<!\w){escaped}(?!\w)")
    ci_re = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)

    match_idx: Optional[int] = None
    for pattern in (exact_re, ci_re):
        for idx, sent in enumerate(raw_sentences):
            if pattern.search(sent):
                match_idx = idx
                break
        if match_idx is not None:
            break

    if match_idx is None:
        lowered = target.lower()
        for idx, sent in enumerate(raw_sentences):
            if lowered in sent.lower():
                match_idx = idx
                break

    if match_idx is None:
        return _truncate_head(cleaned_para, max_chars)

    chosen = raw_sentences[match_idx]
    if len(chosen) < 96:
        pieces: List[str] = []
        if match_idx > 0:
            pieces.append(raw_sentences[match_idx - 1])
        pieces.append(chosen)
        if len(" ".join(pieces)) < 160 and match_idx + 1 < len(raw_sentences):
            pieces.append(raw_sentences[match_idx + 1])
        chosen = " ".join(pieces)

    if len(chosen) <= max_chars:
        return chosen

    # Center window around focus_word inside chosen sentence if the sentence is very long.
    pos = chosen.lower().find(target.lower())
    if pos < 0:
        return _truncate_head(chosen, max_chars)
    half = max(40, (max_chars - len(target)) // 2)
    start = max(0, pos - half)
    end = min(len(chosen), pos + len(target) + half)
    snippet = chosen[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(chosen):
        snippet = snippet + "..."
    return snippet


def extract_exact_sentence(
    paragraph_text: str, focus_word: str = "", max_chars: int = 1200
) -> str:
    """Return only the single sentence containing focus_word (without padding neighbors)."""
    cleaned_para = _collapse_ws(paragraph_text)
    if not cleaned_para:
        return ""
    raw_sentences = [
        s.strip().rstrip(";；").strip()
        for s in _SENTENCE_SPLIT_RE.split(cleaned_para)
        if s and s.strip().rstrip(";；").strip()
    ]
    if not raw_sentences:
        return _truncate_head(cleaned_para, max_chars)

    target = focus_word.strip()
    if not target:
        return _truncate_head(raw_sentences[0], max_chars)

    escaped = re.escape(target)
    exact_re = re.compile(rf"(?<!\w){escaped}(?!\w)")
    ci_re = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)

    for pattern in (exact_re, ci_re):
        for sent in raw_sentences:
            if pattern.search(sent):
                return _truncate_head(sent, max_chars)

    lowered = target.lower()
    for sent in raw_sentences:
        if lowered in sent.lower():
            return _truncate_head(sent, max_chars)

    return _truncate_head(cleaned_para, max_chars)


def _sibling_context_excluding_sentence(
    paragraph_text: str, target_sentence: str, max_chars: int = 240
) -> str:
    cleaned_para = _collapse_ws(paragraph_text)
    cleaned_sent = _collapse_ws(target_sentence)
    if not cleaned_para:
        return ""
    if not cleaned_sent or cleaned_para == cleaned_sent:
        return ""
    raw_sentences = [
        s.strip().rstrip(";；").strip()
        for s in _SENTENCE_SPLIT_RE.split(cleaned_para)
        if s and s.strip().rstrip(";；").strip()
    ]
    siblings = [
        s for s in raw_sentences if s.lower() != cleaned_sent.lower()
    ]
    if not siblings:
        return ""
    return _truncate_head(" ".join(siblings), max_chars)


def build_web_article_context(
    *,
    page_title: str = "",
    article_summary: str = "",
    paragraph_text: str = "",
    prev_paragraph: str = "",
    next_paragraph: str = "",
    mode: TranslationMode = "paragraph",
    focus_word: str = "",
    target_sentence: str = "",
) -> str:
    """Build bounded document + surrounding context for live webpage translations."""
    clean_title = _truncate_head(page_title, 160) if page_title.strip() else ""
    clean_summary = _collapse_ws(article_summary)
    clean_para = _collapse_ws(paragraph_text)
    clean_prev = _collapse_ws(prev_paragraph)
    clean_next = _collapse_ws(next_paragraph)

    lines: List[str] = []
    if clean_title and not (mode == "paragraph" and clean_title.lower() == clean_para.lower()):
        lines.append(f"Document title: {clean_title}")

    if mode == "word":
        if clean_summary:
            lines.append(f"Article summary: {_truncate_head(clean_summary, 180)}")
        enclosing = extract_enclosing_sentence(
            clean_para, focus_word, max_chars=320
        )
        if enclosing:
            lines.append(f"Enclosing sentence: {enclosing}")
        if len(clean_para) < 90 and clean_prev:
            lines.append(f"Preceding context: {_truncate_tail(clean_prev, 120)}")
    elif mode == "sentence":
        sibling_ctx = _sibling_context_excluding_sentence(
            clean_para, target_sentence, max_chars=240
        )
        if sibling_ctx:
            lines.append(f"Surrounding paragraph context: {sibling_ctx}")
        elif clean_prev:
            lines.append(f"Preceding paragraph: {_truncate_tail(clean_prev, 160)}")
        if clean_summary and target_sentence and target_sentence[:60].lower() not in clean_summary.lower():
            lines.append(f"Article summary: {_truncate_head(clean_summary, 160)}")
    else:
        if clean_summary and not clean_para.startswith(clean_summary[:80]):
            lines.append(f"Article summary: {_truncate_head(clean_summary, 220)}")
        if clean_prev:
            lines.append(f"Preceding paragraph: {_truncate_tail(clean_prev, 180)}")
        if clean_next:
            lines.append(f"Following paragraph: {_truncate_head(clean_next, 150)}")
        if not lines and clean_para:
            lines.append(f"Article excerpt: {_truncate_head(clean_para, 180)}")

    return "\n".join(lines).strip()


class ArticleContextBuilder:
    """Assembles bounded document-level + local page/sentence context for every translation."""

    def __init__(self, store: DocumentStore) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._anchor_cache: Dict[str, _DocumentAnchor] = {}

    def invalidate_document(self, document_id: str) -> None:
        with self._lock:
            self._anchor_cache.pop(document_id, None)

    def build_context(
        self,
        document_id: str,
        block: StoredBlock,
        *,
        mode: TranslationMode = "paragraph",
        focus_word: str = "",
    ) -> str:
        anchor = self._get_or_extract_anchor(document_id)
        prev_text, next_text = self._get_neighbor_texts(document_id, block)

        lines: List[str] = []
        if anchor.title:
            lines.append(f"Document title: {anchor.title}")

        if mode == "word":
            if anchor.overview:
                lines.append(f"Article summary: {_truncate_head(anchor.overview, 180)}")
            enclosing = extract_enclosing_sentence(
                block.text, focus_word, max_chars=320
            )
            if enclosing:
                lines.append(f"Enclosing sentence: {enclosing}")
            if len(_collapse_ws(block.text)) < 90 and prev_text:
                lines.append(f"Preceding context: {_truncate_tail(prev_text, 120)}")
        elif mode == "sentence":
            norm_block = _collapse_ws(block.text)
            target_sent = extract_exact_sentence(norm_block, focus_word)
            sibling_ctx = _sibling_context_excluding_sentence(
                norm_block, target_sent, max_chars=240
            )
            if sibling_ctx:
                lines.append(f"Surrounding paragraph context: {sibling_ctx}")
            elif prev_text:
                lines.append(f"Preceding paragraph: {_truncate_tail(prev_text, 160)}")
            if anchor.overview and target_sent[:60].lower() not in anchor.overview.lower():
                lines.append(f"Article summary: {_truncate_head(anchor.overview, 160)}")
        else:
            norm_block = _collapse_ws(block.text)
            if anchor.overview and not norm_block.startswith(anchor.overview[:80]):
                lines.append(f"Article summary: {_truncate_head(anchor.overview, 220)}")
            if prev_text:
                lines.append(f"Preceding paragraph: {_truncate_tail(prev_text, 180)}")
            if next_text:
                lines.append(f"Following paragraph: {_truncate_head(next_text, 150)}")
            if not lines and norm_block:
                lines.append(
                    f"Article excerpt (page {block.page}): {_truncate_head(norm_block, 180)}"
                )

        return "\n".join(lines).strip()

    def _get_neighbor_texts(
        self, document_id: str, block: StoredBlock
    ) -> Tuple[str, str]:
        try:
            page_blocks = self.store.get_blocks_for_pages(document_id, [block.page])
        except Exception:
            return "", ""

        ordered = sorted(
            page_blocks, key=lambda item: (item.page, item.bbox[1], item.bbox[0])
        )
        idx = next(
            (i for i, item in enumerate(ordered) if item.block_id == block.block_id),
            None,
        )
        if idx is None:
            return "", ""

        prev_text = ""
        for prev_i in range(idx - 1, -1, -1):
            candidate = ordered[prev_i].text.strip()
            if candidate:
                prev_text = candidate
                break

        next_text = ""
        for next_i in range(idx + 1, len(ordered)):
            candidate = ordered[next_i].text.strip()
            if candidate:
                next_text = candidate
                break

        return prev_text, next_text

    def _get_or_extract_anchor(self, document_id: str) -> _DocumentAnchor:
        with self._lock:
            cached = self._anchor_cache.get(document_id)
        if cached is not None and (cached.title or cached.overview):
            return cached

        anchor = self._extract_anchor_from_pdf(document_id)
        if anchor.title or anchor.overview:
            with self._lock:
                self._anchor_cache[document_id] = anchor
        return anchor

    def _extract_anchor_from_pdf(self, document_id: str) -> _DocumentAnchor:
        fallback_title = ""
        page1_stored_texts: List[str] = []
        try:
            metadata = self.store.read_metadata(document_id)
            stem = Path(metadata.filename).stem.replace("_", " ").replace("-", " ").strip()
            if stem and stem.lower() not in {"document", "paper", "source"}:
                fallback_title = _truncate_head(stem, 140)
            page1_stored_texts = [
                b.text.strip()
                for b in metadata.blocks
                if b.page == 1 and b.text and b.text.strip()
            ]
        except Exception:
            pass

        pdf_path: Optional[Path] = None
        try:
            candidate = self.store.source_pdf_path(document_id)
            if candidate.is_file():
                pdf_path = candidate
        except Exception:
            pdf_path = None

        title = ""
        overview = ""
        if pdf_path is not None:
            try:
                with fitz.open(pdf_path) as pdf:
                    if pdf.page_count >= 1:
                        page = pdf[0]
                        page_height = float(page.rect.height or 792.0)
                        raw = page.get_text("dict", sort=True)
                        line_records: List[Tuple[str, float, float]] = []
                        for blk in raw.get("blocks", []):
                            if blk.get("type", 0) != 0:
                                continue
                            for ln in blk.get("lines", []):
                                spans = ln.get("spans", [])
                                if not spans:
                                    continue
                                raw_txt = " ".join(
                                    str(sp.get("text", "")).strip()
                                    for sp in spans
                                    if str(sp.get("text", "")).strip()
                                )
                                cleaned = BlockExtractor.normalize_raw_text(raw_txt)
                                if not cleaned or _ARXIV_STAMP_RE.match(cleaned):
                                    continue
                                max_sz = max(
                                    (float(sp.get("size") or 10.0) for sp in spans),
                                    default=10.0,
                                )
                                y0 = float(ln.get("bbox", (0.0, 0.0, 0.0, 0.0))[1])
                                line_records.append((cleaned, max_sz, y0))

                        if line_records:
                            body_sizes = [
                                sz for txt, sz, _ in line_records if len(txt) >= 24
                            ] or [sz for _, sz, _ in line_records]
                            median_sz = statistics.median(body_sizes)
                            title_parts: List[str] = []
                            body_parts: List[str] = []
                            for txt, sz, y0 in line_records:
                                if (
                                    not body_parts
                                    and y0 <= page_height * 0.42
                                    and sz >= median_sz * 1.16
                                    and len(" ".join(title_parts)) < 180
                                ):
                                    title_parts.append(txt)
                                elif len(txt) >= 20 or body_parts:
                                    body_parts.append(txt)
                                    if len(" ".join(body_parts)) >= 300:
                                        break
                            if title_parts:
                                title = _truncate_head(" ".join(title_parts), 160)
                            if body_parts:
                                overview = _truncate_head(" ".join(body_parts), 240)
                            elif line_records:
                                overview = _truncate_head(
                                    " ".join(t for t, _, _ in line_records[:4]), 240
                                )
            except Exception:
                pass

        if not overview and page1_stored_texts:
            overview = _truncate_head(" ".join(page1_stored_texts[:2]), 240)
        if not title:
            title = fallback_title

        return _DocumentAnchor(title=title, overview=overview)
