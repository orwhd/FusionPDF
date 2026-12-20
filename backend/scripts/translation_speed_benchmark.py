#!/usr/bin/env python3
"""Reproducible end-to-end backend translation speed benchmark for FusionPDF."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import pymupdf as fitz
from dotenv import dotenv_values
from starlette.datastructures import UploadFile

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.services.documents import DocumentStore, StoredBlock
from app.services.translation import TranslationService


BENCHMARK_BLOCKS = [
    {
        "key": "short_caption_zh",
        "label": "Short Line (EN -> ZH, 7 words)",
        "target_language": "Simplified Chinese",
        "text": "Anonymous author draft | 8 November 2026",
    },
    {
        "key": "medium_intro_zh",
        "label": "Medium Body Paragraph (EN -> ZH, 82 words)",
        "target_language": "Simplified Chinese",
        "text": (
            "A reader working through a scientific paper may recognize most of a paragraph "
            "while remaining uncertain about a qualification, a technical term, or the relationship "
            "between a claim and a nearby figure. Translation can help resolve that uncertainty. "
            "It also creates an interaction problem: the reader must decide what to translate, "
            "inspect the result, and reconnect it to the source passage. The cost of this sequence "
            "depends on where assistance appears, how long it remains available, and whether it "
            "arrives before the reader has moved elsewhere."
        ),
    },
    {
        "key": "long_abstract_zh",
        "label": "Long Academic Abstract (EN -> ZH, 169 words)",
        "target_language": "Simplified Chinese",
        "text": (
            "Reading a scientific paper across languages involves repeatedly moving between "
            "unfamiliar prose, a translation, and the original evidence. Existing translation "
            "tools provide access to translated content, but access alone does not specify how "
            "readers should request assistance, maintain their place, and return to the source "
            "under variable response delays. We present FusionPDF, an implemented PDF reader "
            "that turns detected paragraphs into translation targets while retaining the original "
            "page. Pointer entry or keyboard focus requests a paragraph translation, which appears "
            "near the interaction location. A local service detects document regions and supplies "
            "paragraph content to a local language model engine. The same reader implementation "
            "runs as a Chrome extension and a web application against a shared local API. We use "
            "the prototype to formulate a design investigation of translation placement, visibility "
            "duration, and latency during scientific reading. We specify controlled comparisons "
            "that hold translation content constant and distinguish task performance, source "
            "verification, and technical reliability. The present draft establishes the system, "
            "research questions, and evaluation protocol; the effects on readers remain to be "
            "determined from the study data."
        ),
    },
    {
        "key": "multilingual_ja",
        "label": "Multilingual Medium Paragraph (EN -> JA, 66 words)",
        "target_language": "Japanese",
        "text": (
            "These concerns are especially visible in scientific PDFs. Meaning is distributed "
            "across paragraphs, captions, equations, columns, and page boundaries. Selecting text "
            "can be difficult when the document is scanned or when extraction crosses columns. "
            "A translation placed in a separate application introduces another location to search. "
            "A translation overlaid on the page may obscure evidence, whereas a transient tooltip "
            "preserves the original page layout."
        ),
    },
    {
        "key": "multilingual_fr",
        "label": "Multilingual Medium Paragraph (EN -> FR, 66 words)",
        "target_language": "French",
        "text": (
            "These concerns are especially visible in scientific PDFs. Meaning is distributed "
            "across paragraphs, captions, equations, columns, and page boundaries. Selecting text "
            "can be difficult when the document is scanned or when extraction crosses columns. "
            "A translation placed in a separate application introduces another location to search. "
            "A translation overlaid on the page may obscure evidence, whereas a transient tooltip "
            "preserves the original page layout."
        ),
    },
]

PAGE_BATCH_TEXTS = [
    "Anonymous author draft | 8 November 2026",
    (
        "Research draft. This manuscript describes an implemented prototype and a proposed "
        "evaluation. Empirical outcomes must be completed from the actual study records before submission."
    ),
    BENCHMARK_BLOCKS[2]["text"],
    "Keywords: interactive documents; cross-language reading; scientific PDFs; machine translation; reading interfaces.",
    BENCHMARK_BLOCKS[1]["text"],
    BENCHMARK_BLOCKS[3]["text"],
]


def _make_dummy_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((36, 72), "Benchmark PDF")
    try:
        return doc.tobytes()
    finally:
        doc.close()


async def run_benchmark(label: str, port: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fusionpdf-speed-bench-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        file_env = {
            k: v
            for k, v in dotenv_values(BACKEND_ROOT / ".env").items()
            if v is not None
        }
        settings = Settings.from_env(
            {
                **file_env,
                **dict(__import__("os").environ),
                "BACKEND_DATA_DIR": str(tmp_path / "data"),
                "LLAMA_SERVER_PORT": str(port),
                "ENABLE_PAGE_PREFETCH": "false",
            }
        )
        store = DocumentStore(settings)
        service = TranslationService(settings, store)

        try:
            t_boot = time.perf_counter()
            await service.engine.ensure_ready()
            # Run one tiny warmup inference so Metal pipelines are compiled
            upload = UploadFile(filename="bench.pdf", file=io.BytesIO(_make_dummy_pdf()))
            meta = await store.create_from_upload(upload)
            doc_id = meta.document_id

            warmup_block = StoredBlock(
                block_id="00000000-0000-4000-8000-000000000099",
                page=1,
                bbox=[10, 10, 200, 40],
                confidence=0.99,
                text="Warmup test.",
                detected_language="en",
            )
            store.replace_blocks_for_pages(doc_id, [1], [warmup_block])
            await service.translate_blocks(
                doc_id, [warmup_block.block_id], target_language="Simplified Chinese"
            )
            boot_and_warmup_ms = (time.perf_counter() - t_boot) * 1000.0
            service.invalidate_document(doc_id)

            stored_blocks: List[StoredBlock] = []
            for idx, item in enumerate(BENCHMARK_BLOCKS, start=1):
                stored_blocks.append(
                    StoredBlock(
                        block_id=f"00000000-0000-4000-8000-{idx:012d}",
                        page=1,
                        bbox=[10, idx * 20, 400, idx * 20 + 18],
                        confidence=0.99,
                        text=item["text"],
                        detected_language="en",
                    )
                )
            store.replace_blocks_for_pages(doc_id, [1], stored_blocks)

            case_results: List[Dict[str, Any]] = []
            for item, block in zip(BENCHMARK_BLOCKS, stored_blocks):
                service.invalidate_document(doc_id)
                t0 = time.perf_counter()
                res = await service.translate_blocks(
                    doc_id,
                    [block.block_id],
                    target_language=item["target_language"],
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                out_text = res[0].text
                case_results.append(
                    {
                        "key": item["key"],
                        "label": item["label"],
                        "target_language": item["target_language"],
                        "source_chars": len(item["text"]),
                        "output_chars": len(out_text),
                        "latency_ms": round(elapsed_ms, 1),
                        "output_preview": out_text[:160],
                    }
                )
                print(
                    f"  [{item['key']}] {elapsed_ms:7.1f} ms | out={len(out_text)} chars | {out_text[:70]}...",
                    flush=True,
                )

            # Warm cache hit measurement
            t_hit = time.perf_counter()
            await service.translate_blocks(
                doc_id,
                [stored_blocks[-1].block_id],
                target_language=BENCHMARK_BLOCKS[-1]["target_language"],
            )
            cache_hit_ms = (time.perf_counter() - t_hit) * 1000.0

            # Full-page 6-block prefetch throughput measurement
            service.scheduler.enable_prefetch = True
            service.invalidate_document(doc_id)
            page_blocks = [
                StoredBlock(
                    block_id=f"00000000-0000-4000-8000-{100 + i:012d}",
                    page=2,
                    bbox=[10, i * 20, 400, i * 20 + 18],
                    confidence=0.99,
                    text=txt,
                    detected_language="en",
                )
                for i, txt in enumerate(PAGE_BATCH_TEXTS, start=1)
            ]
            store.replace_blocks_for_pages(doc_id, [2], page_blocks)

            t_page = time.perf_counter()
            # User hovers block 1 on page 2 -> triggers P0 on block 1 + P1 prefetch on blocks 2..6
            await service.translate_blocks(
                doc_id,
                [page_blocks[0].block_id],
                target_language="Simplified Chinese",
            )
            while service.scheduler.cache_size < len(page_blocks):
                await asyncio.sleep(0.02)
            full_page_prefetch_ms = (time.perf_counter() - t_page) * 1000.0
            print(
                f"  [full_page_6_blocks_zh] {full_page_prefetch_ms:7.1f} ms total to translate all 6 blocks",
                flush=True,
            )

            latencies = [c["latency_ms"] for c in case_results]
            summary = {
                "round_label": label,
                "model_id": settings.local_model_id,
                "mt_profile": settings.local_mt_profile,
                "boot_and_warmup_ms": round(boot_and_warmup_ms, 1),
                "cases": case_results,
                "mean_single_block_ms": round(statistics.fmean(latencies), 1),
                "max_single_block_ms": round(max(latencies), 1),
                "full_page_6_blocks_ms": round(full_page_prefetch_ms, 1),
                "warm_cache_hit_ms": round(cache_hit_ms, 3),
            }
            return summary
        finally:
            await service.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="Round label")
    parser.add_argument("--port", type=int, default=18089, help="Benchmark llama-server port")
    parser.add_argument("--output", required=True, help="JSON output path")
    args = parser.parse_args()

    print(f"=== Running Benchmark: {args.label} ===", flush=True)
    result = asyncio.run(run_benchmark(args.label, args.port))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Summary [{args.label}]: mean={result['mean_single_block_ms']} ms | "
        f"max(abstract)={result['max_single_block_ms']} ms | "
        f"full_page_6={result['full_page_6_blocks_ms']} ms | "
        f"cache_hit={result['warm_cache_hit_ms']} ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
