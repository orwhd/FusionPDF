from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import fitz
import httpx
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings
from app.services.layout import LayoutBlock, PaddleLayoutService
from app.services.translation import TranslationService


PROVIDER_API_KEY_ENV = "FUSIONPDF_PROVIDER_API_KEY"


def _payload(result: Any) -> Dict[str, Any]:
    value = getattr(result, "json", result)
    if callable(value):
        value = value()
    if isinstance(value, dict) and isinstance(value.get("res"), dict):
        return value["res"]
    return value if isinstance(value, dict) else {}


def _recognize(recognition: Any, image_path: Path) -> Dict[str, Any]:
    started = time.perf_counter()
    payload = _payload(list(recognition.predict(str(image_path)))[0])
    return {
        "text": str(payload.get("rec_text", "") or "").strip(),
        "score": float(payload.get("rec_score", 0.0) or 0.0),
        "latency_seconds": time.perf_counter() - started,
    }


def _detect_lines(detection: Any, image_path: Path) -> Dict[str, Any]:
    started = time.perf_counter()
    payload = _payload(list(detection.predict(str(image_path)))[0])
    polygons = [
        [[float(point[0]), float(point[1])] for point in polygon]
        for polygon in (payload.get("dt_polys", []) or [])
    ]
    polygons.sort(
        key=lambda polygon: (
            min(point[1] for point in polygon),
            min(point[0] for point in polygon),
        )
    )
    scores = payload.get("dt_scores", []) or []
    return {
        "polygons": polygons,
        "scores": [float(score) for score in scores],
        "latency_seconds": time.perf_counter() - started,
    }


def _crop_polygon(source: Path, polygon: Sequence[Sequence[float]], output: Path) -> None:
    with Image.open(source) as image:
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        left = max(0, int(min(xs)))
        top = max(0, int(min(ys)))
        right = min(image.width, int(max(xs)) + 1)
        bottom = min(image.height, int(max(ys)) + 1)
        image.crop((left, top, right, bottom)).save(output)


def _ocr_crop(recognition: Any, image_path: Path) -> Dict[str, Any]:
    result = _recognize(recognition, image_path)
    return {
        "text": result["text"],
        "score": result["score"],
        "line_count": 1 if result["text"] else 0,
        "latency_seconds": result["latency_seconds"],
    }


def _ocr_detect_rec(
    detection: Any,
    recognition: Any,
    image_path: Path,
    temporary_directory: Path,
) -> Dict[str, Any]:
    detected = _detect_lines(detection, image_path)
    texts: List[str] = []
    scores: List[float] = []
    recognition_latency = 0.0
    for index, polygon in enumerate(detected["polygons"]):
        line_path = temporary_directory / f"{image_path.stem}-line-{index}.png"
        _crop_polygon(image_path, polygon, line_path)
        line = _recognize(recognition, line_path)
        if line["text"]:
            texts.append(line["text"])
        scores.append(line["score"])
        recognition_latency += line["latency_seconds"]
    return {
        "text": "\n".join(texts),
        "score": statistics.fmean(scores) if scores else 0.0,
        "line_count": len(detected["polygons"]),
        "latency_seconds": detected["latency_seconds"] + recognition_latency,
        "detection_scores": detected["scores"],
        "recognition_scores": scores,
    }


def _text_messages(text: str, target_language: str, source_language: str) -> List[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a professional document translation engine. "
                "Translate the supplied OCR text faithfully into the target language. "
                "Preserve paragraph separation, line breaks, and bullet/list structure. "
                "Return only the translated text."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Source language: {source_language}. "
                f"Target language: {target_language}.\n\n{text}"
            ),
        },
    ]


async def _call_provider(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[dict[str, Any]],
    max_tokens: int,
) -> Dict[str, Any]:
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"
    started = time.perf_counter()
    response = await client.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": messages, "max_tokens": max_tokens},
    )
    response.raise_for_status()
    payload = response.json()
    content = payload["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("Only string chat completion content is supported by the benchmark")
    return {
        "text": content,
        "latency_seconds": time.perf_counter() - started,
        "usage": payload.get("usage"),
        "request_path": endpoint,
        "model": model,
    }


def _edit_distance(first: str, second: str) -> int:
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for first_index, first_char in enumerate(first, start=1):
        current = [first_index]
        for second_index, second_char in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[second_index] + 1,
                    previous[second_index - 1] + (first_char != second_char),
                )
            )
        previous = current
    return previous[-1]


def _cer(reference: str, hypothesis: str) -> Optional[float]:
    if not reference:
        return None
    return _edit_distance(reference, hypothesis) / len(reference)


def _wer(reference: str, hypothesis: str) -> Optional[float]:
    reference_words = reference.split()
    if not reference_words:
        return None
    return _edit_distance(reference_words, hypothesis.split()) / len(reference_words)


def _cost(
    usage: Optional[dict[str, Any]],
    input_cost_per_million: Optional[float],
    output_cost_per_million: Optional[float],
) -> Optional[float]:
    if usage is None or input_cost_per_million is None or output_cost_per_million is None:
        return None
    prompt_tokens = float(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = float(usage.get("completion_tokens", 0) or 0)
    return (
        prompt_tokens * input_cost_per_million
        + completion_tokens * output_cost_per_million
    ) / 1_000_000


def _provider_api_key(env_name: str, environ: Optional[dict[str, str]] = None) -> Optional[str]:
    values = os.environ if environ is None else environ
    value = values.get(env_name, "").strip()
    return value or None


def _sanitize_error_message(exc: Exception, secrets: Sequence[Optional[str]]) -> str:
    message = str(exc)
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message


def _reference_text(
    references: Dict[str, List[str]], page: int, block_index: int
) -> Optional[str]:
    page_references = references.get(str(page), [])
    if block_index >= len(page_references):
        return None
    return page_references[block_index]


async def _run(args: argparse.Namespace) -> Dict[str, Any]:
    settings = Settings.from_env(
        {
            "BACKEND_DATA_DIR": str(args.temporary_root / "documents"),
            "LAYOUT_MODEL_NAME": args.layout_model,
            "LAYOUT_CONFIDENCE_THRESHOLD": str(args.layout_threshold),
            "LAYOUT_DEVICE": "cpu",
        }
    )
    layout = PaddleLayoutService(settings)
    recognition = None
    detection = None
    if any(mode in args.mode for mode in ("ocr_crop_llm", "ocr_detect_rec_llm")):
        from paddleocr import TextRecognition

        recognition = TextRecognition(model_name=args.rec_model, device="cpu")
    if "ocr_detect_rec_llm" in args.mode:
        from paddleocr import TextDetection

        detection = TextDetection(model_name=args.det_model, device="cpu")

    provider_api_key = _provider_api_key(args.provider_api_key_env)
    provider_ready = bool(args.provider_base_url and provider_api_key and args.provider_model)
    references = {}
    if args.reference_json:
        references = json.loads(args.reference_json.read_text(encoding="utf-8"))

    output_records: List[Dict[str, Any]] = []
    provider_client = httpx.AsyncClient(timeout=args.provider_timeout_seconds)
    try:
        for page in args.pages:
            page_directory = args.temporary_root / f"page-{page}"
            page_directory.mkdir(parents=True, exist_ok=True)
            blocks = layout.analyze(
                "00000000-0000-4000-8000-000000000000",
                args.pdf,
                [page],
                page_directory,
            )
            for block_index, block in enumerate(blocks):
                crop_path = page_directory / block.crop_filename
                common = {
                    "page": page,
                    "block_index": block_index,
                    "block_id": block.block_id,
                    "bbox": list(block.bbox),
                    "layout_confidence": block.confidence,
                    "reference_text": _reference_text(references, page, block_index),
                }
                for mode in args.mode:
                    record = {**common, "mode": mode}
                    started = time.perf_counter()
                    try:
                        if mode == "image_llm":
                            messages = TranslationService._translation_messages(
                                base64.b64encode(crop_path.read_bytes()).decode("ascii"),
                                args.target_language,
                                args.source_language,
                            )
                            record["ocr"] = None
                        elif mode == "ocr_crop_llm":
                            record["ocr"] = _ocr_crop(recognition, crop_path)
                            messages = _text_messages(
                                record["ocr"]["text"],
                                args.target_language,
                                args.source_language,
                            )
                        else:
                            record["ocr"] = _ocr_detect_rec(
                                detection,
                                recognition,
                                crop_path,
                                page_directory,
                            )
                            messages = _text_messages(
                                record["ocr"]["text"],
                                args.target_language,
                                args.source_language,
                            )

                        should_fallback = bool(
                            record["ocr"] is not None
                            and (
                                not record["ocr"]["text"]
                                or record["ocr"]["score"] < args.fallback_threshold
                            )
                        )
                        record["fallback"] = should_fallback
                        if should_fallback:
                            record["fallback_reason"] = "empty_or_low_confidence_ocr"
                            messages = TranslationService._translation_messages(
                                base64.b64encode(crop_path.read_bytes()).decode("ascii"),
                                args.target_language,
                                args.source_language,
                            )

                        if provider_ready:
                            provider_result = await _call_provider(
                                provider_client,
                                args.provider_base_url,
                                provider_api_key,
                                args.provider_model,
                                messages,
                                args.provider_max_tokens,
                            )
                            record["provider"] = {
                                key: value
                                for key, value in provider_result.items()
                                if key != "request_path"
                            }
                            record["translation"] = provider_result["text"]
                            record["usage"] = provider_result["usage"]
                            record["cost"] = _cost(
                                provider_result["usage"],
                                args.input_cost_per_million,
                                args.output_cost_per_million,
                            )
                        else:
                            record["provider"] = None
                            record["translation"] = None
                            record["usage"] = None
                            record["cost"] = None
                    except Exception as exc:
                        record["error"] = {
                            "type": type(exc).__name__,
                            "message": _sanitize_error_message(
                                exc, [provider_api_key]
                            ),
                        }
                    record["total_latency_seconds"] = time.perf_counter() - started
                    reference = record.get("reference_text")
                    ocr = record.get("ocr")
                    if reference and ocr:
                        record["ocr_cer"] = _cer(reference, ocr["text"])
                        record["ocr_wer"] = _wer(reference, ocr["text"])
                    output_records.append(record)
    finally:
        await provider_client.aclose()

    return {
        "pdf": str(args.pdf),
        "pages": args.pages,
        "rec_model": args.rec_model,
        "det_model": args.det_model,
        "modes": args.mode,
        "provider_configured": provider_ready,
        "fallback_threshold": args.fallback_threshold,
        "records": output_records,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--pages", default="1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout-model", default="PP-DocLayout_plus-L")
    parser.add_argument("--layout-threshold", type=float, default=0.6)
    parser.add_argument("--rec-model", default="PP-OCRv6_medium_rec")
    parser.add_argument("--det-model", default="PP-OCRv5_server_det")
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=["image_llm", "ocr_crop_llm", "ocr_detect_rec_llm"],
        default=["image_llm", "ocr_crop_llm", "ocr_detect_rec_llm"],
    )
    parser.add_argument("--target-language", default="Simplified Chinese")
    parser.add_argument("--source-language", default="auto")
    parser.add_argument("--fallback-threshold", type=float, default=0.8)
    parser.add_argument("--provider-base-url")
    parser.add_argument("--provider-api-key-env", default=PROVIDER_API_KEY_ENV)
    parser.add_argument("--provider-model")
    parser.add_argument("--provider-timeout-seconds", type=float, default=90.0)
    parser.add_argument("--provider-max-tokens", type=int, default=2048)
    parser.add_argument("--input-cost-per-million", type=float)
    parser.add_argument("--output-cost-per-million", type=float)
    parser.add_argument("--reference-json", type=Path)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    args.pages = [int(page.strip()) for page in args.pages.split(",") if page.strip()]
    if not args.pages:
        parser.error("--pages must contain at least one page")

    with tempfile.TemporaryDirectory() as temporary_directory:
        args.temporary_root = Path(temporary_directory)
        result = asyncio.run(_run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "output": str(args.output),
            "records": len(result["records"]),
            "provider_configured": result["provider_configured"],
            "rec_model": result["rec_model"],
        },
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
