#!/usr/bin/env python3
"""Korean-aware OCR extractor for image/PDF documents.

This script combines OCR output with lightweight Korean post-correction
heuristics so it can produce cleaner text than plain OCR-only pipelines.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from PIL import Image, ImageOps

LOGGER = logging.getLogger("korean_ocr_extractor")

# Common OCR confusion pairs seen in Korean/English mixed documents.
CONFUSION_MAP = {
    "0": ["O", "ㅇ"],
    "O": ["0", "ㅇ"],
    "1": ["l", "I", "ㅣ"],
    "l": ["1", "I", "ㅣ"],
    "I": ["1", "l", "ㅣ"],
    "5": ["S"],
    "S": ["5"],
    "8": ["B"],
    "B": ["8"],
    "|": ["ㅣ", "I", "l"],
}

TOKEN_RE = re.compile(r"\S+")


@dataclass
class OcrToken:
    text: str
    confidence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract text from PDF/images with Korean-aware post-correction"
    )
    parser.add_argument("input", type=Path, help="Input image or PDF path")
    parser.add_argument("output", type=Path, help="Output .txt path")
    parser.add_argument(
        "--lang", default="kor+eng", help="Tesseract language(s), default: kor+eng"
    )
    parser.add_argument(
        "--force-ocr",
        action="store_true",
        help="Force OCR even when searchable PDF text exists",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=70.0,
        help="Post-correct words with confidence <= this value",
    )
    parser.add_argument(
        "--dict",
        dest="dict_path",
        type=Path,
        help="Optional newline-separated Korean domain dictionary",
    )
    parser.add_argument(
        "--max-substitutions",
        type=int,
        default=2,
        help="Max confusion-substitutions per word during correction",
    )
    parser.add_argument("--debug", action="store_true", help="Verbose logs")
    return parser.parse_args()


def is_hangul_syllable(ch: str) -> bool:
    code = ord(ch)
    return 0xAC00 <= code <= 0xD7A3


def text_quality_score(text: str, lexicon: set[str]) -> float:
    """Score text by Korean plausibility and optional lexicon match."""
    if not text:
        return -1.0

    hangul_count = sum(1 for c in text if is_hangul_syllable(c))
    ascii_count = sum(1 for c in text if c.isascii() and c.isalpha())
    digit_count = sum(1 for c in text if c.isdigit())
    other_count = len(text) - hangul_count - ascii_count - digit_count

    ratio = hangul_count / len(text)
    lex_bonus = 0.35 if text in lexicon else 0.0

    # Prefer valid Hangul-rich tokens and penalize symbols/noise.
    return ratio * 1.4 + ascii_count * 0.03 + lex_bonus - other_count * 0.15


def generate_candidates(word: str, max_substitutions: int) -> set[str]:
    if not word:
        return {word}

    choices: List[List[str]] = []
    for ch in word:
        options = [ch]
        options.extend(CONFUSION_MAP.get(ch, []))
        choices.append(options)

    candidates = set()
    for combo in itertools.product(*choices):
        candidate = "".join(combo)
        substitutions = sum(1 for a, b in zip(word, candidate) if a != b)
        if substitutions <= max_substitutions:
            candidates.add(candidate)
    return candidates


def correct_token(token: OcrToken, lexicon: set[str], max_substitutions: int) -> str:
    source = token.text.strip()
    if not source:
        return source

    best = source
    best_score = text_quality_score(source, lexicon)

    for candidate in generate_candidates(source, max_substitutions=max_substitutions):
        score = text_quality_score(candidate, lexicon)
        if score > best_score:
            best = candidate
            best_score = score

    return best


def load_lexicon(path: Path | None) -> set[str]:
    if not path:
        return set()
    items = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    LOGGER.info("Loaded %d dictionary entries from %s", len(items), path)
    return items


def preprocess_image(image: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(image)
    # Mild binarization improves OCR robustness on scanned pages.
    return gray.point(lambda p: 255 if p > 170 else 0)


def extract_searchable_pdf_text(input_path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(input_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(page.strip() for page in pages if page.strip())


def pdf_to_images(input_path: Path) -> Iterable[Image.Image]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(input_path))
    for index in range(len(pdf)):
        page = pdf[index]
        bitmap = page.render(scale=2.0)
        pil = bitmap.to_pil()
        yield pil


def image_to_tokens(image: Image.Image, lang: str) -> list[OcrToken]:
    import pytesseract

    data = pytesseract.image_to_data(
        image,
        lang=lang,
        config="--oem 1 --psm 6",
        output_type=pytesseract.Output.DICT,
    )

    tokens: list[OcrToken] = []
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        cleaned = text.strip()
        if not cleaned:
            continue
        try:
            confidence = float(conf)
        except (ValueError, TypeError):
            confidence = -1.0
        tokens.append(OcrToken(cleaned, confidence))

    return tokens


def extract_from_image_file(input_path: Path, lang: str) -> list[OcrToken]:
    with Image.open(input_path) as img:
        preprocessed = preprocess_image(img)
    return image_to_tokens(preprocessed, lang)


def extract_from_pdf_ocr(input_path: Path, lang: str) -> list[OcrToken]:
    all_tokens: list[OcrToken] = []
    for image in pdf_to_images(input_path):
        preprocessed = preprocess_image(image)
        all_tokens.extend(image_to_tokens(preprocessed, lang))
    return all_tokens


def run() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    lexicon = load_lexicon(args.dict_path)
    input_path = args.input

    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")

    suffix = input_path.suffix.lower()
    text_output = ""

    if suffix == ".pdf" and not args.force_ocr:
        try:
            searchable = extract_searchable_pdf_text(input_path)
            if searchable:
                LOGGER.info("Using embedded searchable PDF text (use --force-ocr to override)")
                text_output = searchable
        except Exception as exc:
            LOGGER.warning("Searchable PDF extraction failed, fallback to OCR: %s", exc)

    if not text_output:
        if suffix == ".pdf":
            tokens = extract_from_pdf_ocr(input_path, lang=args.lang)
        else:
            tokens = extract_from_image_file(input_path, lang=args.lang)

        corrected = []
        for token in tokens:
            if token.confidence <= args.conf_threshold:
                corrected.append(correct_token(token, lexicon, args.max_substitutions))
            else:
                corrected.append(token.text)
        text_output = " ".join(corrected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text_output + "\n", encoding="utf-8")
    LOGGER.info("Wrote %d chars to %s", len(text_output), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
