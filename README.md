# pyocr-cli
CLI OCR tool in Python with image preprocessing (grayscale, denoise, threshold, deskew), per-word confidence scoring, and batch folder support. Built with Tesseract + OpenCV.
# pyocr-cli

A command-line OCR tool in Python that preprocesses images for better
accuracy and reports per-word confidence scores.

Raw OCR on messy scans (phone photos, low-contrast receipts, slightly
rotated pages) gives poor results. This tool applies a preprocessing
pipeline and reports how confident it is about each word.

## Features

- OCR single images or whole folders
- Optional preprocessing: grayscale -> denoise -> threshold -> deskew
- Per-word confidence scores; flags low-confidence words
- Plain text or JSON output
- Batch summary with average confidence

## Requirements

- Python 3.8+
- The **Tesseract OCR** program installed on your system (not just the pip package)
  - Windows: https://github.com/UB-Mannheim/tesseract/wiki
  - Linux: `sudo apt install tesseract-ocr`
  - macOS: `brew install tesseract`

## Setup

    pip install -r requirements.txt

On Windows, open `ocr/engine.py` and set the `tesseract_cmd` path to
where you installed Tesseract.

## Usage

    # Basic OCR
    python main.py path/to/image.png

    # With preprocessing
    python main.py path/to/image.png --preprocess

    # JSON output
    python main.py path/to/image.png --preprocess --json

    # Whole folder
    python main.py path/to/folder/ --preprocess

## Benchmark

Tested on 20 self-collected images (notes, receipts, textbook pages,
screenshots). Word-level match against manually typed reference text:

| Mode               | Mean word match | Mean confidence |
|--------------------|-----------------|-----------------|
| Raw OCR            | XX%             | XX%             |
| With preprocessing | XX%             | XX%             |

## Example

    $ python main.py sample.png --preprocess
    === sample.png ===
    Preprocessed: True
    Mean confidence: 91.4%
    --- Text ---
    Invoice #2041
    Total: 1,250.00

    --- Low confidence words (2) ---
    1,250.00, 2041

## Project structure

    ocr/preprocess.py   image cleaning
    ocr/engine.py       Tesseract wrapper + confidence
    ocr/evaluate.py     accuracy comparison helper
    main.py             CLI entry point
