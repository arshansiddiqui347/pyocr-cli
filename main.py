"""
pyocr-cli — OCR tool with preprocessing and self-evaluation.

Usage examples:
  python main.py image.png
  python main.py image.png --preprocess
  python main.py image.png --preprocess --json
  python main.py folder_of_images/ --preprocess
"""

import argparse
import json
import os
import sys

import cv2

from ocr.preprocess import full_pipeline
from ocr.engine import ocr_image, low_confidence_words


def process_single(path, use_preprocess, as_json):
    image = cv2.imread(path)
    if image is None:
        print(f"[error] Could not read image: {path}", file=sys.stderr)
        return None

    used_image = full_pipeline(image) if use_preprocess else image
    result = ocr_image(used_image)

    if as_json:
        result["file"] = path
        result["preprocessed"] = use_preprocess
        result["low_conf_words"] = low_confidence_words(result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"\n=== {path} ===")
        print(f"Preprocessed: {use_preprocess}")
        print(f"Mean confidence: {result['mean_conf']}%")
        print("--- Text ---")
        print(result["text"])
        low = low_confidence_words(result)
        if low:
            print(f"\n--- Low confidence words ({len(low)}) ---")
            print(", ".join(w["text"] for w in low))

    return result


def process_folder(folder, use_preprocess, as_json):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    files = [
        os.path.join(folder, f)
        for f in sorted(os.listdir(folder))
        if f.lower().endswith(exts)
    ]
    if not files:
        print("[error] No image files found in folder.", file=sys.stderr)
        return

    all_results = []
    for f in files:
        r = process_single(f, use_preprocess, as_json)
        if r:
            all_results.append(r)

    if not as_json and all_results:
        mean = sum(r["mean_conf"] for r in all_results) / len(all_results)
        print(
            f"\n=== Summary: {len(all_results)} files, "
            f"avg confidence {mean:.1f}% ==="
        )


def build_parser():
    p = argparse.ArgumentParser(
        prog="pyocr",
        description="OCR images with optional preprocessing.",
    )
    p.add_argument("target", help="Image file or folder of images")
    p.add_argument(
        "--preprocess",
        action="store_true",
        help="Apply grayscale/threshold/deskew preprocessing",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON",
    )
    return p


def main():
    args = build_parser().parse_args()
    if os.path.isdir(args.target):
        process_folder(args.target, args.preprocess, args.json)
    elif os.path.isfile(args.target):
        process_single(args.target, args.preprocess, args.json)
    else:
        print(f"[error] Not found: {args.target}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
