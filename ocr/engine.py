"""
OCR engine wrapper around Tesseract.
Returns text + per-word confidence scores.
"""

import pytesseract
from pytesseract import Output

# --- If you are on Windows, set the Tesseract path here: ---
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def ocr_image(image, lang="eng"):
    """
    Run OCR on an OpenCV image.
    Returns a dict:
      {
        "text": full text,
        "words": [ {"text": ..., "conf": ...}, ... ],
        "mean_conf": average confidence (0-100)
      }
    """
    data = pytesseract.image_to_data(
        image, lang=lang, output_type=Output.DICT
    )

    words = []
    for i in range(len(data["text"])):
        word = data["text"][i].strip()
        conf = float(data["conf"][i])
        if word and conf > 0:
            words.append({"text": word, "conf": round(conf, 2)})

    full_text = pytesseract.image_to_string(image, lang=lang).strip()
    mean_conf = (
        round(sum(w["conf"] for w in words) / len(words), 2) if words else 0.0
    )

    return {"text": full_text, "words": words, "mean_conf": mean_conf}


def low_confidence_words(result, threshold=60.0):
    """Return words the engine is not confident about."""
    return [w for w in result["words"] if w["conf"] < threshold]
