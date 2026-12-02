"""
Compare OCR accuracy with and without preprocessing.
Uses a simple word-overlap similarity against reference text.
"""


def word_similarity(reference, hypothesis):
    """
    Fraction of reference words that appear in the hypothesis.
    Case-insensitive, punctuation ignored.
    Returns 0.0 - 1.0
    """
    ref_words = _clean(reference).split()
    hyp_words = set(_clean(hypothesis).split())

    if not ref_words:
        return 0.0

    matches = sum(1 for w in ref_words if w in hyp_words)
    return round(matches / len(ref_words), 4)


def _clean(text):
    text = text.lower()
    for ch in ".,;:!?\"'()[]{}<>/\\|-_=+*&^%$#@~`":
        text = text.replace(ch, " ")
    return " ".join(text.split())
