"""
Image preprocessing for better OCR.
Each function takes an OpenCV image (numpy array) and returns one.
"""

import cv2
import numpy as np


def to_grayscale(image):
    """Convert BGR image to grayscale."""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def denoise(image):
    """Remove small noise using a median blur."""
    return cv2.medianBlur(image, 3)


def threshold(image):
    """Binarize the image using Otsu's method."""
    _, thresh = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresh


def deskew(image):
    """
    Straighten a slightly rotated scan.
    Uses the angle of the minimum-area rectangle around all text pixels.
    """
    coords = np.column_stack(np.where(image < 128))
    if len(coords) < 10:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def full_pipeline(image):
    """
    Run the complete preprocessing chain.
    Order matters: grayscale -> denoise -> threshold -> deskew
    """
    img = to_grayscale(image)
    img = denoise(img)
    img = threshold(img)
    img = deskew(img)
    return img
