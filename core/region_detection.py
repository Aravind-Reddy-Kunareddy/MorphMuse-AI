
import cv2
import numpy as np
from PIL import Image


def detect_candidate_regions(image):
    """
    Detect enclosed regions inside a hand-drawn sketch.

    Returns:
        PIL Image mask and number of detected regions.
    """

    arr = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Smooth the image to reduce noise.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect dark sketch lines.
    _, ink = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Close small gaps in outlines.
    kernel = np.ones((3, 3), np.uint8)

    ink = cv2.morphologyEx(
        ink,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Identify empty spaces.
    free_space = cv2.bitwise_not(ink)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        free_space,
        connectivity=8
    )

    h, w = gray.shape

    # Identify background regions touching image borders.
    outside_labels = set()

    outside_labels.update(np.unique(labels[0, :]))
    outside_labels.update(np.unique(labels[-1, :]))
    outside_labels.update(np.unique(labels[:, 0]))
    outside_labels.update(np.unique(labels[:, -1]))

    region_mask = np.zeros((h, w), dtype=np.uint8)

    region_count = 0

    min_area = max(30, int(h * w * 0.0003))
    max_area = int(h * w * 0.85)

    # Keep enclosed regions only.
    for label in range(1, count):

        area = stats[label, cv2.CC_STAT_AREA]

        if label in outside_labels:
            continue

        if min_area <= area <= max_area:

            region_mask[labels == label] = 255

            region_count += 1

    return Image.fromarray(region_mask), region_count
