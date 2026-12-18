
import cv2
import numpy as np
from PIL import Image

from core.region_detection import detect_candidate_regions


PALETTES = {
    "Tree": [
        (112, 177, 103), (65, 139, 79),
        (119, 85, 56), (168, 207, 130)
    ],
    "House": [
        (239, 177, 119), (205, 105, 91),
        (107, 157, 194), (238, 211, 157),
        (117, 174, 111)
    ],
    "Flower": [
        (244, 139, 183), (248, 203, 99),
        (116, 173, 112), (173, 139, 209)
    ],
    "Bird": [
        (91, 157, 203), (242, 177, 92),
        (104, 112, 157), (221, 124, 112)
    ],
    "Sun": [
        (255, 194, 65), (255, 224, 133),
        (241, 139, 82)
    ],
    "Cloud": [
        (157, 204, 230), (210, 230, 242),
        (126, 166, 199)
    ],
    "Mountain": [
        (104, 158, 132), (157, 190, 173),
        (113, 143, 177), (222, 230, 220)
    ],
    "Moon": [
        (177, 163, 220), (235, 219, 171),
        (105, 118, 163)
    ]
}


# --------------------------------------------------
# REGION COLOURING
# --------------------------------------------------

def colour_regions(image, category="House", intensity=85):

    original = image.convert("RGB")
    arr = np.array(original)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    mask_img, region_count = detect_candidate_regions(original)
    region_mask = np.array(mask_img)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        region_mask,
        connectivity=8
    )

    palette = PALETTES.get(category, PALETTES["House"])

    result = arr.astype(np.float32)

    alpha = np.clip(intensity / 100, 0, 1) * 0.9

    colour_index = 0

    for label in range(1, count):

        area = stats[label, cv2.CC_STAT_AREA]

        if area < 20:
            continue

        region = labels == label

        colour = np.array(
            palette[colour_index % len(palette)],
            dtype=np.float32
        )

        result[region] = (
            result[region] * (1 - alpha)
            + colour * alpha
        )

        colour_index += 1

    # Restore original dark outlines.
    line_mask = gray < 105
    result[line_mask] = arr[line_mask]

    result = np.clip(result, 0, 255).astype(np.uint8)

    return Image.fromarray(result), region_count


# --------------------------------------------------
# PRESERVE MY SKETCH
# --------------------------------------------------

def preserve_sketch(
    image,
    category="House",
    outline="Keep Original Lines",
    intensity=85
):

    result, region_count = colour_regions(
        image,
        category,
        intensity
    )

    arr = np.array(result)
    original = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 130)

    if outline == "Keep Original Lines":
        arr[edges > 0] = original[edges > 0]

    else:
        edge_pixels = edges > 0

        blended = (
            arr[edge_pixels].astype(np.float32) * 0.45
            + np.array([65, 58, 65]) * 0.55
        )

        arr[edge_pixels] = np.clip(
            blended, 0, 255
        ).astype(np.uint8)

    note = (
        f"NEW COLOURING CODE RUNNING: {region_count} regions detected."
    )

    return Image.fromarray(arr), {
        "candidate_regions": region_count,
        "note": note
    }


# --------------------------------------------------
# INSPIRED CREATION
# --------------------------------------------------

def inspired_creation(image, category="House", intensity=85):

    result, region_count = colour_regions(
        image,
        category,
        intensity
    )

    return result
