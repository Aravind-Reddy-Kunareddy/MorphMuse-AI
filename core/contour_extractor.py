import cv2
import numpy as np
from PIL import Image

def extract_contours(image):
    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 45, 130)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return edges, contours

def contour_image(image, line_color=(30, 30, 30), thickness=2):
    edges, _ = extract_contours(image)
    canvas = np.full((*edges.shape, 3), 255, dtype=np.uint8)
    canvas[edges > 0] = line_color
    return Image.fromarray(canvas)
