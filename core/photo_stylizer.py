import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

def stylize_photo(image, style="Watercolor", intensity=65):
    img = image.convert("RGB")
    src = np.asarray(img)
    amount = max(0.0, min(1.0, float(intensity)/100))
    if style == "Pencil":
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        inv = 255-gray
        blur = cv2.GaussianBlur(inv, (0,0), 17)
        dodge = cv2.divide(gray, 255-blur, scale=255)
        result = cv2.cvtColor(dodge, cv2.COLOR_GRAY2RGB)
    elif style == "Cartoon":
        smooth = cv2.bilateralFilter(src, 9, 90, 90)
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 7),255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,9,8)
        result = cv2.bitwise_and(smooth, smooth, mask=edges)
    elif style == "Watercolor":
        result = cv2.stylization(src, sigma_s=60, sigma_r=0.45)
        result = cv2.GaussianBlur(result, (3,3), 0)
    else:  # Digital Painting
        result = cv2.bilateralFilter(src, 13, 110, 110)
        result = cv2.detailEnhance(result, sigma_s=12, sigma_r=0.25)
    mixed = cv2.addWeighted(src, 1-amount, result, amount, 0)
    return Image.fromarray(mixed)
