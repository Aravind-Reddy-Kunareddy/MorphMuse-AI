from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np
import cv2

def load_rgb(image):
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    image = Image.open(image)
    return ImageOps.exif_transpose(image).convert("RGB")

def preprocess_sketch(image, contrast=1.35, denoise=True):
    """Correct orientation, improve contrast, reduce noise and return a clean RGB sketch."""
    img = load_rgb(image)
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, 8, 7, 21)
    # CLAHE improves faint pencil marks without assuming a perfectly white page.
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    out = Image.fromarray(gray).convert("RGB")
    out = ImageEnhance.Contrast(out).enhance(float(contrast))
    return out

def to_cnn_array(image):
    """Convert sketch photo to the CNN's 28x28, white-background, dark-line format."""
    img = load_rgb(image).convert("L")
    arr = np.asarray(img)
    # Remove uneven illumination and invert so dark strokes become bright pixels.
    background = cv2.GaussianBlur(arr, (0, 0), 15)
    corrected = cv2.divide(arr, np.maximum(background, 1), scale=255)
    ink = 255 - corrected
    ink = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    ys, xs = np.where(ink > 0)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    if len(xs):
        crop = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
        h, w = crop.shape
        scale = 20.0 / max(h, w)
        nw, nh = max(1, int(w*scale)), max(1, int(h*scale))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        x0, y0 = (28-nw)//2, (28-nh)//2
        canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas.astype("float32")[..., None]
