from pathlib import Path
from datetime import datetime
from io import BytesIO
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def save_creation(image, module, suffix="creation"):
    folder = ROOT / "outputs" / ("sketches" if module == "sketch" else "photos")
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = folder / f"{stamp}_{suffix}.png"
    image.convert("RGB").save(path, format="PNG")
    return path

def png_bytes(image):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()
