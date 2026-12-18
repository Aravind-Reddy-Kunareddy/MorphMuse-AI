import numpy as np
from PIL import Image
_MODEL = None
_DECODE = None

def predict_photo(image, top_k=3):
    """ImageNet inference with pretrained MobileNetV3Small; weights download on first use."""
    global _MODEL, _DECODE
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v3 import preprocess_input, decode_predictions
        if _MODEL is None:
            _MODEL = tf.keras.applications.MobileNetV3Small(weights="imagenet", include_top=True)
            _DECODE = decode_predictions
        img = image.convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32)[None, ...]
        preds = _MODEL.predict(preprocess_input(arr), verbose=0)
        decoded = _DECODE(preds, top=top_k)[0]
        return [{"label": name.replace("_", " "), "confidence": float(score)} for _, name, score in decoded]
    except Exception as exc:
        return {"error": str(exc)}
