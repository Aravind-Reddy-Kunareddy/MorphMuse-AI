import json
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

def render():
    st.title("ℹ️ About MorphMuse AI")
    st.markdown("""
    MorphMuse AI is a laptop-oriented, **deep-learning-assisted image transformation studio**.
    Deep learning is used for visual recognition; the first-version artistic effects use conventional
    computer vision and image processing. It is not a trained GAN or diffusion model.
    """)
    st.subheader("Models and methods")
    st.markdown("""
    - **Sketch recognition:** a compact custom CNN trained on eight Quick, Draw! classes.
    - **Photo recognition:** pretrained MobileNetV3Small with ImageNet weights (inference only).
    - **Image processing:** OpenCV and Pillow for preprocessing, contours, region masks, colour effects and stylisation.
    """)
    st.subheader("Sketch categories")
    st.write("Tree · House · Flower · Bird · Sun · Cloud · Mountain · Moon")
    st.subheader("Model status")
    model_path = ROOT/"models"/"sketch_cnn.keras"
    st.write("Sketch CNN:", "Available" if model_path.exists() else "Not trained yet")
    st.write("Training data: Google Quick, Draw! simplified NDJSON files. These are stylised doodles, not photographs of paper sketches.")
    st.subheader("Important limitations")
    st.warning("""
    Quick, Draw! doodles differ from real photographed sketches. Region filling can fail when lines are faint,
    open or overlapping. The classifier may be uncertain. Inspired Creation is a local palette/template-based
    effect, and photo styles are image-processing filters rather than learned style transfer. Always inspect results.
    """)
    st.subheader("Evaluation")
    metrics = ROOT/"outputs"/"evaluation_metrics.json"
    if metrics.exists():
        st.json(json.loads(metrics.read_text(encoding="utf-8")))
    else:
        st.info("No evaluation results yet. Run `python training/evaluate.py` after training.")
