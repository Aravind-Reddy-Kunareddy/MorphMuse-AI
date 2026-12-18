import streamlit as st
from PIL import Image
from core.preprocessing import preprocess_sketch
from core.sketch_predictor import predict_sketch
from core.sketch_transformer import preserve_sketch, inspired_creation
from core.image_export import save_creation, png_bytes

def render():
    st.title("✏️ Sketch Alchemy")
    st.caption("Transform a photograph of a hand-drawn paper sketch. JPG, JPEG and PNG are supported.")
    upload = st.file_uploader("Upload your sketch", type=["jpg","jpeg","png"], key="sketch_upload")
    if not upload:
        st.info("Tip: use a well-lit, front-facing photograph with the full drawing visible.")
        return
    try:
        original = Image.open(upload).convert("RGB")
        contrast = st.slider("Preprocessing contrast", 0.8, 2.2, 1.35, 0.05)
        processed = preprocess_sketch(original, contrast=contrast)
        left,right = st.columns(2)
        left.image(original, caption="Original upload", use_container_width=True)
        right.image(processed, caption="Preprocessed sketch", use_container_width=True)
        with st.spinner("Recognising the sketch..."):
            prediction = predict_sketch(processed)
        if prediction["available"]:
            st.success(f"Recognised: **{prediction['label']}** · confidence {prediction['confidence']:.1%}")
            category = prediction["label"]
            if prediction.get("top3"):
                st.caption("Top predictions: " + " · ".join(f"{n} {p:.0%}" for n,p in prediction["top3"]))
        else:
            st.warning("The trained sketch CNN is not available yet. Choose a category manually; the transformation tools still work.")
            category = st.selectbox("Choose the sketch category", ["Tree","House","Flower","Bird","Sun","Cloud","Mountain","Moon"])
            st.caption(prediction.get("message",""))
        mode = st.radio("Transformation mode", ["Preserve My Sketch","Inspired Creation"], horizontal=True)
        intensity = st.slider("Artistic intensity", 0, 100, 65)
        outline = "Keep Original Lines"
        if mode == "Preserve My Sketch":
            outline = st.radio("Outline treatment", ["Keep Original Lines","Blend Original Lines"], horizontal=True)
        if st.button("Create my artwork", type="primary", use_container_width=True):
            st.session_state.pop("sketch_result", None)
            with st.spinner("Creating your artwork..."):
                if mode == "Preserve My Sketch":
                    result, details = preserve_sketch(processed, category, outline, intensity)
                    st.session_state["sketch_note"] = details["note"]
                else:
                    result = inspired_creation(processed, category, intensity)
                    st.session_state["sketch_note"] = "Inspired Creation uses local deterministic image-processing effects and palette templates, not a generative AI model."
                st.session_state["sketch_result"] = result
                st.session_state["sketch_category"] = category
        result = st.session_state.get("sketch_result")
        if result is not None:
            st.divider()
            st.subheader("Your creation")
            a,b = st.columns(2)
            a.image(processed, caption="Before", use_container_width=True)
            b.image(result, caption="After", use_container_width=True)
            st.caption(st.session_state.get("sketch_note",""))
            st.download_button("⬇️ Download PNG", png_bytes(result), "morphmuse_sketch.png", "image/png", use_container_width=True)
            if st.button("Save to My Gallery", key="save_sketch"):
                path = save_creation(result, "sketch", st.session_state.get("sketch_category","art").lower())
                st.success(f"Saved: {path.name}")
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
