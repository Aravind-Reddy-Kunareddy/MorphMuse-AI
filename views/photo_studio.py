import streamlit as st
from PIL import Image
from core.photo_predictor import predict_photo
from core.photo_stylizer import stylize_photo
from core.image_export import save_creation, png_bytes

def render():
    st.title("🌈 Photo Dreamer")
    st.caption("Apply a creative treatment to an ordinary photograph.")
    upload = st.file_uploader("Upload a photograph", type=["jpg","jpeg","png"], key="photo_upload")
    if not upload:
        st.info("Use a clear photograph for the best visual result.")
        return
    try:
        original = Image.open(upload).convert("RGB")
        st.image(original, caption="Your original photograph", use_container_width=True)
        if st.button("Recognise photo", key="recognise_photo"):
            with st.spinner("Loading MobileNetV3Small and analysing the image..."):
                st.session_state["photo_prediction"] = predict_photo(original)
        pred = st.session_state.get("photo_prediction")
        if pred:
            if isinstance(pred, dict) and "error" in pred:
                st.warning("Photo recognition could not run: " + pred["error"])
            else:
                st.write("**ImageNet predictions**")
                st.write(" · ".join(f"{x['label']} ({x['confidence']:.1%})" for x in pred))
        style = st.selectbox("Choose an artistic style", ["Watercolor","Cartoon","Pencil","Digital Painting"])
        intensity = st.slider("Effect intensity", 0, 100, 65, key="photo_intensity")
        if st.button("Dream this photo", type="primary", use_container_width=True):
            with st.spinner("Applying artistic effects..."):
                st.session_state["photo_result"] = stylize_photo(original, style, intensity)
                st.session_state["photo_style"] = style
        result = st.session_state.get("photo_result")
        if result is not None:
            st.divider()
            st.subheader("Before / after")
            a,b = st.columns(2)
            a.image(original, caption="Before", use_container_width=True)
            b.image(result, caption=f"After · {st.session_state.get('photo_style','')}", use_container_width=True)
            st.download_button("⬇️ Download PNG", png_bytes(result), "morphmuse_photo.png", "image/png", use_container_width=True)
            if st.button("Save to My Gallery", key="save_photo"):
                path = save_creation(result, "photo", st.session_state.get("photo_style","art").lower().replace(" ","_"))
                st.success(f"Saved: {path.name}")
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
