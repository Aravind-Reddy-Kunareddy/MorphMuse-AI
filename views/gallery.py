from pathlib import Path
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def render():
    st.title("🖼️ My Gallery")
    st.caption("Creations saved locally on this computer.")
    folders = [("Sketch creations", ROOT/"outputs"/"sketches"), ("Photo creations", ROOT/"outputs"/"photos")]
    found = []
    for title, folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        items = sorted(folder.glob("*.png"), key=lambda p:p.stat().st_mtime, reverse=True)
        st.subheader(title)
        if not items:
            st.info("No saved creations here yet.")
        for p in items:
            found.append(p)
            with st.expander(p.name):
                st.image(Image.open(p), use_container_width=True)
                st.download_button("Download", p.read_bytes(), p.name, "image/png", key=f"dl_{p.name}")
    st.caption(f"{len(found)} saved creation(s)")
