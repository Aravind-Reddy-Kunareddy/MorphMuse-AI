
from pathlib import Path
import streamlit as st
import textwrap
# --------------------------------------------------
# PAGE CONFIGURATION - MUST BE FIRST
# --------------------------------------------------

st.set_page_config(
    page_title="MorphMuse AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

for folder in [
    "models",
    "datasets/quickdraw",
    "datasets/processed",
    "outputs/sketches",
    "outputs/photos"
]:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# NAVIGATION CALLBACK
# --------------------------------------------------

def navigate_to(page_name):
    st.session_state["page_select"] = page_name


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #10131f 0%,
        #171b2b 55%,
        #211b31 100%
    );
    color: #f6f1ed;
}

section[data-testid="stSidebar"] {
    background: #111522;
    border-right: 1px solid #303448;
}

h1, h2, h3 {
    color: #f8e9dc;
}

.hero {
    box-sizing: border-box;
    width: 100%;
    padding: 2.5rem 2.4rem;
    border: 1px solid #48405b;
    border-radius: 24px;
    background: linear-gradient(
        120deg,
        rgba(117,82,146,.32),
        rgba(48,95,116,.24)
    );
    margin-bottom: 1.5rem;
}

.eyebrow {
    color: #d8a9c9;
    letter-spacing: .18em;
    text-transform: uppercase;
    font-size: .76rem;
    font-weight: 700;
    margin-bottom: 1rem;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2rem, 4vw, 3.1rem);
    line-height: 1.2;
    color: #f8e9dc;
    margin: 0 0 1rem 0;
}

.hero p {
    color: #d5d2df;
    max-width: 850px;
    font-size: 1.06rem;
    line-height: 1.7;
    margin: 0;
}

.feature-card {
    box-sizing: border-box;
    background: #202538;
    border: 1px solid #393e55;
    border-radius: 18px;
    padding: 1.5rem;
    min-height: 235px;
}

.feature-card h3 {
    margin-top: 0;
    color: #f8e9dc;
}

.feature-card p {
    color: #dedce7;
    line-height: 1.6;
}

.small-note {
    color: #b7b9ca;
    font-size: .88rem;
}

div[data-testid="stMetric"] {
    background: #202538;
    padding: 14px;
    border-radius: 14px;
    border: 1px solid #393e55;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 12px;
    border: 1px solid #b88eae;
    background: #765b82;
    color: white;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #8e6d9d;
    border-color: #e2b9d8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🎨 MorphMuse AI")

    st.caption("Creative Image Transformation Studio")

    page = st.radio(
        "WORKSPACE",
        [
            "Home",
            "Sketch Alchemy",
            "Photo Dreamer",
            "My Gallery",
            "About AI"
        ],
        label_visibility="collapsed",
        key="page_select"
    )

    st.divider()

    st.caption(
        "A laptop-friendly, deep-learning-assisted creative studio."
    )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------


if page == "Home":

    st.html("""
    <div class="hero">
        <div class="eyebrow">CREATIVE IMAGE TRANSFORMATION STUDIO</div>

        <h1 style="color: #f8e9dc; font-size: 42px; margin-top: 15px;">
            Turn a simple image into something expressive.
        </h1>

        <p style="color: #d5d2df; font-size: 17px; line-height: 1.7;">
            MorphMuse AI combines lightweight image recognition
            with practical computer-vision effects. Explore sketch
            enhancement, structure-aware colouring and artistic
            photo treatments.
        </p>
    </div>
    """)


    # Keep the rest of your Home page code below this.


    st.write("")

    # FEATURE CARDS

    c1, c2 = st.columns(2, gap="large")

    with c1:

        st.html("""
        <div class="feature-card">
            <h3>✏️ Sketch Alchemy</h3>
            <p>
                Upload a photograph of a paper sketch,
                recognise its subject and create an artistic
                version while keeping its original lines
                and composition in view.
            </p>
            <div class="small-note">
                Inspired Creation · Preserve My Sketch
            </div>
        </div>
        """)

        st.write("")

        st.button(
            "Open Sketch Alchemy →",
            use_container_width=True,
            on_click=navigate_to,
            args=("Sketch Alchemy",),
            key="home_sketch_button"
        )

    with c2:

        st.html("""
        <div class="feature-card">
            <h3>🌈 Photo Dreamer</h3>
            <p>
                Give an ordinary photograph a new look
                with watercolor, cartoon, pencil or
                digital-painting effects.
            </p>
            <div class="small-note">
                Four styles · Adjustable intensity
            </div>
        </div>
        """)

        st.write("")

        st.button(
            "Open Photo Dreamer →",
            use_container_width=True,
            on_click=navigate_to,
            args=("Photo Dreamer",),
            key="home_photo_button"
        )

    st.write("")
    st.divider()

    # HOW IT WORKS

    st.subheader("How MorphMuse AI works")

    a, b, c = st.columns(3, gap="large")

    with a:
        st.markdown("### 01 · Upload")
        st.write("Bring a sketch or photograph.")

    with b:
        st.markdown("### 02 · Transform")
        st.write("Recognise and apply artistic effects.")

    with c:
        st.markdown("### 03 · Save")
        st.write("Download and revisit your creations.")

    st.write("")

    st.info(
        "The sketch CNN must be trained before automatic "
        "sketch recognition becomes available. Manual category "
        "selection is available in the meantime."
    )


# --------------------------------------------------
# SKETCH ALCHEMY
# --------------------------------------------------

elif page == "Sketch Alchemy":

    from views.sketch_studio import render

    render()


# --------------------------------------------------
# PHOTO DREAMER
# --------------------------------------------------

elif page == "Photo Dreamer":

    from views.photo_studio import render

    render()


# --------------------------------------------------
# MY GALLERY
# --------------------------------------------------

elif page == "My Gallery":

    from views.gallery import render

    render()


# --------------------------------------------------
# ABOUT AI
# --------------------------------------------------

elif page == "About AI":

    from views.about import render

    render()
    
    

# --------------------------------------------------
# PAGE NAVIGATION
# --------------------------------------------------

elif page == "Sketch Alchemy":
    from views import sketch_studio
    sketch_studio.render()

elif page == "Photo Dreamer":
    from views import photo_studio
    photo_studio.render()

elif page == "My Gallery":
    from views import gallery
    gallery.render()

elif page == "About AI":
    from views import about
    about.render()