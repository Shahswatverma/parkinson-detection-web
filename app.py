
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Parkinson's Detection AI",
    page_icon="🧠",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: white;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #60a5fa;
}
.subtitle {
    color: #a5b4fc;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">🧠 Parkinson\'s Detection AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-based Spiral Drawing Classification</div>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.subheader("About This Project")

st.write("""
This experimental machine learning project compares four image
classification models using spiral drawing images:

- ResNet50
- VGG16
- Custom CNN
- YOLOv11
""")

st.info(
    "Upload a spiral drawing image to prepare it for model analysis."
)

# Image upload
st.subheader("Upload Your Spiral Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            image,
            caption="Uploaded Spiral Drawing",
            use_container_width=True
        )

    with col2:
        st.markdown("### Image Details")
        st.write("File name:", uploaded_file.name)
        st.write("Image size:", image.size)

        st.success("Image uploaded successfully!")

    st.divider()

    st.subheader("Model Predictions")

    st.warning(
        "The prediction models will be connected in the next step."
    )

    model_names = [
        "ResNet50",
        "VGG16",
        "Custom CNN",
        "YOLOv11"
    ]

    cols = st.columns(4)

    for col, name in zip(cols, model_names):
        with col:
            st.metric(
                label=name,
                value="Not connected"
            )

st.divider()

st.caption(
    "Academic research project | Experimental predictions only. "
    "This application is not a medical diagnostic tool."
)
