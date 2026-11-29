
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet_preprocess
)
from tensorflow.keras.applications.vgg16 import (
    preprocess_input as vgg_preprocess
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Parkinson Detection AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #0b1120;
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
[data-testid="stMetric"] {
    background: #172238;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HUGGING FACE MODEL REPOSITORY
# --------------------------------------------------

REPO_ID = "Shashwatverma09/parkinson-detection-models"


# --------------------------------------------------
# DOWNLOAD AND LOAD MODELS
# --------------------------------------------------

@st.cache_resource(show_spinner="Downloading and loading AI models...")
def load_models():

    model_paths = {}

    filenames = {
        "ResNet50": "ResNet50.keras",
        "VGG16": "VGG16.keras",
        "Custom CNN": "Custom_CNN.keras",
        "YOLOv11": "Parkinson_YOLO11_Best.pt"
    }

    for name, filename in filenames.items():

        model_paths[name] = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename
        )

    custom_objects = {
        "preprocess_input": resnet_preprocess,
        "resnet50>preprocess_input": resnet_preprocess,
        "vgg16>preprocess_input": vgg_preprocess
    }

    resnet_model = tf.keras.models.load_model(
        model_paths["ResNet50"],
        custom_objects=custom_objects,
        compile=False
    )

    vgg_model = tf.keras.models.load_model(
        model_paths["VGG16"],
        custom_objects=custom_objects,
        compile=False
    )

    cnn_model = tf.keras.models.load_model(
        model_paths["Custom CNN"],
        compile=False
    )

    yolo_model = YOLO(model_paths["YOLOv11"])

    return {
        "ResNet50": resnet_model,
        "VGG16": vgg_model,
        "Custom CNN": cnn_model,
        "YOLOv11": yolo_model
    }


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🧠 Parkinson Detection AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Spiral Image Classification using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("About the Project")

st.write("""
This academic project compares four deep learning models
for classifying spiral drawing images:

- ResNet50
- VGG16
- Custom CNN
- YOLOv11
""")

st.info(
    "Upload a spiral drawing image to evaluate it using all four models."
)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload Spiral Drawing")

uploaded_file = st.file_uploader(
    "Choose a JPG, JPEG or PNG image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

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
        st.markdown("### Image Information")
        st.write("Filename:", uploaded_file.name)
        st.write("Original size:", image.size)
        st.write("Image format:", "RGB")

    if st.button("Analyze Image", type="primary", use_container_width=True):

        try:
            # Load models
            models = load_models()

            # Prepare image
            resized_image = image.resize((224, 224))
            image_array = np.array(resized_image, dtype=np.float32)

            batch = np.expand_dims(image_array, axis=0)

            results = []

            # Keras model predictions
            for name in ["ResNet50", "VGG16", "Custom CNN"]:

                probability = float(
                    models[name].predict(
                        batch,
                        verbose=0
                    ).reshape(-1)[0]
                )

                predicted_class = (
                    1 if probability >= 0.5 else 0
                )

                label = (
                    "Parkinson" if predicted_class == 1
                    else "Healthy"
                )

                confidence = (
                    probability if predicted_class == 1
                    else 1 - probability
                )

                results.append({
                    "Model": name,
                    "Prediction": label,
                    "Confidence (%)": round(
                        confidence * 100, 2
                    )
                })

            # YOLOv11 prediction
            yolo_result = models["YOLOv11"].predict(
                source=np.array(resized_image),
                imgsz=224,
                verbose=False
            )[0]

            yolo_probs = (
                yolo_result.probs.data.cpu().numpy()
            )

            yolo_class = int(np.argmax(yolo_probs))

            yolo_label = (
                "Parkinson" if yolo_class == 1
                else "Healthy"
            )

            results.append({
                "Model": "YOLOv11",
                "Prediction": yolo_label,
                "Confidence (%)": round(
                    float(yolo_probs[yolo_class]) * 100, 2
                )
            })

            # Display results
            st.divider()
            st.subheader("Model Prediction Results")

            results_df = pd.DataFrame(results)

            columns = st.columns(4)

            for col, result in zip(columns, results):

                with col:
                    st.metric(
                        label=result["Model"],
                        value=result["Prediction"],
                        delta=f"{result['Confidence (%)']}% confidence"
                    )

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            # Majority vote
            votes = [
                result["Prediction"] for result in results
            ]

            healthy_votes = votes.count("Healthy")
            parkinson_votes = votes.count("Parkinson")

            st.subheader("Model Voting Summary")

            if healthy_votes > parkinson_votes:
                st.success(
                    f"Majority prediction: Healthy "
                    f"({healthy_votes}/4 models)"
                )

            elif parkinson_votes > healthy_votes:
                st.warning(
                    f"Majority prediction: Parkinson "
                    f"({parkinson_votes}/4 models)"
                )

            else:
                st.info(
                    "No majority: the models are equally divided."
                )

            # Confidence chart
            st.subheader("Model Confidence Comparison")

            chart_df = results_df.set_index("Model")[
                ["Confidence (%)"]
            ]

            st.bar_chart(chart_df)

        except Exception as error:

            st.error(
                "An error occurred while loading models or "
                "generating predictions."
            )

            st.exception(error)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption("""
Academic research project | Experimental image classification only.

This application is not a medical diagnostic tool.
Predictions must not be used to diagnose or rule out Parkinson's disease.
""")
