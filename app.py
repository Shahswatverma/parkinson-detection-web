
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
    page_title="NeuroScan AI | Parkinson's Research",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# MODERN UI STYLING
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #25205a 0%, transparent 35%),
        radial-gradient(ellipse at 90% 10%, #102d50 0%, transparent 35%),
        #080d1a;
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    background: rgba(8, 13, 26, 0.75);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111a30, #0b1222);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

[data-testid="stSidebar"] * {
    color: #dbeafe;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    padding: 36px;
    border-radius: 24px;
    background: linear-gradient(
        120deg,
        rgba(91, 70, 220, 0.25),
        rgba(20, 130, 190, 0.15)
    );
    border: 1px solid rgba(148, 163, 184, 0.2);
    margin-bottom: 28px;
    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.22);
}

.hero-tag {
    color: #a5b4fc;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    font-size: clamp(30px, 5vw, 48px);
    font-weight: 800;
    line-height: 1.15;
    margin: 12px 0;
    background: linear-gradient(90deg, #ffffff, #a5b4fc, #67e8f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #bdc9df;
    font-size: 16px;
    line-height: 1.7;
    max-width: 720px;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #f8fafc;
    margin: 22px 0 6px 0;
}

.section-subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 18px;
}

.info-card {
    background: rgba(22, 33, 56, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 20px;
    min-height: 125px;
    transition: all 0.25s ease;
}

.info-card:hover {
    border-color: rgba(129, 140, 248, 0.65);
    transform: translateY(-3px);
    box-shadow: 0 12px 30px rgba(79, 70, 229, 0.12);
}

.info-card h3 {
    color: #e0e7ff;
    font-size: 16px;
    margin-bottom: 8px;
}

.info-card p {
    color: #9caec8;
    font-size: 13px;
    line-height: 1.6;
}

.model-card {
    background: linear-gradient(
        145deg,
        rgba(24, 37, 64, 0.96),
        rgba(15, 23, 42, 0.96)
    );
    border: 1px solid rgba(129, 140, 248, 0.25);
    border-radius: 18px;
    padding: 20px;
    min-height: 175px;
    transition: all 0.25s ease;
}

.model-card:hover {
    transform: translateY(-4px);
    border-color: #818cf8;
    box-shadow: 0 12px 32px rgba(79, 70, 229, 0.15);
}

.model-name {
    color: #a5b4fc;
    font-size: 13px;
    font-weight: 700;
    margin-bottom: 14px;
}

.model-prediction {
    color: #f8fafc;
    font-size: 24px;
    font-weight: 800;
    margin-bottom: 8px;
}

.model-confidence {
    color: #94a3b8;
    font-size: 13px;
}

.upload-panel {
    background: rgba(20, 31, 53, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 20px;
    padding: 24px;
}

div.stButton > button {
    background: linear-gradient(90deg, #6557e8, #2686d9);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 22px;
    font-weight: 700;
    min-height: 48px;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.35);
    color: white;
}

[data-testid="stFileUploader"] {
    background: rgba(15, 23, 42, 0.55);
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stMetric"] {
    background: rgba(22, 33, 56, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.15);
    padding: 16px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #c4b5fd;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(30, 41, 59, 0.7);
    border-radius: 10px;
    color: #cbd5e1;
    padding: 10px 18px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 24px 0 5px 0;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    margin-top: 40px;
}

@media (max-width: 768px) {
    .hero {
        padding: 24px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

REPO_ID = "Shashwatverma09/parkinson-detection-models"

MODEL_FILES = {
    "ResNet50": "ResNet50.keras",
    "VGG16": "VGG16.keras",
    "Custom CNN": "Custom_CNN.keras",
    "YOLOv11": "Parkinson_YOLO11_Best.pt"
}


@st.cache_resource(show_spinner="Downloading and loading the four AI models...")
def load_models():

    model_paths = {}

    for name, filename in MODEL_FILES.items():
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
# PREDICTION FUNCTION
# --------------------------------------------------

def analyze_image(image, models):

    resized_image = image.resize((224, 224))
    image_array = np.array(resized_image, dtype=np.float32)
    batch = np.expand_dims(image_array, axis=0)

    results = []

    # Keras model predictions
    for name in ["ResNet50", "VGG16", "Custom CNN"]:

        probability = float(
            models[name].predict(batch, verbose=0).reshape(-1)[0]
        )

        predicted_class = 1 if probability >= 0.5 else 0

        label = (
            "Parkinson"
            if predicted_class == 1
            else "Healthy"
        )

        confidence = (
            probability
            if predicted_class == 1
            else 1 - probability
        )

        results.append({
            "Model": name,
            "Prediction": label,
            "Confidence (%)": round(confidence * 100, 2)
        })

    # YOLO prediction
    yolo_result = models["YOLOv11"].predict(
        source=np.array(resized_image),
        imgsz=224,
        verbose=False
    )[0]

    yolo_probs = yolo_result.probs.data.cpu().numpy()

    yolo_class = int(np.argmax(yolo_probs))

    yolo_label = (
        "Parkinson"
        if yolo_class == 1
        else "Healthy"
    )

    results.append({
        "Model": "YOLOv11",
        "Prediction": yolo_label,
        "Confidence (%)": round(
            float(yolo_probs[yolo_class]) * 100, 2
        )
    })

    return results


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🧠 NeuroScan AI")

    st.caption("Parkinson's Research Platform")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠  Home")
    st.markdown("🔬  Model Analysis")
    st.markdown("📊  Comparison")

    st.divider()

    st.markdown("### Models")
    st.markdown("🟣 ResNet50")
    st.markdown("🔵 VGG16")
    st.markdown("🟢 Custom CNN")
    st.markdown("🟠 YOLOv11")

    st.divider()

    st.caption("Academic Deep Learning Project")
    st.caption("Experimental research only")


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI • Deep Learning • Research</div>
    <h1>Parkinson's Detection AI</h1>
    <p>
        Explore experimental spiral drawing classification using
        four deep learning architectures. Upload an image and compare
        how ResNet50, VGG16, Custom CNN and YOLOv11 classify it.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# OVERVIEW CARDS
# --------------------------------------------------

st.markdown('<div class="section-title">Project Overview</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">'
    'A four-model comparison platform for academic research.'
    '</div>',
    unsafe_allow_html=True
)

overview = st.columns(4)

overview_data = [
    ("🧠", "4 AI Models", "Four architectures evaluated on the same image."),
    ("🌀", "Spiral Analysis", "Image-based experimental classification."),
    ("📊", "Model Comparison", "Compare predictions and confidence scores."),
    ("⚡", "Instant Results", "View results after image analysis.")
]

for col, item in zip(overview, overview_data):
    with col:
        st.markdown(f"""
        <div class="info-card">
            <div style="font-size:25px;">{item[0]}</div>
            <h3>{item[1]}</h3>
            <p>{item[2]}</p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown('<div class="section-title">Image Analysis</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subtitle">'
    'Upload a spiral drawing image to evaluate it using all four models.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    uploaded_file = st.file_uploader(
        "Choose a spiral drawing image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG."
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        preview_col, details_col = st.columns([1.2, 1])

        with preview_col:
            st.image(
                image,
                caption="Uploaded spiral drawing",
                use_container_width=True
            )

        with details_col:
            st.markdown("### Image details")
            st.write("**Filename:**", uploaded_file.name)
            st.write("**Dimensions:**", f"{image.width} × {image.height}")
            st.write("**Format:** RGB")
            st.write("**Analysis size:** 224 × 224")

            st.info(
                "The image will be resized to 224 × 224 pixels "
                "before model evaluation."
            )

        analyze_button = st.button(
            "✨ Analyze with all 4 models",
            type="primary",
            use_container_width=True
        )

        if analyze_button:

            try:
                with st.spinner(
                    "Loading models and analyzing your image..."
                ):

                    models = load_models()
                    results = analyze_image(image, models)

                    st.session_state["analysis_results"] = results
                    st.session_state["analysis_filename"] = uploaded_file.name

            except Exception as error:

                st.error(
                    "An error occurred while loading the models "
                    "or analyzing the image."
                )

                st.exception(error)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "analysis_results" in st.session_state:

    results = st.session_state["analysis_results"]

    st.divider()

    st.markdown(
        '<div class="section-title">Analysis Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Predictions generated by each trained model.'
        '</div>',
        unsafe_allow_html=True
    )

    result_columns = st.columns(4)

    for col, result in zip(result_columns, results):

        prediction = result["Prediction"]
        confidence = result["Confidence (%)"]

        prediction_color = (
            "#fbbf24"
            if prediction == "Parkinson"
            else "#34d399"
        )

        with col:

            st.markdown(f"""
            <div class="model-card">
                <div class="model-name">{result['Model']}</div>
                <div class="model-prediction"
                     style="color:{prediction_color};">
                    {prediction}
                </div>
                <div class="model-confidence">
                    Confidence: {confidence:.2f}%
                </div>
                <div style="
                    height:7px;
                    background:#26334d;
                    border-radius:10px;
                    margin-top:14px;
                    overflow:hidden;">
                    <div style="
                        width:{confidence}%;
                        height:7px;
                        background:linear-gradient(90deg,#7465ed,#38bdf8);
                        border-radius:10px;">
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Results table
    st.markdown("### Detailed comparison")

    results_df = pd.DataFrame(results)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # Voting summary
    healthy_votes = sum(
        result["Prediction"] == "Healthy"
        for result in results
    )

    parkinson_votes = sum(
        result["Prediction"] == "Parkinson"
        for result in results
    )

    st.markdown("### Model voting summary")

    vote_col1, vote_col2 = st.columns(2)

    with vote_col1:
        st.metric("Healthy predictions", f"{healthy_votes}/4")

    with vote_col2:
        st.metric("Parkinson predictions", f"{parkinson_votes}/4")

    if healthy_votes > parkinson_votes:

        st.success(
            f"Majority prediction: Healthy "
            f"({healthy_votes} out of 4 models)"
        )

    elif parkinson_votes > healthy_votes:

        st.warning(
            f"Majority prediction: Parkinson "
            f"({parkinson_votes} out of 4 models)"
        )

    else:

        st.info("The models are equally divided. There is no majority prediction.")

    # Confidence chart
    st.markdown("### Confidence comparison")

    chart_df = results_df.set_index("Model")[["Confidence (%)"]]

    st.bar_chart(chart_df, height=300)

    # Download results
    csv_data = results_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download prediction report",
        data=csv_data,
        file_name="parkinson_model_predictions.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# DISCLAIMER AND FOOTER
# --------------------------------------------------

st.divider()

st.warning("""
**Research disclaimer:** This application is an academic research
project for experimental spiral drawing classification. It is not
a clinically validated diagnostic tool. Model predictions and
confidence scores must not be used to diagnose or rule out
Parkinson's disease.
""")

st.markdown("""
<div class="footer">
    NeuroScan AI · Parkinson's Disease Image Classification Research
    <br>
    Built using TensorFlow, Keras, YOLOv11 and Streamlit
</div>
""", unsafe_allow_html=True)
