"""
Streamlit Dashboard for Crop Type & Moisture Analysis.
Interactive web interface for satellite image analysis with real-time
crop classification and moisture estimation.
"""

import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import numpy as np
from PIL import Image
import json
import plotly.express as px
import plotly.graph_objects as go

from src.predict import Predictor
from src.utils import load_config, get_crop_name, create_color_map
from app.visualization import (
    create_crop_overlay, create_moisture_heatmap,
    create_class_distribution_chart, create_area_pie_chart,
    create_moisture_histogram, create_training_curves,
    create_ndvi_visualization,
)

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="CropVision AI | Satellite Analysis",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0a1628 0%, #1a3a2a 40%, #0d4a3a 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        position: relative;
        overflow: hidden;
    }

    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 60%;
        height: 200%;
        background: radial-gradient(ellipse, rgba(34, 197, 94, 0.08) 0%, transparent 70%);
        pointer-events: none;
    }

    .main-header h1 {
        color: #f0fdf4;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .main-header p {
        color: #86efac;
        font-size: 1.05rem;
        font-weight: 400;
        margin-top: 0.5rem;
        opacity: 0.9;
    }

    .metric-card {
        background: linear-gradient(145deg, #1a2332, #0f1923);
        border: 1px solid rgba(134, 239, 172, 0.15);
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(34, 197, 94, 0.15);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #4ade80;
        margin: 0.5rem 0;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 1.5rem 0 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(34, 197, 94, 0.3);
    }

    .result-box {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .sidebar .stRadio > label {
        font-weight: 600;
    }

    .stDownloadButton > button {
        background: linear-gradient(135deg, #059669, #10b981);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1220, #111827);
    }

    .upload-zone {
        border: 2px dashed rgba(34, 197, 94, 0.3);
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        background: rgba(34, 197, 94, 0.03);
        transition: border-color 0.3s;
    }

    .upload-zone:hover {
        border-color: rgba(34, 197, 94, 0.6);
    }

    .footer {
        text-align: center;
        padding: 2rem;
        color: #64748b;
        font-size: 0.85rem;
        border-top: 1px solid rgba(255,255,255,0.05);
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)


import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")

def check_api_health():
    """Check if the backend API is reachable."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200 and response.json().get("status") == "healthy"
    except Exception:
        return False

def render_header():
    """Render the main header."""
    st.markdown("""
    <div class="main-header">
        <h1>🛰️ CropVision AI</h1>
        <p>AI-Driven Crop Type Classification & Moisture Analysis from Satellite Imagery</p>
    </div>
    """, unsafe_allow_html=True)

def render_sidebar():
    """Render sidebar controls."""
    with st.sidebar:
        st.markdown("## ⚙️ Controls")
        st.markdown("---")

        mode = st.radio(
            "Analysis Mode",
            ["🔍 Single Image", "📊 Batch Analysis", "📈 Training Dashboard"],
            index=0,
        )

        st.markdown("---")
        st.markdown("### 🎛️ Model Settings")

        backbone = st.selectbox(
            "Backbone", ["resnet50", "resnet18", "efficientnet_b0"],
            index=0,
        )

        confidence_thresh = st.slider(
            "Confidence Threshold", 0.0, 1.0, 0.5, 0.05
        )

        st.markdown("---")
        st.markdown("### 📊 Display Options")
        show_overlay = st.checkbox("Show Crop Overlay", value=True)
        show_heatmap = st.checkbox("Show Moisture Heatmap", value=True)
        show_ndvi = st.checkbox("Show NDVI Map", value=True)
        show_probabilities = st.checkbox("Show Class Probabilities", value=True)

        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #64748b; font-size: 0.8rem;">
            <p>🌾 Powered by Multi-Task CNN</p>
            <p>Sentinel-2 Compatible</p>
        </div>
        """, unsafe_allow_html=True)

        return {
            "mode": mode,
            "backbone": backbone,
            "confidence_thresh": confidence_thresh,
            "show_overlay": show_overlay,
            "show_heatmap": show_heatmap,
            "show_ndvi": show_ndvi,
            "show_probabilities": show_probabilities,
        }

def render_single_analysis(settings):
    """Render single image analysis mode."""
    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    crop_names = config.get("crop_classes", {})
    color_map = create_color_map()

    st.markdown('<div class="section-title">📤 Upload Satellite Image</div>',
                unsafe_allow_html=True)

    # Check API status
    api_ready = check_api_health()
    if not api_ready:
        st.warning(f"⚠️ Backend API is unreachable at {API_URL}. Please ensure the FastAPI server is running.")

    col_upload, col_sample = st.columns([2, 1])

    with col_upload:
        uploaded = st.file_uploader(
            "Upload a satellite image (GeoTIFF, PNG, JPG)",
            type=["tif", "tiff", "png", "jpg", "jpeg", "npy"],
            help="Upload a multispectral satellite image for analysis",
        )

    with col_sample:
        st.markdown("**Or use a sample:**")
        use_sample = st.button("🎲 Generate Sample Image", use_container_width=True, disabled=not api_ready)

    # Process image
    image_to_analyze = None
    display_image = None
    file_bytes = None
    filename = "upload.png"

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        filename = uploaded.name
        
        if uploaded.name.endswith('.npy'):
            image_to_analyze = np.load(uploaded)
            if image_to_analyze.shape[0] >= 3:
                display_image = image_to_analyze[:3].transpose(1, 2, 0)
                if display_image.max() > 1:
                    display_image = display_image / display_image.max()
        else:
            pil_img = Image.open(uploaded).convert("RGB")
            display_image = np.array(pil_img) / 255.0
            image_to_analyze = pil_img

    elif use_sample:
        # Generate synthetic sample
        from src.data_loader import SyntheticSatelliteDataset
        ds = SyntheticSatelliteDataset(num_samples=1, image_size=224, seed=np.random.randint(10000))
        sample = ds.data[0]
        image_to_analyze = sample["image"]
        display_image = sample["image"][:3].transpose(1, 2, 0)
        
        # Save to memory buffer to send to API
        buf = io.BytesIO()
        np.save(buf, image_to_analyze)
        file_bytes = buf.getvalue()
        filename = "sample.npy"
        
        st.info(f"Generated sample — True crop: **{crop_names.get(sample['crop_class'], 'Unknown')}**, "
                f"True moisture: **{sample['moisture']:.3f}**")

    if image_to_analyze is not None and file_bytes is not None:
        st.markdown("---")

        if not api_ready:
            st.error("Cannot perform analysis. Backend API is unavailable.")
            return

        # Run prediction via API
        with st.spinner("🔄 Analyzing image via API..."):
            try:
                files = {"file": (filename, file_bytes, "application/octet-stream")}
                response = requests.post(f"{API_URL}/predict", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                else:
                    st.error(f"API Error: {response.text}")
                    return
            except Exception as e:
                st.error(f"Failed to connect to API: {e}")
                return

        # ── Metrics Row ──
        st.markdown('<div class="section-title">📊 Analysis Results</div>',
                    unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Crop</div>
                <div class="metric-value">🌾 {result['crop_name']}</div>
            </div>
            """, unsafe_allow_html=True)
        with m2:
            conf_pct = result['confidence'] * 100
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Confidence</div>
                <div class="metric-value">{conf_pct:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with m3:
            moist_cat = result['moisture_category']
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Moisture Index</div>
                <div class="metric-value" style="color: {moist_cat['color']}">{result['moisture_value']:.3f}</div>
            </div>
            """, unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Moisture Level</div>
                <div class="metric-value" style="color: {moist_cat['color']}; font-size: 1.5rem;">
                    {moist_cat['label']}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")

        # ── Visualizations ──
        st.markdown('<div class="section-title">🗺️ Visual Analysis</div>',
                    unsafe_allow_html=True)

        viz_cols = st.columns(3)

        with viz_cols[0]:
            st.markdown("**Original Image**")
            if display_image is not None:
                st.image(display_image, use_container_width=True, clamp=True)

        if settings["show_overlay"] and display_image is not None:
            with viz_cols[1]:
                st.markdown("**Crop Type Overlay**")
                overlay = create_crop_overlay(
                    (display_image * 255).astype(np.uint8) if display_image.max() <= 1 else display_image,
                    result["crop_class"], color_map, alpha=0.35
                )
                st.image(overlay, use_container_width=True)

        if settings["show_heatmap"] and display_image is not None:
            with viz_cols[2]:
                st.markdown("**Moisture Heatmap**")
                heatmap = create_moisture_heatmap(
                    (display_image * 255).astype(np.uint8) if display_image.max() <= 1 else display_image,
                    result["moisture_value"]
                )
                st.image(heatmap, use_container_width=True)

        # NDVI if multispectral
        if settings["show_ndvi"] and isinstance(image_to_analyze, np.ndarray) and image_to_analyze.shape[0] >= 4:
            st.markdown('<div class="section-title">🌿 Vegetation Index</div>',
                        unsafe_allow_html=True)
            ndvi_img = create_ndvi_visualization(image_to_analyze)
            st.image(ndvi_img, use_container_width=True)

        # ── Probability Distribution ──
        if settings["show_probabilities"]:
            st.markdown('<div class="section-title">📈 Classification Probabilities</div>',
                        unsafe_allow_html=True)

            probs = result["class_probabilities"]

            # Plotly interactive bar chart
            prob_names = [crop_names.get(i, f"Class {i}") for i in range(len(probs))]
            fig = go.Figure(go.Bar(
                x=probs, y=prob_names, orientation="h",
                marker=dict(
                    color=probs,
                    colorscale="Greens",
                    line=dict(width=1, color="rgba(255,255,255,0.1)"),
                ),
                text=[f"{p:.1%}" for p in probs],
                textposition="outside",
            ))
            fig.update_layout(
                title="Crop Classification Probabilities",
                xaxis_title="Probability",
                yaxis=dict(autorange="reversed"),
                template="plotly_dark",
                height=450,
                margin=dict(l=120, r=40, t=50, b=40),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.8)",
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Download Results ──
        st.markdown("---")
        result_json = json.dumps(result, indent=2, default=str)
        st.download_button(
            "📥 Download Results (JSON)",
            data=result_json,
            file_name="crop_moisture_results.json",
            mime="application/json",
            use_container_width=True,
        )


def render_batch_analysis(settings):
    """Render batch analysis mode."""
    st.markdown('<div class="section-title">📊 Batch Analysis</div>',
                unsafe_allow_html=True)

    # Check API status
    api_ready = check_api_health()
    if not api_ready:
        st.error(f"⚠️ Backend API is unreachable at {API_URL}. Cannot perform batch analysis.")
        return

    config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    crop_names = config.get("crop_classes", {})

    st.markdown("Generate and analyze multiple synthetic satellite images.")

    n_samples = st.slider("Number of samples", 10, 100, 30, 10)

    if st.button("🚀 Run Batch Analysis", use_container_width=True):
        from src.data_loader import SyntheticSatelliteDataset
        ds = SyntheticSatelliteDataset(num_samples=n_samples, image_size=224)

        results = []
        progress = st.progress(0)

        for i, sample in enumerate(ds.data):
            try:
                # Save to memory buffer to send to API
                buf = io.BytesIO()
                np.save(buf, sample["image"])
                file_bytes = buf.getvalue()
                
                files = {"file": ("sample.npy", file_bytes, "application/octet-stream")}
                response = requests.post(f"{API_URL}/predict", files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    result["true_crop"] = sample["crop_class"]
                    result["true_moisture"] = sample["moisture"]
                    results.append(result)
                else:
                    st.error(f"API Error on sample {i}: {response.text}")
                    break
            except Exception as e:
                st.error(f"Failed to connect to API on sample {i}: {e}")
                break
                
            progress.progress((i + 1) / n_samples)

        progress.empty()

        if not results:
            return

        # Summary metrics
        st.markdown('<div class="section-title">📊 Batch Summary</div>',
                    unsafe_allow_html=True)

        crop_counts = {}
        moisture_vals = []
        for r in results:
            name = r["crop_name"]
            crop_counts[name] = crop_counts.get(name, 0) + 1
            moisture_vals.append(r["moisture_value"])

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Samples", len(results))
        with m2:
            st.metric("Unique Crops Detected", len(crop_counts))
        with m3:
            st.metric("Avg Moisture", f"{np.mean(moisture_vals):.3f}")

        # Charts
        c1, c2 = st.columns(2)

        with c1:
            pie_img = create_area_pie_chart(crop_counts)
            st.image(pie_img, use_container_width=True)

        with c2:
            hist_img = create_moisture_histogram(moisture_vals)
            st.image(hist_img, use_container_width=True)


def render_training_dashboard(settings):
    """Render training history dashboard."""
    st.markdown('<div class="section-title">📈 Training Dashboard</div>',
                unsafe_allow_html=True)

    history_path = os.path.join(PROJECT_ROOT, "models", "training_history.json")

    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)

        # Summary
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Epochs Trained", len(history["train_loss"]))
        with m2:
            st.metric("Best Val Loss", f"{min(history['val_loss']):.4f}")
        with m3:
            st.metric("Best Accuracy", f"{max(history['val_accuracy']):.3f}")
        with m4:
            st.metric("Best F1", f"{max(history['val_f1']):.3f}")

        # Training curves
        curves_img = create_training_curves(history)
        st.image(curves_img, use_container_width=True)

        # Interactive plots
        st.markdown("### Interactive Training Metrics")

        fig = go.Figure()
        epochs = list(range(1, len(history["train_loss"]) + 1))
        fig.add_trace(go.Scatter(x=epochs, y=history["train_loss"],
                                 mode="lines+markers", name="Train Loss",
                                 line=dict(color="#60a5fa")))
        fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"],
                                 mode="lines+markers", name="Val Loss",
                                 line=dict(color="#f87171")))
        fig.update_layout(
            title="Loss Curves",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.8)",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No training history found. Train a model first!")
        st.markdown("Run: `python -m src.train --dataset synthetic --epochs 10`")

        if st.button("🏋️ Quick Train (5 epochs)", use_container_width=True):
            st.info("Starting quick training...")
            from src.train import Trainer
            config = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
            config["training"]["epochs"] = 5
            config["training"]["batch_size"] = 32
            config["data"]["num_workers"] = 0

            trainer = Trainer(config=config)
            with st.spinner("Training in progress... This may take a few minutes."):
                model, history = trainer.train(
                    dataset_type="synthetic",
                    save_dir=os.path.join(PROJECT_ROOT, "models"),
                )
            st.success("Training complete!")
            st.rerun()


# ── Main App ─────────────────────────────────────────────────
def main():
    render_header()
    settings = render_sidebar()

    mode = settings["mode"]

    if "Single" in mode:
        render_single_analysis(settings)
    elif "Batch" in mode:
        render_batch_analysis(settings)
    elif "Training" in mode:
        render_training_dashboard(settings)

    # Footer
    st.markdown("""
    <div class="footer">
        <p>🛰️ CropVision AI — AI-Driven Crop Type & Moisture Analysis</p>
        <p>Built with PyTorch, Streamlit & Sentinel-2 | ISRO Hackathon 2026</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
