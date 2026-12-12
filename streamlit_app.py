import os
import time
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Edge Industrial Visual Inspection (ONNX)",
    page_icon="🔍",
    layout="wide",
)

CANDIDATE_ONNX_PATHS = [
    "outputs/anomalib_onnx/weights/onnx/model.onnx",
    "/content/drive/MyDrive/edge_visual_inspection/outputs/anomalib_onnx/weights/onnx/model.onnx",
    "models/model.onnx",
]

CANDIDATE_HEATMAP_PATHS = [
    "outputs/defect_localization_heatmaps.png",
    "/content/drive/MyDrive/edge_visual_inspection/outputs/defect_localization_heatmaps.png",
    "results/defect_localization_heatmaps.png",
]


def resolve_path(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


@st.cache_resource
def load_onnx_session(onnx_path: str):
    providers = ort.get_available_providers()
    active_provider = (
        "CUDAExecutionProvider"
        if "CUDAExecutionProvider" in providers
        else "CPUExecutionProvider"
    )
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        onnx_path, sess_options=sess_options, providers=[active_provider]
    )
    return session, active_provider


def preprocess_image(pil_img: Image.Image, target_hw=(256, 256)) -> np.ndarray:
    """Resizes RGB image to [0, 1] float32 (1, 3, H, W). Anomalib ONNX handles ImageNet norm internally."""
    img_rgb = pil_img.convert("RGB").resize((target_hw[1], target_hw[0]))
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def run_edge_inspection(session: ort.InferenceSession, pil_img: Image.Image):
    inp_meta = session.get_inputs()[0]
    shape = inp_meta.shape
    h = shape[2] if isinstance(shape[2], int) else 256
    w = shape[3] if isinstance(shape[3], int) else 256

    input_tensor = preprocess_image(pil_img, target_hw=(h, w))

    t0 = time.perf_counter()
    outputs = session.run(None, {inp_meta.name: input_tensor})
    latency_ms = (time.perf_counter() - t0) * 1000.0

    out_dict = {meta.name: np.asarray(val) for meta, val in zip(session.get_outputs(), outputs)}

    pred_score = float(out_dict["pred_score"].reshape(-1)[0])
    native_reject = bool(out_dict["pred_label"].reshape(-1)[0])
    anomaly_map = np.squeeze(out_dict["anomaly_map"].astype(np.float32))
    map_max = float(np.max(anomaly_map))

    return anomaly_map, pred_score, map_max, native_reject, latency_ms


def build_overlay(pil_img: Image.Image, anomaly_map: np.ndarray, alpha: float = 0.45):
    orig = np.asarray(pil_img.convert("RGB"))
    amap_resized = cv2.resize(anomaly_map.astype(np.float32), (orig.shape[1], orig.shape[0]))
    # Anchor colormap strictly around calibrated operating range [0.48, 0.54] so good parts stay cool blue
    amap_norm = np.clip((amap_resized - 0.485) / (0.535 - 0.485), 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * amap_norm)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return orig, heatmap_rgb, overlay


st.title("🔍 Edge Industrial Surface Defect Inspection Station")
st.caption(
    "Unsupervised Student-Teacher Anomaly Detection (EfficientAd) | ONNX Runtime Edge Inference | MVTec AD (`metal_nut`)"
)

onnx_path = resolve_path(CANDIDATE_ONNX_PATHS)

with st.sidebar:
    st.header("⚙️ Line Quality Controls")
    score_mode = st.radio(
        "Gating Metric",
        ["Image Anomaly Score (`pred_score`)", "Peak Hotspot Score (`map_max` — best for fine scratches)"],
    )
    default_thresh = 0.502 if "Image" in score_mode else 0.520
    threshold = st.slider(
        "Scrap Sensitivity Threshold",
        min_value=0.485,
        max_value=0.540,
        value=default_thresh,
        step=0.002,
        format="%.3f",
        help="Calibrated from MVTec metal_nut validation range (Good median: 0.498 | Defect median: 0.517).",
    )
    overlay_alpha = st.slider(
        "Heatmap Overlay Opacity",
        min_value=0.10,
        max_value=0.85,
        value=0.45,
        step=0.05,
    )
    st.divider()
    st.markdown("### 📊 Verified Model Specs")
    st.metric("Image AUROC", "0.961")
    st.metric("Pixel Localization AUROC", "0.924")
    st.metric("T4 GPU Latency (P50)", "47.69 ms (21.0 FPS)")
    st.metric("ONNX Artifact Size", "30.8 MB")

tab1, tab2, tab3 = st.tabs([
    "🏭 Live Part Inspection Station",
    "🖼️ MVTec Defect Localization Gallery",
    "⚡ Edge Hardware Benchmark",
])

with tab1:
    if onnx_path is None:
        st.error("ONNX model not found on disk or Google Drive.")
    else:
        session, active_provider = load_onnx_session(onnx_path)
        st.info(f"**Active Edge Runtime:** `{active_provider}` | **Model:** `{os.path.basename(onnx_path)}`")

        source_mode = st.radio(
            "Select Inspection Input",
            ["MVTec AD `metal_nut` Test Sample", "Upload Factory Camera Image (PNG / JPG)"],
            horizontal=True,
        )

        pil_image = None
        if source_mode == "MVTec AD `metal_nut` Test Sample":
            mvtec_test_dir = "datasets/MVTecAD/metal_nut/test"
            if os.path.exists(mvtec_test_dir):
                sample_files = []
                for sub in sorted(os.listdir(mvtec_test_dir)):
                    sub_path = os.path.join(mvtec_test_dir, sub)
                    if os.path.isdir(sub_path):
                        for fn in sorted(os.listdir(sub_path))[:5]:
                            if fn.endswith(".png"):
                                sample_files.append(f"{sub}/{fn}")
                chosen = st.selectbox("Pick MVTec AD `metal_nut` Test Sample", sample_files)
                pil_image = Image.open(os.path.join(mvtec_test_dir, chosen))
            else:
                st.warning("MVTec test folder not found on disk—switch to 'Upload Factory Camera Image'.")
        else:
            uploaded = st.file_uploader("Upload Part Image", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                pil_image = Image.open(uploaded)

        if pil_image is not None:
            anomaly_map, pred_score, map_max, native_reject, latency_ms = run_edge_inspection(session, pil_image)
            fps = 1000.0 / max(latency_ms, 1e-3)

            active_score = pred_score if "Image" in score_mode else map_max
            is_reject = active_score >= threshold

            if is_reject:
                st.error(
                    f"🚨 **REJECT — SURFACE DEFECT DETECTED** | Score: `{active_score:.4f}` "
                    f"(Threshold: `{threshold:.3f}`) | Inference: `{latency_ms:.1f} ms` (`{fps:.1f} FPS`)"
                )
            else:
                st.success(
                    f"✅ **PASS — PART WITHIN QUALITY SPEC** | Score: `{active_score:.4f}` "
                    f"(Threshold: `{threshold:.3f}`) | Inference: `{latency_ms:.1f} ms` (`{fps:.1f} FPS`)"
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Image Score (`pred_score`)", f"{pred_score:.4f}")
            m2.metric("Peak Hotspot (`map_max`)", f"{map_max:.4f}")
            m3.metric("Edge Inference Latency", f"{latency_ms:.1f} ms")
            m4.metric("Line Throughput", f"{fps:.1f} FPS")

            orig_rgb, heatmap_rgb, overlay_rgb = build_overlay(pil_image, anomaly_map, alpha=overlay_alpha)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(orig_rgb, caption="1. Raw Camera Input", use_container_width=True)
            with c2:
                st.image(heatmap_rgb, caption="2. Student-Teacher Anomaly Heatmap", use_container_width=True)
            with c3:
                st.image(overlay_rgb, caption="3. Defect Localization Overlay", use_container_width=True)

with tab2:
    st.subheader("MVTec AD `metal_nut` Validation Localization (Original → Ground Truth → Predicted)")
    heatmap_img_path = resolve_path(CANDIDATE_HEATMAP_PATHS)
    if heatmap_img_path:
        st.image(heatmap_img_path, use_container_width=True)
    else:
        st.warning("Saved heatmap gallery not found.")

with tab3:
    st.subheader("Hardware Latency vs. Accuracy Profiling (100-Iteration Benchmark)")
    bench_df = pd.DataFrame([
        {
            "Hardware / Execution Provider": "Colab 2-vCPU (CPUExecutionProvider)",
            "Precision": "ONNX FP32",
            "Artifact Size (MB)": 30.8,
            "Image AUROC": 0.961,
            "Pixel AUROC": 0.924,
            "P50 Latency (ms)": 1224.85,
            "P99 Latency (ms)": 3182.78,
            "Throughput (FPS)": 0.8,
        },
        {
            "Hardware / Execution Provider": "NVIDIA T4 GPU (CUDAExecutionProvider)",
            "Precision": "ONNX FP32",
            "Artifact Size (MB)": 30.8,
            "Image AUROC": 0.961,
            "Pixel AUROC": 0.924,
            "P50 Latency (ms)": 47.69,
            "P99 Latency (ms)": 50.72,
            "Throughput (FPS)": 21.0,
        },
    ])
    st.dataframe(bench_df, use_container_width=True, hide_index=True)