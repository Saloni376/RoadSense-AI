import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO
import json
from datetime import datetime

# Page Configuration
st.set_page_config(page_title="RoadSense AI | Infrastructure & Traffic Monitor", page_icon="🛣️", layout="wide")

st.title("🛣️ RoadSense AI — Road Safety & Auto-Annotation System")
st.markdown("**Computer Vision Pipeline for Traffic Hazard Detection, Severity Scoring & Dataset Annotation**")

# Load YOLOv8 Nano model (cached so it loads fast)
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# Sidebar Controls
st.sidebar.header("⚙️ Model & Pipeline Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.15, 0.90, 0.35, 0.05)
road_surface_mode = st.sidebar.checkbox("Enable Road Surface Crack/Pothole Texture Analysis (OpenCV)", value=True)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Business Use-Case:**\n"
    "- Automated road audit for Municipal/Highway authorities\n"
    "- Fleet route risk scoring\n"
    "- Auto-labeled YOLO/JSON dataset generation for AI training"
)

# File Uploader
uploaded_file = st.file_uploader("Upload a Road / Dashcam Image (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(image)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    h, w, _ = img_bgr.shape

    # Run YOLOv8 Inference
    results = model.predict(img_bgr, conf=conf_threshold)[0]
    annotated_img = img_bgr.copy()

    detections = []
    yolo_annotations = []
    target_classes = {"car", "truck", "bus", "motorcycle", "bicycle", "person", "traffic light", "stop sign"}

    for box in results.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label in target_classes:
            # Draw bounding box
            color = (0, 255, 127) if label in {"car", "bus", "truck"} else (0, 165, 255)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_img, f"{label} {conf:.2f}", (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            detections.append({
                "Object": label.upper(),
                "Confidence": round(conf, 3),
                "BBox (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                "Area_Ratio (%)": round(((x2 - x1) * (y2 - y1)) / (w * h) * 100, 2)
            })

            # Normalized YOLO format annotation
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            yolo_annotations.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")

    # OpenCV Road Surface Anomaly Detection (Lower half ROI edge/contour roughness analysis)
    anomaly_count = 0
    if road_surface_mode:
        roi_y_start = int(h * 0.55)
        road_roi = img_bgr[roi_y_start:h, :]
        gray = cv2.cvtColor(road_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8)
        kernel = np.ones((7, 7), np.uint8)
        closed_edges = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 150 < area < (w * h * 0.25):
                rx, ry, rw, rh = cv2.boundingRect(cnt)
                aspect_ratio = rw / float(rh + 1e-5)
                if 0.3 <= aspect_ratio <= 6.0:
                    anomaly_count += 1
                    cv2.rectangle(annotated_img, (rx, ry + roi_y_start), (rx + rw, ry + rh + roi_y_start), (0, 0, 255), 2)
                    cv2.putText(annotated_img, "Surface Anomaly", (rx, ry + roi_y_start - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
                    detections.append({
                        "Object": "ROAD_SURFACE_ANOMALY",
                        "Confidence": 0.78,
                        "BBox (x1, y1, x2, y2)": f"({rx}, {ry + roi_y_start}, {rx + rw}, {ry + rh + roi_y_start})",
                        "Area_Ratio (%)": round((rw * rh) / (w * h) * 100, 2)
                    })

    # Calculate Road Risk & Severity Score
    traffic_count = sum(1 for d in detections if d["Object"] != "ROAD_SURFACE_ANOMALY")
    risk_score = min(100, (traffic_count * 6) + (anomaly_count * 12))
    if risk_score >= 60:
        risk_level = "HIGH RISK (Immediate Audit Needed)"
    elif risk_score >= 30:
        risk_level = "MODERATE RISK (Monitor)"
    else:
        risk_level = "LOW RISK (Safe Corridor)"

    # Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Traffic Entities Detected", traffic_count)
    col2.metric("Road Surface Anomalies", anomaly_count)
    col3.metric("Road Risk Index", f"{risk_score}/100")
    col4.metric("Safety Status", risk_level.split(" ")[0])

    # Side-by-Side Image Display
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Input Frame")
        st.image(image, use_container_width=True)
    with c2:
        st.subheader("AI Detection & Surface Analysis")
        st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), use_container_width=True)

    # Structured Data Table & Auto-Annotation Export
    st.subheader("📊 Structured Detection & Annotation Data")
    if detections:
        df = pd.DataFrame(detections)
        st.dataframe(df, use_container_width=True)

        export_payload = {
            "timestamp": datetime.utcnow().isoformat(),
            "image_resolution": {"width": w, "height": h},
            "risk_score": risk_score,
            "risk_status": risk_level,
            "detections": detections,
            "yolo_format_labels": yolo_annotations
        }

        dcol1, dcol2 = st.columns(2)
        with dcol1:
            st.download_button(
                label="⬇️ Download JSON Annotation Dataset",
                data=json.dumps(export_payload, indent=2),
                file_name="rasta_annotation_output.json",
                mime="application/json"
            )
        with dcol2:
            st.download_button(
                label="⬇️ Download YOLO Training Labels (.txt)",
                data="\n".join(yolo_annotations),
                file_name="labels.txt",
                mime="text/plain"
            )
    else:
        st.warning("No objects detected at current confidence threshold. Try lowering the threshold in the sidebar.")
else:
    st.info("👆 Upload any Indian road, highway, or traffic image to run the Computer Vision pipeline.")
