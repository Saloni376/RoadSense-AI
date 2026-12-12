# RoadSense AI 🛣️

A lightweight Computer Vision tool that spots traffic hazards, flags road surface damage, and exports training-ready annotation files from everyday road or dashcam photos.

🔗 **Live Demo:** [roadsense-ai-saloni.streamlit.app](https://roadsense-ai-saloni.streamlit.app)

---

### Why I Built This
Monitoring road conditions in Indian cities usually runs into two bottlenecks:
1. Dedicated road-survey vans with LiDAR and depth sensors are expensive, so smaller roads rarely get scanned regularly.
2. Training custom AI models for Indian roads takes thousands of manually labeled images—drawing bounding boxes by hand eats up massive time and budget.

I wanted to see if a single lightweight web app could run on standard dashcam or phone photos, give an instant road safety score, and automatically generate the exact label files an ML engineer needs to train a better model.

---

### What It Does
* **Detects Moving Traffic:** Uses **YOLOv8 (`yolov8n`)** to identify vehicles and road entities (`CAR`, `TRUCK`, `BUS`, etc.) with adjustable confidence thresholds.
* **Flags Road Surface Damage:** Standard pre-trained models don't recognize water-logged or uneven Indian potholes. To solve this without needing a heavy GPU, the app crops the lower 45% of the frame (ignoring sky and buildings) and uses **OpenCV** (`GaussianBlur`, `Adaptive Thresholding`, and `Morphological Closing`) to isolate dark, rough road anomalies.
* **Calculates a Road Risk Score:** Combines traffic density and surface anomaly counts into a quick `0–100` risk rating (`LOW`, `MODERATE`, `HIGH`).
* **One-Click Dataset Export:** Every processed image can be downloaded immediately as:
  * **Normalized YOLO labels (`.txt`)** (`<class_id> <x_center> <y_center> <width> <height>`) ready for model training.
  * **Structured JSON payloads (`.json`)** containing timestamps, image resolution, risk scores, and pixel bounding boxes.

---

### How It Works Under the Hood
```text
Uploaded Image (JPG/PNG)
       │
       ├──► YOLOv8 (PyTorch) ──────────────► Traffic Bounding Boxes
       │
       └──► OpenCV Lower-Frame ROI ────────► Pothole / Surface Anomaly Boxes
                     │
                     ▼
        Risk Score + Pandas Table + YOLO (.txt) & JSON Export
```
Tech Stack
Language: Python 3

Deep Learning & Vision: Ultralytics YOLOv8 (PyTorch), OpenCV (opencv-python-headless), NumPy, Pillow

Data & Web Interface: Streamlit, Pandas, json, datetime

Deployment: GitHub CI/CD on Streamlit Community Cloud (Debian Linux container with libgl1 and libglib2.0-0)
```
Run It Locally
git clone [https://github.com/Saloni376/RoadSense-AI.git](https://github.com/Saloni376/RoadSense-AI.git)
cd RoadSense-AI
pip install -r requirements.txt
streamlit run app.py
```
What's Next
Custom Pothole Model: Use the exported YOLO .txt labels from this tool to fine-tune a custom YOLOv8-seg model specifically for Indian road cracks and potholes.

GPS Mapping: Extract EXIF location metadata from dashcam photos to plot high-risk road clusters on a city map.

Video Tracking: Add frame-by-frame object tracking (ByteTrack) so continuous dashcam videos don't double-count the same pothole across frames.
If you want to run this on your own machine:
```
