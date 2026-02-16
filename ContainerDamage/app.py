
import streamlit as st
from ultralytics import YOLO
import cv2
import os
import tempfile
import numpy as np

# -------------------------------
# Page config
# -------------------------------
st.set_page_config(
    page_title="Container Damage Detection",
    layout="centered"
)

st.title("Container Damage Detection System")
st.write("Upload a container image to detect damage and severity")

# -------------------------------
# Load YOLO model (cached)
# -------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# -------------------------------
# Image uploader
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Save uploaded image temporarily
    temp_dir = tempfile.mkdtemp()
    img_path = os.path.join(temp_dir, uploaded_file.name)
    with open(img_path, "wb") as f:
        f.write(uploaded_file.read())

    # Read image
    img = cv2.imread(img_path)
    if img is None:
        st.error("Failed to load image")
        st.stop()

    h, w, _ = img.shape
    total_area = h * w

    # Run YOLO
    results = model(img_path)

    damage_area = 0

    for r in results:
        for box in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            box_area = (x2 - x1) * (y2 - y1)
            damage_area += box_area
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # Damage percentage
    damage_percent = (damage_area / total_area) * 100

    # Severity classification
    if damage_percent < 10:
        severity = "Minor"
        color = "🟢"
    elif damage_percent < 30:
        severity = "Moderate"
        color = "🟠"
    else:
        severity = "Severe"
        color = "🔴"

    # Display results
    st.subheader("📊 Damage Assessment")
    st.write(f"**Damage Percentage:** {damage_percent:.2f}%")
    st.write(f"**Severity:** {color} {severity}")

    # Convert BGR → RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    st.image(img_rgb, caption="Detected Damage", use_column_width=True)
