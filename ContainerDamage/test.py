from ultralytics import YOLO
import cv2
import os

# to check correct directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

model = YOLO("yolov8n.pt")

img_path = os.path.join("data", "test image", "test5.png")
print("Using image:", img_path)

if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found at {img_path}")

img = cv2.imread(img_path)
h, w, _ = img.shape
total_area = h * w

results = model(img_path)

damage_area = 0

for r in results:
    for box in r.boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)
        box_area = (x2 - x1) * (y2 - y1)
        damage_area += box_area
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

damage_percent = (damage_area / total_area) * 100

if damage_percent < 10:
    severity = "Minor"
elif damage_percent < 30:
    severity = "Moderate"
else:
    severity = "Severe"

cv2.putText(
    img,
    f"Damage: {damage_percent:.2f}% ({severity})",
    (30, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.imwrite("output.jpg", img)
print("Done. Output saved as output.jpg")
