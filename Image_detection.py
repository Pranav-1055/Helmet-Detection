import cv2
import math
import cvzone
from ultralytics import YOLO

# Load trained YOLO model
model = YOLO("Weights/best.pt")

# Automatically read class names from model
class_labels = model.names

# Load image
img = cv2.imread("test.jpg")

# Run detection
results = model(img, conf=0.25)

# Process detections
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        w, h = x2 - x1, y2 - y1

        confidence = float(box.conf[0])
        cls = int(box.cls[0])

        if confidence > 0.25:
            cvzone.cornerRect(img, (x1, y1, w, h))
            cvzone.putTextRect(
                img,
                f"{class_labels[cls]} {confidence:.2f}",
                (max(0, x1), max(35, y1)),
                scale=0.8,
                thickness=1
            )

# Show image
cv2.imshow("Helmet Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
