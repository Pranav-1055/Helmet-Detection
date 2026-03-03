import cv2
import cvzone
from ultralytics import YOLO

model = YOLO("Weights/best.pt")
class_labels = model.names

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    results = model(img, conf=0.25)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            confidence = float(box.conf[0])
            cls = int(box.cls[0])

            cvzone.cornerRect(img, (x1, y1, w, h))
            cvzone.putTextRect(
                img,
                f"{class_labels[cls]} {confidence:.2f}",
                (max(0, x1), max(35, y1)),
                scale=0.8,
                thickness=1
            )

    cv2.imshow("Helmet Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
