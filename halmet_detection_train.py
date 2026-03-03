# HELMET DETECTION - ADVANCED PIPELINE

# 1️⃣ Install YOLOv8
!pip install -q ultralytics

# 2️⃣ Check GPU
!nvidia-smi

# 3️⃣ Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 4️⃣ Train Model (Advanced Settings)
!yolo task=detect mode=train \
model=yolov8m.pt \
data=/content/drive/MyDrive/Datasets/BikeHelmet/data.yaml \
epochs=150 \
imgsz=640 \
batch=16 \
optimizer=AdamW \
lr0=0.001 \
lrf=0.01 \
weight_decay=0.0005 \
cos_lr=True \
patience=25 \
mosaic=1.0 \
mixup=0.2 \
degrees=10 \
translate=0.1 \
scale=0.5 \
fliplr=0.5 \
fl_gamma=1.5 \
device=0 \
project=/content/drive/MyDrive/Helmet_Project \
name=Helmet_Detection_Advanced

# 5️⃣ Validate Model
!yolo task=detect mode=val \
model=/content/drive/MyDrive/Helmet_Project/Helmet_Detection_Advanced/weights/best.pt \
data=/content/drive/MyDrive/Datasets/BikeHelmet/data.yaml

# 6️⃣ Export Model for Deployment (ONNX)
!yolo export \
model=/content/drive/MyDrive/Helmet_Project/Helmet_Detection_Advanced/weights/best.pt \
format=onnx
