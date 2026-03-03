# Helmet-Detection

# Helmet Detection System using YOLOv8

An advanced object detection pipeline for motorcycle helmet detection using YOLOv8.  
This project is designed for training and deployment on Google Colab with GPU support and includes advanced data augmentation, optimizer tuning, and ONNX export for production use.

---

## Project Overview

This project trains a YOLOv8-based object detection model to identify helmet usage in images or video streams.

The pipeline includes:
- GPU-accelerated training on Google Colab
- Advanced augmentation techniques
- AdamW optimizer with cosine learning rate scheduling
- Automatic best-model selection
- ONNX export for deployment

---

## Model Details

- Model Architecture: YOLOv8 Medium (`yolov8m.pt`)
- Task: Object Detection
- Classes: Helmet / No-Helmet (as defined in dataset)
- Framework: Ultralytics YOLOv8
- Training Platform: Google Colab (GPU)

---

## Installation

Install YOLOv8 using Ultralytics:
pip install ultralytics

---

## Hardware Requirements

- NVIDIA GPU (T4 / P100 / V100 recommended)
- CUDA-enabled environment
- Google Colab preferred
