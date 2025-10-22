# MOTO Orientation Classification

This project focuses on **automatic motorcycle image orientation classification** — determining whether a motorcycle photo is upright (0°), rotated 90°, upside down (180°), or rotated 270°.  
The model helps preprocess datasets for computer vision tasks by automatically detecting and correcting image orientation.

---

## Project Overview

Motorcycle images from various sources (such as marketplaces and user uploads) often have inconsistent orientations.  
This project uses **deep learning (ResNet-based model)** to classify the rotation angle of each image into one of four categories:

- `0°` — Correct upright orientation  
- `90°` — Rotated 90 degrees clockwise  
- `180°` — Upside down  
- `270°` — Rotated 270 degrees counterclockwise  

---

## Model & Approach

- **Model:** ResNet-18 (pretrained on ImageNet)  
- **Framework:** PyTorch  
- **Training setup:** Fine-tuned final fully connected layer for 4-class classification  
- **Augmentations:** Image rotation, flipping, and normalization  
- **Evaluation metrics:** Accuracy, Precision, Recall, F1-score, and Confusion Matrix  