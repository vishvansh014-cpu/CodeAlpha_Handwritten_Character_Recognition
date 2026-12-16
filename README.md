# Handwritten Character Recognition (HCR)

A Convolutional Neural Network (CNN) built with **PyTorch** to recognize handwritten digits and letters across **47 balanced classes** using the **EMNIST** dataset. Includes custom image preprocessing and inference support for predicting characters from external images.

---

## 📋 Overview

This project was developed as part of the **CodeAlpha Machine Learning Internship**. It trains a custom CNN (`HCR_CNN`) on the EMNIST Balanced dataset—accounting for EMNIST's transposed image orientation—and provides an end-to-end inference pipeline capable of cropping, centering, and classifying arbitrary character images.

### Key Highlights
- **Dataset:** EMNIST (`split='balanced'`) — 112,800 training images & 18,800 test images across 47 classes (`0–9`, `A–Z`, and merged lowercase characters).
- **Orientation Correction:** Automatically rotates (`rot90`) and flips raw EMNIST tensors so characters are upright before training.
- **Model Architecture:** Lightweight 2-block CNN with Batch Normalization, MaxPooling, and Dropout regularization.
- **Performance:** Achieves **86.80% test accuracy** in just 5 epochs.
- **Custom Inference Pipeline:** `predict_custom_image()` handles background inversion, thresholding, bounding-box cropping, 20×20 aspect-ratio scaling, and 28×28 canvas centering to match EMNIST formatting.
---

## 🧠 Model Architecture (`HCR_CNN`)

| Layer Type | Configuration | Output Shape |
| :--- | :--- | :--- |
| **Input** | Grayscale Image | `(1, 28, 28)` |
| **Conv2d + BatchNorm + ReLU** | 32 filters, `3×3` kernel, `padding=1` | `(32, 28, 28)` |
| **MaxPool2d** | `2×2` window | `(32, 14, 14)` |
| **Conv2d + BatchNorm + ReLU** | 64 filters, `3×3` kernel, `padding=1` | `(64, 14, 14)` |
| **MaxPool2d + Dropout** | `2×2` window, `p=0.25` | `(64, 7, 7)` |
| **Flatten** | — | `(3136)` |
| **Linear + ReLU + Dropout** | 256 units, `p=0.5` | `(256)` |
| **Linear (Output)** | 47 classes | `(47)` |

---

## 📊 Training & Evaluation Results

Trained on GPU (`CUDA`) using **Adam** (`lr=0.001`) and **Cross-Entropy Loss** with a batch size of `64`:

| Epoch | Training Loss |
| :---: | :---: |
| 1 / 5 | `0.9903` |
| 2 / 5 | `0.6663` |
| 3 / 5 | `0.5945` |
| 4 / 5 | `0.547
