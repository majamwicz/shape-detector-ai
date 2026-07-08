# 🚀 Multi-Task Shape Detector & Counter (PyTorch)

A deep learning project focused on detecting and counting overlapping geometric shapes (addressing the **XOR-like occlusion** problem). The system utilizes Convolutional Neural Networks (CNN) trained on a custom 28x28 binary (black & white) dataset.

> **Technical Note:** Analysis of the input tensors revealed that the dataset consists exclusively of binary images (0.0 or 1.0). The absence of anti-aliasing forces the model to rely on pure geometric pixel arrangements, which is crucial for resolving heavily overlapping shapes.

## 🎯 Project Objectives

1. **Multi-Label Classification (Task 1):** Identify the presence of 6 shape classes (Square, Circle, and 4 Triangle orientations) in noisy, overlapping environments.
2. **Object Counting (Task 2):** Precisely estimate the number of instances for each class (ranging from 0 to 9) using a Multi-head output architecture.

## 🛠 Tech Stack

- **Language:** Python 3.9+
- **Framework:** PyTorch (with **MPS** acceleration for Apple Silicon)
- **Visualization:** Matplotlib, NumPy
- **Data Handling:** Pandas

### 🧠 Model Architecture Highlights

The model utilizes a custom Convolutional Neural Network (CNN) architecture optimized for binary feature extraction and multi-task learning:

- **Spatial Feature Extraction:** Two consecutive blocks of `Conv2d` layers with 3x3 kernels are used to identify geometric primitives (edges, corners, and curves).
- **Training Stability:** `BatchNorm2d` is applied after each convolution to normalize activations, which significantly accelerated convergence on the binary dataset.
- **Dimensionality Reduction:** `MaxPool2d` layers reduce the spatial dimensions from 28x28 to 7x7, concentrating the most important pixel activations for the final decision.
- **Non-Linearity:** `ReLU` activation functions allow the network to learn complex, non-linear relationships between overlapping pixels.
- **Regularization:** A `Dropout (0.3)` layer is implemented before the fully connected layers to ensure the model generalizes well to unseen validation data.
- **Multi-head Logic:** The final `Linear` layer outputs 60 neurons, which are reshaped into 6 independent heads (one per class). Each head performs a 10-way classification to determine the exact count (0–9) for that specific shape.

## 📈 Results

### Task 1: Classification

- **Metric:** Accuracy (Top-2 match)
- **Score:** **78.95%**
- **Loss Function:** `BCEWithLogitsLoss`

### Task 2: Counting

- **Metric:** MAE (Mean Absolute Error)
- **Score:** **0.4386** (Average error of less than half a shape per class)
- **Loss Function:** `CrossEntropyLoss` (calculated independently for each of the 6 class heads)

## 🖼 Inference Visualization

The system includes a dedicated visualization script to compare **Ground Truth (GT)** against **AI Predictions** with a clean, monospaced table output.

## 🚀 Getting Started

1. **Install dependencies:** `pip install -r requirements.txt`
2. **Train the classifier:** `python train.py`
3. **Train the counter:** `python train_counting.py`
4. **Run visual evaluation:** `python visualize_counting.py`
