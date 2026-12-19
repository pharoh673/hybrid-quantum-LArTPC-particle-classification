# Hybrid Quantum–Classical Particle Classification

This repository contains a hybrid **quantum–classical deep learning model** for
particle physics classification using **LArTPC detector images**.

The project combines a **physics-aware multi-scale CNN** with a **Qulacs-based
quantum circuit head**, and is deployed through a **Gradio interface** for
interactive inference.

---
## Demo: Images & Gradio Interface

### Sample Particle Images

<img src="test1" width="350">
<img src="test2.png" width="350">

These examples show particle interaction images used as input to the model,
derived from LArTPC detector projections (xy, yz, zx views encoded as RGB).

---

### Model Output & Class Probabilities

<img src="scores.png" width="800">

The model outputs class probabilities for each particle type, including
confidence scores for the predicted class.

---

### Gradio Demo (Video)

▶️ **Recorded Gradio demo showing real-time particle classification**  
Click below to watch the demo:

[🎥 Watch Gradio Demo](test_gradio_video.mp4)

The Gradio interface allows users to upload particle images and receive
real-time predictions with probability visualizations.

---
## Particle Classes

The model classifies the following particle types:
- Electron
- Gamma
- Muon
- Pion
- Proton

---

## Dataset & Representation

- ~5,000 training images
- Data from **3D energy deposition**, projected into **2D planes**
- Views: **xy, yz, zx**, encoded as **RGB channels**
- Input resolution: `256×256` (auto-resized to `128×128`)

---

## Model Architecture

### Physics-Aware CNN Backbone
- Multi-scale convolutional network
- Dilated convolutions with dilation rates **1 / 2 / 3**
- Designed to capture:
  - Narrow particle tracks
  - Wide electromagnetic showers

### Classical Bottleneck
- Feature compression using a **tanh-based bottleneck**
- Acts as a quantum-inspired interface between CNN and QNN

### Quantum Head
- Implemented using **Qulacs**
- Classical features encoded into quantum states
- Pauli observable measurements used for classification
- Hybrid classical–quantum inference pipeline

---

## Preprocessing

- Log-scaling of energy deposition
- Sparse normalization
- Physics-aware input preparation

---

## Training

- Framework: **TensorFlow 2.15.1**
- GPU acceleration enabled
- Multi-class classification setup
- Training logs and evaluation artifacts are included

---
## Running the demo

- [hybrid-quantum-LArTPC-particle-classification.ipynb](hybrid-quantum-LArTPC-particle-classification.ipynb)

The notebook uses Google Drive paths under `/content/drive/MyDrive/physics/`. Update the paths to your data before training. The [Gradio script](gradio_particle_classifier.py) looks for a compatible checkpoint in the working directory (`model_weights_only.weights.h5`, `model_weights_only.h5` or `best_physics_aware.h5`). These files are absent from this checkout. The recorded video and example predictions above can be viewed without training.


## Notes

- The notebook is intended for **experimentation and reference**
- Full retraining is computationally expensive
- Inference requires separately supplied model weights.
- This is not a production deployment

---

## Usage

Open the notebook in **Google Colab** or locally with GPU support,
and run selected cells to inspect the model and inference pipeline.

---

## Final Note

This repository documents a **hybrid quantum–classical approach to particle
physics classification**, focusing on architecture design and integration
rather than optimization or deployment.
