# 🛰️ SmogSniffer – AI-Powered Pollution Detection Using Photographic Data

A deep learning pipeline that classifies air quality levels from **urban street-level images**, leveraging CNNs and transformer-based models. Built on the **Kaggle India-Nepal Air Pollution Image Dataset**, this project visually predicts AQI classes using cutting-edge computer vision techniques.

---

## 📁 Dataset Overview

- **Source**: [Kaggle – Air Pollution Image Dataset (India & Nepal)](https://www.kaggle.com/datasets/adarshrouniyar/air-pollution-image-dataset-from-india-and-nepal)
- **Classes (6 AQI levels)**:
  - `a_Good`
  - `b_Moderate`
  - `c_Unhealthy_for_Sensitive_Groups`
  - `d_Unhealthy`
  - `e_Very_Unhealthy`
  - `f_Severe`
- **Total Images**: ~13,000  
- **Split Strategy**: `split-folders` used for Train / Validation / Test split with stratified class balancing

---

## 🧠 Models Trained

| Model Notebook                   | Description                                                        | Accuracy | F1 Score |
|----------------------------------|--------------------------------------------------------------------|----------|----------|
| `inception_v3.ipynb`             | Baseline pretrained model (ImageNet) with transfer learning        | 63.59%   | -        |
| `psfan.ipynb`                    | PSFAN model using attention mechanisms only                        | 76.8%    | ~77%     |
| `psfan_with_transformer.ipynb`   | PSFAN + Transformer blocks to enhance spatial context              | 64.83%   | 63%      |
| `rpfsan_with_transformer.ipynb`  | RPFSAN (reversed conv) + PSFAN + Transformer hybrid                | 66.71%   | 66%      |
| `msffnet.ipynb`                  | Multi-Scale Feature Fusion Network (best-performing model)         | **95.9%**| **96%**  |

> ✅ All models were implemented in **TensorFlow + Keras**, trained with **transfer learning**, and evaluated using full **classification reports** (precision, recall, F1-score per class).

---

## ⚙️ Techniques Used

- 📦 **Transfer Learning**: InceptionV3 (pretrained on ImageNet)
- 🧱 **Custom CNN Architectures**: Multi-branch, multi-scale, and attention-based designs
- 🔁 **Transformer Modules**: Injected for spatial context enhancement
- 🔄 **Reversed Convolutions**: Improve receptive field and local context
- 🎛️ **Stratified Class Balancing**: Ensures fair representation of all AQI levels
- 📈 **Evaluation**: Confusion matrix + per-class metrics (precision, recall, F1)

---

## 📊 Results Snapshot

**🏆 Best Model**: `msffnet.ipynb`  
- **Accuracy**: **95.9%**  
- **F1 Score**: **96%**  
- **Recall (Severe class)**: **0.99**

### 🔍 Observations
- Significantly better generalization across all AQI categories
- Strong performance even on minority/rare classes like "Severe"

---

