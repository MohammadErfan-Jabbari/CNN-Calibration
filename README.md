# CNN Calibration: Understanding Confidence in Neural Networks

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Authors:** María Muñoz Pérez, Isabel Carballo Rueda, MohammadErfan Jabbari (me)  
**Course:** Deep Learning - CNN  
**Date:** October 2025

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [References](#references)
- [License](#license)

---

## 🎯 Overview

This project investigates **calibration** in Convolutional Neural Networks (CNNs), addressing a critical question: *Do neural networks' confidence scores accurately reflect their true accuracy?*

While modern CNNs achieve impressive accuracy, they often produce **overconfident predictions** that don't align with empirical performance. This miscalibration poses significant risks in safety-critical applications like medical diagnosis and autonomous driving.

### What is Calibration?

A perfectly calibrated model predicting 80% confidence should be correct 80% of the time. We measure this using:
- **Expected Calibration Error (ECE)**: Quantifies the gap between confidence and accuracy
- **Reliability Diagrams**: Visualize calibration quality
- **Temperature Scaling**: Post-hoc method to improve calibration without retraining

### Research Questions

1. How does model capacity affect calibration with limited data?
2. Can temperature scaling restore reliability without hurting accuracy?
3. Do pre-trained models exhibit better calibration than models trained from scratch?

---

## 🔍 Key Findings

### 1. **Overfitting Breeds Miscalibration**

| Model | Parameters | Test Accuracy | ECE | Confidence Gap |
|-------|-----------|---------------|-----|----------------|
| **LeNet-5** | 61.3K | 77.0% | **0.1614** | 16.1% |
| **Mini-LeNet** | 4.0K | 77.5% | **0.0371** | 1.5% |

- LeNet-5 with excessive capacity (61K params on 8K samples) shows severe overconfidence
- Mini-LeNet (93.4% fewer parameters) achieves better calibration despite similar accuracy
- **Key Insight**: Model capacity must match dataset size to avoid miscalibration

### 2. **Temperature Scaling is Highly Effective**

![Temperature Scaling Results](images/temp_scaling_ece.png)

| Model | Baseline ECE | Calibrated ECE | Reduction | Optimal T |
|-------|-------------|----------------|-----------|-----------|
| LeNet-5 | 0.1614 | 0.0243 | **84.9%** | 3.71 |
| Mini-LeNet | 0.0371 | 0.0329 | 11.3% | 1.23 |

- Temperature scaling dramatically improves LeNet-5's calibration (84.9% ECE reduction)
- Preserves accuracy while restoring reliability
- Optimal temperature serves as a diagnostic: high values indicate severe overconfidence

### 3. **Transfer Learning Provides Better Calibration**

| Model | Type | Total Params | Trainable | Test Acc | ECE |
|-------|------|-------------|-----------|----------|-----|
| MobileNet-V3 | Transfer | 1.5M | 2,050 | 66.8% | 0.0214 |
| ResNet-18 | Transfer | 11.2M | 1,026 | 77.8% | 0.0250 |
| VGG-16 | Transfer | 134.3M | 8,194 | 83.9% | **0.0168** |

- Pre-trained models show superior calibration out-of-the-box (ECE < 0.025)
- VGG-16 requires no temperature adjustment (T = 1.00)
- **Key Insight**: Rich pre-trained features enable better calibration than training from scratch

---

## 📁 Project Structure

```
CNN-Calibration/
├── README.md                          # This file
├── CNN_Calibration_Project.ipynb      # Main Jupyter notebook with full implementation
├── CNN_Calibration_Project.html       # HTML export of notebook
│
├── project_report.tex                 # LaTeX source for academic report
├── project_report.pdf                 # Compiled 3-page report
├── references.bib                     # Bibliography
│
├── images/                            # Visualization outputs
│   ├── reliability_diagrams.png       # Calibration visualizations (before/after)
│   ├── temp_scaling_ece.png          # ECE vs temperature curves
│   └── temp_scaling_nll.png          # NLL vs temperature curves
│
├── data/                              # CIFAR-10 dataset (auto-downloaded)
│   └── cifar-10-batches-py/
│
├── .gitignore                         # Git ignore rules
└── requirements.txt                   # Python dependencies
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

1. **Clone the repository**
   ```bash
   git clone git@github.com:MohammadErfan-Jabbari/CNN-Calibration.git
   cd CNN-Calibration
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download CIFAR-10 dataset**
   
   The dataset will be automatically downloaded when you run the notebook for the first time. The notebook includes:
   ```python
   torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
   ```
   
   Alternatively, manually download from: https://www.cs.toronto.edu/~kriz/cifar.html

### Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
tqdm>=4.65.0
jupyter>=1.0.0
```

---

## 💻 Usage

### Quick Start

1. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook CNN_Calibration_Project.ipynb
   ```

2. **Run all cells** to reproduce the complete analysis:
   - Data loading and preprocessing
   - Model training (LeNet-5, Mini-LeNet, pre-trained models)
   - Calibration evaluation
   - Temperature scaling optimization
   - Visualization generation

### Key Sections

- **Section 1-2**: Setup and data preparation (CIFAR-10 birds vs cats)
- **Section 3-4**: LeNet-5 and Mini-LeNet architecture and training
- **Section 5**: Baseline calibration evaluation
- **Section 6-7**: Temperature scaling implementation and optimization
- **Section 8**: Transfer learning experiments (MobileNet, ResNet, VGG)
- **Section 9**: Comprehensive results and visualizations

### Expected Runtime

- Full notebook execution: ~30-45 minutes (with GPU)
- Training from scratch: ~5-10 minutes per model
- Temperature scaling optimization: ~2-3 minutes per model

---

## 🔬 Methodology

### Dataset

- **Source**: CIFAR-10 (birds vs cats binary classification)
- **Classes**: Bird (class 2) → 0, Cat (class 3) → 1
- **Split**: 8,000 train / 2,000 validation / 2,000 test
- **Preprocessing**: Normalized to [-1, 1]

### Models

#### 1. LeNet-5 (61,326 parameters)
- Classic architecture: 2 conv layers (6, 16 filters) + 3 FC layers
- Trained from scratch for 20 epochs
- Adam optimizer (lr=0.001)

#### 2. Mini-LeNet (4,048 parameters)
- Reduced variant: 2 conv layers (2, 4 filters) + 3 FC layers
- 93.4% fewer parameters than LeNet-5
- Same training configuration

#### 3. Pre-trained Models
- **MobileNet-V3-Small** (1.5M params, 2K trainable)
- **ResNet-18** (11.2M params, 1K trainable)
- **VGG-16** (134.3M params, 8K trainable)
- Fine-tuned for 80 epochs with frozen features

### Calibration Metrics

**Expected Calibration Error (ECE)**:
```
ECE = Σ (|B_m|/n) × |acc(B_m) - conf(B_m)|
```
- Partitions predictions into M=15 bins by confidence
- Measures weighted average gap between accuracy and confidence
- Lower is better (0 = perfect calibration)

**Temperature Scaling**:
```
p_i = exp(z_i/T) / Σ exp(z_j/T)
```
- T > 1: softer predictions (less confident)
- T < 1: sharper predictions (more confident)
- Optimal T minimizes NLL on validation set

---

## 📊 Results

### Reliability Diagrams

![Reliability Diagrams](images/reliability_diagrams.png)

**Before Calibration (Top Row)**:
- LeNet-5 shows severe overconfidence (bars far from diagonal)
- Predictions cluster in high-confidence bins despite lower accuracy
- Mini-LeNet exhibits mild overconfidence

**After Temperature Scaling (Bottom Row)**:
- LeNet-5 bars align with diagonal (T=3.71)
- Confidence scores now reliably reflect true accuracy
- Mini-LeNet requires minimal adjustment (T=1.23)

### Temperature Optimization

![ECE vs Temperature](images/temp_scaling_ece.png)

- **LeNet-5**: U-shaped curve bottoms at T=3.71 (severe initial overconfidence)
- **Mini-LeNet**: Optimal near T=1.2 (already reasonably calibrated)
- **Transfer models**: Minimal adjustment needed (T ≈ 1.0-1.1)

### Model Comparison

| Metric | LeNet-5 | Mini-LeNet | VGG-16 |
|--------|---------|------------|--------|
| **Generalization Gap** | 17.7% | 4.3% | 0.9% |
| **Baseline ECE** | 0.1614 | 0.0371 | 0.0168 |
| **Calibrated ECE** | 0.0243 | 0.0329 | 0.0168 |
| **Optimal Temperature** | 3.71 | 1.23 | 1.00 |

**Key Takeaways**:
1. Excessive capacity → overfitting → miscalibration
2. Temperature scaling repairs overconfidence effectively
3. Pre-trained features provide better calibration than random initialization

---

## 📚 References

1. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q.** (2017). *On Calibration of Modern Neural Networks*. ICML 2017. [Paper](http://proceedings.mlr.press/v70/guo17a.html)

2. **Platt, J.** (1999). *Probabilistic Outputs for Support Vector Machines*. Advances in Large Margin Classifiers.

3. **LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P.** (1998). *Gradient-based learning applied to document recognition*. Proceedings of the IEEE.

4. **Krizhevsky, A.** (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical Report.

5. **He, K., Zhang, X., Ren, S., & Sun, J.** (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.

6. **Simonyan, K., & Zisserman, A.** (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR 2015.

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Course**: Deep Learning - CNN
- **Institution**: Universidad Carlos III de Madrid
- **Dataset**: CIFAR-10 by Alex Krizhevsky
- **Inspiration**: "On Calibration of Modern Neural Networks" by Guo et al. (2017)

---

## 📧 Contact

For questions or collaboration:
- **María Muñoz Pérez**
- **Isabel Carballo Rueda**
- **MohammadErfan Jabbari** - [GitHub](https://github.com/MohammadErfan-Jabbari)

---

## 🔗 Additional Resources

- [Full Project Report (PDF)](project_report.pdf)
- [Interactive Notebook (HTML)](CNN_Calibration_Project.html)
- [Original Paper: Guo et al. 2017](http://proceedings.mlr.press/v70/guo17a.html)

---

**⭐ If you find this project useful, please consider giving it a star!**
