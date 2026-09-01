# Odisha Air Quality Index (AQI) Classification with Explainable AI

An Explainable AI (XAI) framework for **multi-class Air Quality Index (AQI) classification** using machine learning, deep learning, hybrid ensemble learning, and synthetic data augmentation.

The project uses air-quality pollutant measurements to classify AQI into multiple categories and applies XAI techniques to understand which pollutant features contribute most to model predictions.

---

## Project Overview

Air-quality datasets often contain **class imbalance**, where some AQI categories have significantly fewer observations than others. This project investigates a combination of machine learning, deep learning, hybrid ensemble models, and data augmentation techniques to improve AQI classification performance.

The workflow includes:

**Data Preprocessing → Hybrid Class Balancing → VAE-based Augmentation → ML/DL Training → Hyperparameter Optimization → Evaluation → Explainable AI**

---

## Dataset

The dataset consists of air-quality observations collected from **CAAQMS (Continuous Ambient Air Quality Monitoring Stations)** across Odisha.

### Dataset Coverage

* **32 monitoring stations**
* **11 monitoring zones**
* **8 districts of Odisha**
* **6 AQI classes**

### Air Quality Features

The primary pollutant features used for classification include:

* PM2.5
* PM10
* NO₂
* SO₂
* CO
* O₃

The target variable is the corresponding **AQI category/class**.

---

## Data Balancing

Because the original dataset contains class imbalance, a hybrid resampling strategy is applied to the training data.

The balancing pipeline combines:

* **RandomUnderSampler** — reduces over-represented classes
* **SMOTE** — generates synthetic samples for minority classes

This produces a more balanced training dataset before model development.

> **Important:** Resampling is applied only to the training data to avoid data leakage into the test set.

---

## VAE-Based Data Augmentation

A Variational Autoencoder (VAE) is used for additional synthetic feature generation.

### VAE Architecture

**Encoder:**

`Input → 64 → Latent Dimension (8)`

**Decoder:**

`Latent Dimension (8) → 64 → Input Dimension`

The VAE is trained for **100 epochs** on the hybrid-balanced training dataset.

The training objective combines:

* Reconstruction Loss (MSE)
* KL Divergence

After training, random latent samples are passed through the decoder to generate synthetic feature vectors.

The generated feature vectors are paired with labels sampled according to the balanced class distribution and appended to the training data to create an augmented training dataset.

> **Note:** Since the VAE is not class-conditional, the generated feature vectors are not explicitly controlled by AQI class. A conditional VAE would be a potential improvement for class-specific synthetic data generation.

---

## Machine Learning Models

The project evaluates several machine learning models, including:

* XGBoost
* LightGBM
* Random Forest
* Decision Tree
* K-Nearest Neighbors
* Logistic Regression
* Stacking Ensemble

The hybrid stacking model combines multiple base learners to improve classification performance.

---

## Deep Learning Models

Several deep learning architectures are investigated:

* CNN-1D
* RNN
* LSTM
* BiLSTM
* GRU
* Transformer
* TabNet

The models are implemented primarily using **PyTorch**, with TabNet implemented using `pytorch-tabnet`.

---

## Hyperparameter Optimization

**Optuna** is used for automated hyperparameter optimization of the deep learning models.

Parameters such as:

* Learning rate
* Batch size
* Number of epochs
* Weight decay
* Optimizer

are optimized to identify effective model configurations.

---

# Explainable AI (XAI)

Model interpretability is an important component of this project because AQI predictions should not only be accurate but also understandable.

### SHAP

**SHAP (SHapley Additive exPlanations)** is used to analyze feature contributions for:

* Machine learning models
* Augmented ML models
* Hybrid stacking models

SHAP provides both individual prediction explanations and aggregated/global feature-importance analysis.

### Integrated Gradients

**Integrated Gradients**, implemented using **Captum**, is used for feature attribution in deep learning models.

Individual sample-level attributions are aggregated across samples to obtain a global view of feature importance.

### Combined XAI Analysis

Feature importance results from SHAP and Integrated Gradients are combined into a heatmap to compare the importance of pollutant features across:

* ML models
* Augmented ML models
* Deep learning models
* Hybrid models

This helps identify which pollutants consistently influence AQI classification.

---

# Tech Stack

### Programming Language

* Python

### Machine Learning

* scikit-learn
* XGBoost
* LightGBM
* imbalanced-learn

### Deep Learning

* PyTorch
* pytorch-tabnet

### Hyperparameter Optimization

* Optuna

### Explainable AI

* SHAP
* Captum

### Statistical Analysis

* SciPy
* statsmodels
* scikit-posthocs

### Data Processing & Visualization

* pandas
* NumPy
* matplotlib
* seaborn

---

# Results

The following are the current model evaluation results:

| Category | Model           |     Accuracy |     F1-Score |  ROC-AUC |
| -------- | --------------- | -----------: | -----------: | -------: |
| ML       | XGBoost         |     0.983642 |     0.983633 | 0.999477 |
| ML       | LightGBM        |     0.981508 |     0.981526 | 0.999627 |
| TabNet   | TabNet          |     0.959459 |     0.959644 | 0.996872 |
| Hybrid   | Stacking_Hybrid | **0.985775** | **0.985753** | 0.998999 |
| Aug      | LightGBM_Aug    |     0.973684 |     0.973708 | 0.998277 |
| Aug      | XGBoost_Aug     |     0.978663 |     0.978671 | 0.997703 |
| DL       | BiLSTM          |     0.931010 |     0.930829 | 0.991731 |

### Best Accuracy

The **Stacking Hybrid model** achieved the highest accuracy among the listed models:

* **Accuracy:** 98.58%
* **F1-Score:** 98.58%
* **ROC-AUC:** 99.90%

The results demonstrate strong classification performance across both traditional machine learning and deep learning approaches.

> Evaluation metrics should be interpreted together with class-wise performance, confusion matrices, and statistical significance tests rather than accuracy alone.

---

# Visualizations

The repository includes visual analyses such as:

### Class Distribution

* Class distribution before balancing
* Class distribution after hybrid resampling
* Class distribution after VAE augmentation

### Model Evaluation

* Confusion matrices for the best-performing models
* Model performance comparison
* ROC-AUC analysis

### Statistical Analysis

* McNemar test results
* Wilcoxon test results
* Nemenyi post-hoc analysis
* Statistical significance heatmaps

### Explainable AI

* SHAP feature-importance plots
* Integrated Gradients feature attribution
* Combined SHAP + Integrated Gradients heatmap

---

# Project Workflow

```text
Raw AQI Dataset
       ↓
Data Cleaning & Preprocessing
       ↓
Train/Test Split
       ↓
Hybrid Class Balancing
(Random Under-Sampling + SMOTE)
       ↓
Balanced Training Dataset
       ↓
VAE Training
       ↓
Synthetic Feature Generation
       ↓
Augmented Training Dataset
       ↓
 ┌─────────────────────────────┐
 │                             │
 ↓                             ↓
ML Models                  DL Models
 │                             │
 ↓                             ↓
Hybrid Stacking             Evaluation
 │                             │
 └──────────────┬──────────────┘
                ↓
         Model Comparison
                ↓
             XAI
     ┌──────────┴──────────┐
     ↓                     ↓
    SHAP            Integrated Gradients
     └──────────┬──────────┘
                ↓
        Feature Importance
                ↓
       AQI Classification
```

---

# Limitations

The current version of the project has several limitations:

* The observations are primarily treated as independent samples rather than temporal sequences.
* Temporal dependencies in hourly air-quality measurements are not fully modeled.
* The VAE is not class-conditional, so synthetic samples are not explicitly generated for a particular AQI class.
* Spatial relationships between monitoring stations are not explicitly modeled.
* The current system is primarily designed for offline prediction rather than continuous real-time streaming.
* Additional validation across different seasons, locations, and future time periods is required.

---

# Future Work

Future development can focus on:

* Incorporating **temporal/sequential information** from hourly AQI observations
* Developing **conditional VAE-based augmentation** for class-specific synthetic data
* Expanding monitoring-station coverage
* Performing cross-season and cross-location validation
* Incorporating spatial relationships between monitoring stations
* Adding uncertainty estimation to model predictions
* Deploying the framework as a lightweight API/dashboard
* Supporting **real-time AQI category prediction**
* Developing an agentic decision-support layer for pollution alerts and recommendations

---


# Applications

The proposed framework can support:

* AQI category prediction
* Air-quality monitoring
* Pollution trend analysis
* Environmental decision support
* Identification of important pollutants
* Explainable pollution-risk assessment

---

# Author

**Biswabasini Prasad**

B.Tech, Computer Science Engineering
(Data Analytics & Machine Learning)

Centurion University of Technology and Management
Bhubaneswar, Odisha, India


If you use or modify this project, please provide appropriate attribution.
