# 🎓 Placement Prediction using Logistic Regression

An end-to-end Machine Learning pipeline that predicts student placement outcomes based on **CGPA** and **IQ** scores using Logistic Regression.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline Steps](#pipeline-steps)
- [Results](#results)
- [Technologies Used](#technologies-used)

---

## Overview

This project demonstrates a complete ML workflow — from data loading and exploratory analysis to model training, evaluation, and deployment (model serialization). A **Logistic Regression** classifier is trained on student data to predict whether a student will be placed (1) or not (0).

---

## Dataset

The dataset (`placement.csv`) contains **100 records** with the following features:

| Feature     | Type    | Description                          |
|-------------|---------|--------------------------------------|
| `cgpa`      | float64 | Cumulative GPA of the student        |
| `iq`        | float64 | IQ score of the student              |
| `placement` | int64   | Target — 1 (Placed) / 0 (Not Placed) |

---

## Project Structure

```
placement-project-logistic-regression/
├── placement.csv                 # Raw dataset
├── modified_placement_data.csv   # Modified dataset variant
├── end_to_end_ml.ipynb           # Original Jupyter Notebook (Colab)
├── run_end_to_end_ml.py          # Standalone Python script
├── output/                       # Generated outputs
│   ├── scatter_plot.png          # EDA scatter plot
│   ├── decision_regions.png      # Decision boundary plot (requires mlxtend)
│   ├── model.pkl                 # Trained Logistic Regression model
│   └── scaler.pkl                # Fitted StandardScaler
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.8+
- pip

### Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn
```

**Optional** — for the decision boundary visualization:

```bash
pip install mlxtend
```

---

## Usage

### Run the Pipeline

```bash
python run_end_to_end_ml.py
```

This will:
1. Load and explore the dataset
2. Generate an EDA scatter plot → `output/scatter_plot.png`
3. Split data into train/test sets (90/10)
4. Scale features using `StandardScaler`
5. Train a Logistic Regression model
6. Evaluate accuracy on the test set
7. Save the trained model → `output/model.pkl`
8. Save the scaler → `output/scaler.pkl`

### Use the Saved Model for Predictions

```python
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open('output/model.pkl', 'rb'))
scaler = pickle.load(open('output/scaler.pkl', 'rb'))

# Predict for a new student (CGPA=7.5, IQ=130)
new_data = np.array([[7.5, 130]])
new_data_scaled = scaler.transform(new_data)
prediction = model.predict(new_data_scaled)

print("Placed" if prediction[0] == 1 else "Not Placed")
```

---

## Pipeline Steps

| Step | Description |
|------|-------------|
| **0. Data Loading & EDA** | Load CSV, inspect shape/types, generate scatter plot |
| **1. Feature Extraction** | Separate input features (`cgpa`, `iq`) and target (`placement`) |
| **2. Feature Scaling** | Standardize features using `StandardScaler` (zero mean, unit variance) |
| **3. Train-Test Split** | 90% training, 10% testing |
| **4. Model Training** | Fit `LogisticRegression` on scaled training data |
| **5. Evaluation** | Compute accuracy score on test set |
| **6. Model Saving** | Serialize model and scaler with `pickle` |

---

## Results

- **Model:** Logistic Regression (L2 regularization, `lbfgs` solver)
- **Test Accuracy:** ~80–90% (varies with random split)
- **Output Artifacts:** Trained model (`model.pkl`), scaler (`scaler.pkl`), plots

---

## Technologies Used

- **Python** — Core language
- **NumPy** — Numerical computing
- **Pandas** — Data manipulation
- **Matplotlib** — Data visualization
- **Scikit-learn** — ML model, preprocessing, evaluation
- **mlxtend** *(optional)* — Decision boundary visualization
- **Pickle** — Model serialization
