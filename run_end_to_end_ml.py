"""
End-to-End ML Pipeline: Logistic Regression for Placement Prediction
Converted from end_to_end_ml.ipynb
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(SCRIPT_DIR, 'placement.csv')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*60)
print("End-to-End ML Pipeline: Placement Prediction")
print("="*60)

# --- Step 0: Load and Explore Data ---
print("\n--- Step 0: Loading Data ---")
df = pd.read_csv(CSV_PATH)
print(f"Data loaded from: {CSV_PATH}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nDataset Info:")
print(df.info())
print(f"\nShape: {df.shape}")

# Drop the unnamed index column
df = df.iloc[:, 1:]
print(f"\nAfter dropping index column:")
print(df.head())

# --- Step 0.5: EDA - Scatter Plot ---
print("\n--- Step 0.5: Exploratory Data Analysis ---")
plt.figure(figsize=(8, 6))
scatter = plt.scatter(df['cgpa'], df['iq'], c=df['placement'], cmap='coolwarm', edgecolors='k', alpha=0.7)
plt.xlabel('CGPA')
plt.ylabel('IQ')
plt.title('Placement Data: CGPA vs IQ')
plt.colorbar(scatter, label='Placement (0=No, 1=Yes)')
plt.tight_layout()
scatter_path = os.path.join(OUTPUT_DIR, 'scatter_plot.png')
plt.savefig(scatter_path, dpi=150)
plt.close()
print(f"Scatter plot saved to: {scatter_path}")

# --- Step 1: Extract Input and Output Columns ---
print("\n--- Step 1: Extract Input/Output Columns ---")
X = df.iloc[:, 0:2]
y = df.iloc[:, -1]
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# --- Step 2 & 3: Train-Test Split ---
print("\n--- Step 2 & 3: Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape:  {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape:  {y_test.shape}")

# --- Step 2: Scale the Values ---
print("\n--- Step 2: Feature Scaling (StandardScaler) ---")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Scaling complete.")
print(f"X_train (first 5 rows, scaled):\n{X_train[:5]}")

# --- Step 4: Train the Model ---
print("\n--- Step 4: Train the Model (LogisticRegression) ---")
clf = LogisticRegression()
clf.fit(X_train, y_train)
print("Model trained successfully.")
print(f"Coefficients: {clf.coef_}")
print(f"Intercept: {clf.intercept_}")

# --- Step 5: Evaluate the Model ---
print("\n--- Step 5: Evaluate the Model ---")
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Predictions: {y_pred}")
print(f"Actual:      {y_test.values}")
print(f"Accuracy: {acc}")

# --- Decision Regions Plot ---
print("\n--- Decision Regions Plot ---")
try:
    from mlxtend.plotting import plot_decision_regions
    plt.figure(figsize=(8, 6))
    plot_decision_regions(X_train, y_train.values, clf=clf, legend=2)
    plt.title('Decision Regions - Logistic Regression')
    plt.xlabel('CGPA (scaled)')
    plt.ylabel('IQ (scaled)')
    plt.tight_layout()
    decision_path = os.path.join(OUTPUT_DIR, 'decision_regions.png')
    plt.savefig(decision_path, dpi=150)
    plt.close()
    print(f"Decision regions plot saved to: {decision_path}")
except ImportError:
    print("WARNING: mlxtend not installed. Skipping decision regions plot.")
    print("Install with: pip install mlxtend")

# --- Step 6: Save (Deploy) the Model ---
print("\n--- Step 6: Save the Model ---")
model_path = os.path.join(OUTPUT_DIR, 'model.pkl')
pickle.dump(clf, open(model_path, 'wb'))
print(f"Model saved to: {model_path}")

scaler_path = os.path.join(OUTPUT_DIR, 'scaler.pkl')
pickle.dump(scaler, open(scaler_path, 'wb'))
print(f"Scaler saved to: {scaler_path}")

print("\n" + "="*60)
print("Pipeline complete!")
print("="*60)
