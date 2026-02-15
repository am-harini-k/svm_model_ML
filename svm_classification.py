import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("dataset.csv")

# -----------------------------
# Handle missing values
# -----------------------------
df["age"].fillna(df["age"].median(), inplace=True)
df["fare"].fillna(df["fare"].median(), inplace=True)
df["class"].fillna(df["class"].mode()[0], inplace=True)

# -----------------------------
# Features and target
# -----------------------------
X = df[["age", "class", "fare"]]
y = df["survived_or_not"]

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Feature scaling (IMPORTANT for SVM)
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Train SVM models
# -----------------------------
svm_linear = SVC(kernel="linear", random_state=42)
svm_rbf = SVC(kernel="rbf", random_state=42)

svm_linear.fit(X_train_scaled, y_train)
svm_rbf.fit(X_train_scaled, y_train)

# -----------------------------
# Predictions
# -----------------------------
y_pred_linear = svm_linear.predict(X_test_scaled)
y_pred_rbf = svm_rbf.predict(X_test_scaled)

# -----------------------------
# Accuracy evaluation
# -----------------------------
acc_linear = accuracy_score(y_test, y_pred_linear)
acc_rbf = accuracy_score(y_test, y_pred_rbf)

print("Linear Kernel Accuracy:", round(acc_linear, 3))
print("RBF Kernel Accuracy:", round(acc_rbf, 3))

# -----------------------------
# Confusion Matrices
# -----------------------------
cm_linear = confusion_matrix(y_test, y_pred_linear)
cm_rbf = confusion_matrix(y_test, y_pred_rbf)

# -----------------------------
# Plot confusion matrices
# -----------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.heatmap(cm_linear, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Linear Kernel")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.subplot(1, 2, 2)
sns.heatmap(cm_rbf, annot=True, fmt="d", cmap="Greens")
plt.title("Confusion Matrix - RBF Kernel")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()
