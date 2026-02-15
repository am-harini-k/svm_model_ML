# SVM Classification Model

## Description
This project implements a Support Vector Machine (SVM) classification model
using both Linear and RBF kernels. The performance of each model is evaluated
using accuracy and confusion matrices.

## Dataset
File: dataset.csv

Columns:
- age
- class
- fare
- survived_or_not (target)

## Steps Performed
- Loaded dataset
- Handled missing values
- Performed feature scaling
- Trained SVM with Linear kernel
- Trained SVM with RBF kernel
- Evaluated accuracy
- Plotted confusion matrices

## How to Run
```bash
pip install -r requirements.txt
python svm_classification.py
