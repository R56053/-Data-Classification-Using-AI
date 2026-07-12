"""
===============================================================================
 DecodeLabs — Project 2: Data Classification Using AI
 Author    : Rahul Kumar
 Working at: DecodeLabs
 Concept   : Supervised Learning with K-Nearest Neighbors (KNN)
 Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
 Framework : IPO (Input -> Process -> Output)
===============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)

RANDOM_STATE = 42  

def load_and_explore_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="species")
    class_names = iris.target_names

    print("=" * 70)
    print("STAGE 1: RAW MATERIAL — THE IRIS BENCHMARK")
    print("=" * 70)
    print(f"Samples   : {X.shape[0]}  (Balanced)")
    print(f"Classes   : {len(class_names)}  -> {list(class_names)}")
    print(f"Dimensions: {X.shape[1]}  -> {list(X.columns)}")
    print("\nFirst 5 rows:\n", X.head())
    print("\nClass distribution:\n", y.value_counts().sort_index().to_string())
    print()
    return X, y, class_names

def scale_features(X_train, X_test):
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def split_data(X, y, test_size=0.2):
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        shuffle=True,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print("=" * 70)
    print("STAGE 2: STRUCTURAL INTEGRITY — THE SPLIT")
    print("=" * 70)
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set    : {X_test.shape[0]} samples\n")
    return X_train, X_test, y_train, y_test

def find_optimal_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    error_rates = []
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error_rates.append(np.mean(preds != y_test))

    optimal_k = k_range[int(np.argmin(error_rates))]

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), error_rates, marker="o", linestyle="-", color="#1a4d7a")
    plt.axvline(optimal_k, color="orange", linestyle="--", label=f"Optimal K = {optimal_k}")
    plt.title('Tuning the Engine: Choosing "K"')
    plt.xlabel("K Value")
    plt.ylabel("Error Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("elbow_curve.png", dpi=150)
    plt.close()

    print("=" * 70)
    print("STAGE 3: TUNING THE ENGINE — CHOOSING K")
    print("=" * 70)
    print(f"Optimal K found: {optimal_k} (lowest error rate = {min(error_rates):.4f})\n")
    return optimal_k

def train_model(X_train, y_train, k):
    
    model = KNeighborsClassifier(n_neighbors=k)   
    model.fit(X_train, y_train)                   
    return model

def evaluate_model(model, X_test, y_test, class_names):
    predictions = model.predict(X_test)            

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    cm = confusion_matrix(y_test, predictions)

    print("=" * 70)
    print("STAGE 4: OUTPUT VALIDATION")
    print("=" * 70)
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score : {f1:.4f}  (weighted average — the harmonic mean of "
          f"precision & recall)")
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, target_names=class_names))

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title("The Diagnostic Tool: Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    return acc, f1, cm

def main():
    print("=" * 70)
    print("DecodeLabs — Project 2: Data Classification Using AI")
    print("Working at DecodeLabs | Rahul Kumar")
    print("=" * 70)
    print()

    X, y, class_names = load_and_explore_data()

    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    best_k = find_optimal_k(X_train_scaled, y_train, X_test_scaled, y_test)

    model = train_model(X_train_scaled, y_train, k=best_k)

    evaluate_model(model, X_test_scaled, y_test, class_names)

    print("=" * 70)
    print("BONUS: Predicting a brand-new sample")
    print("=" * 70)
    new_sample = pd.DataFrame(
        [[5.1, 3.5, 1.4, 0.2]], columns=X.columns  
    )
    new_sample_scaled = scaler.transform(new_sample)
    prediction = model.predict(new_sample_scaled)[0]
    print(f"New sample measurements: {new_sample.values.tolist()[0]}")
    print(f"Predicted species: {class_names[prediction]}")

if __name__ == "__main__":
    main()