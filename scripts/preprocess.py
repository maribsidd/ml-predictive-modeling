"""
=============================================================
  Predictive Modeling Using Machine Learning
  Script 1: preprocess.py
  Purpose : Load, encode, scale and split the dataset
=============================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle, os

def preprocess():
    print("=" * 55)
    print("  STEP 1: Loading & Preprocessing Data")
    print("=" * 55)

    df = pd.read_csv("data/employee_data.csv")
    print(f"✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n📋 Columns: {list(df.columns)}")
    print(f"\n🎯 Target Distribution (Attrition):")
    print(df["Attrition"].value_counts())
    print(f"   Attrition Rate: {df['Attrition'].mean()*100:.1f}%\n")

    # ── Encode Categorical Columns ────────────────────────────
    le = LabelEncoder()
    for col in ["Department", "OverTime"]:
        df[col] = le.fit_transform(df[col])
    print("✅ Encoded categorical columns: Department, OverTime")

    # ── Features & Target ─────────────────────────────────────
    X = df.drop("Attrition", axis=1)
    y = df["Attrition"]

    # ── Train / Test Split ────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✅ Train/Test split: {len(X_train)} train | {len(X_test)} test")

    # ── Scale Features ────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("✅ Features scaled with StandardScaler")

    # ── Save preprocessed data ────────────────────────────────
    os.makedirs("models", exist_ok=True)
    with open("models/preprocessed_data.pkl", "wb") as f:
        pickle.dump((X_train_scaled, X_test_scaled,
                     y_train, y_test, X.columns.tolist(), scaler), f)

    print("\n💾 Saved preprocessed data → models/preprocessed_data.pkl")
    print("✅ Preprocessing Complete!\n")
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()

if __name__ == "__main__":
    preprocess()
