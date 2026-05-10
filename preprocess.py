"""
src/preprocess.py
Loads and preprocesses the network traffic dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os


def load_data(train_path='data/train.csv', test_path='data/test.csv'):
    """Load train and test CSV files."""
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    print(f"✅ Data loaded — Train: {train.shape}, Test: {test.shape}")
    return train, test


def preprocess(train_df, test_df):
    """
    Encode categoricals, scale numerics, split features/labels.
    Returns: X_train, X_test, y_train, y_test, feature_names
    """
    # Combine for consistent encoding
    combined = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

    # ── Label encode categorical columns ─────────────────
    cat_cols = ['protocol_type', 'service', 'flag']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col].astype(str))
        encoders[col] = le

    # ── Encode target label ───────────────────────────────
    label_encoder = LabelEncoder()
    combined['label'] = label_encoder.fit_transform(combined['label'])

    # ── Split back into train / test ──────────────────────
    train_enc = combined.iloc[:len(train_df)]
    test_enc  = combined.iloc[len(train_df):]

    feature_cols = [c for c in combined.columns if c != 'label']
    X_train = train_enc[feature_cols].values
    X_test  = test_enc[feature_cols].values
    y_train = train_enc['label'].values
    y_test  = test_enc['label'].values

    # ── Scale numeric features ────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # ── Save encoders & scaler for later use ─────────────
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/encoders.pkl', 'wb') as f:
        pickle.dump({'cat': encoders, 'label': label_encoder, 'scaler': scaler}, f)

    print(f"✅ Preprocessing done")
    print(f"   Classes : {list(label_encoder.classes_)}")
    print(f"   Features: {len(feature_cols)}")

    return X_train, X_test, y_train, y_test, feature_cols, label_encoder


if __name__ == '__main__':
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, features, le = preprocess(train_df, test_df)
    print("\nSample X_train shape:", X_train.shape)
    print("Sample y_train shape:", y_train.shape)
