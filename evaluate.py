"""
src/evaluate.py
Evaluates the best model and prints full classification report.
"""

import pickle
import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import load_data, preprocess


def evaluate(X_test, y_test, label_encoder):
    """Load best model, evaluate, print metrics."""

    with open('outputs/best_model.pkl', 'rb') as f:
        saved = pickle.load(f)

    model     = saved['model']
    name      = saved['name']
    preds     = model.predict(X_test)
    accuracy  = accuracy_score(y_test, preds)
    f1        = f1_score(y_test, preds, average='weighted')
    class_names = label_encoder.classes_

    print(f"\n🔍 Evaluation — {name}")
    print("=" * 55)
    print(f"  Accuracy  : {accuracy*100:.2f}%")
    print(f"  F1 Score  : {f1*100:.2f}%")
    print("=" * 55)
    print("\n📋 Classification Report:\n")
    print(classification_report(y_test, preds, target_names=class_names))

    print("\n🗂️  Confusion Matrix:")
    cm = confusion_matrix(y_test, preds)
    print(f"{'':>10}", end='')
    for c in class_names:
        print(f"{c:>10}", end='')
    print()
    for i, row in enumerate(cm):
        print(f"{class_names[i]:>10}", end='')
        for val in row:
            print(f"{val:>10}", end='')
        print()

    return preds, cm, class_names


if __name__ == '__main__':
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, features, le = preprocess(train_df, test_df)
    evaluate(X_test, y_test, le)
