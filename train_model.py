"""
src/train_model.py
Trains Logistic Regression, Decision Tree, and Random Forest.
Saves the best model to outputs/best_model.pkl
"""

import pickle
import numpy as np
from sklearn.linear_model  import LogisticRegression
from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import RandomForestClassifier
from sklearn.metrics       import accuracy_score
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import load_data, preprocess


def train_all_models(X_train, y_train, X_test, y_test):
    """Train 3 models, print accuracy, return all results."""

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=15, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }

    results = {}
    print("\n📊 Model Training Results")
    print("=" * 45)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds    = model.predict(X_test)
        accuracy = accuracy_score(y_test, preds)
        results[name] = {'model': model, 'accuracy': accuracy, 'predictions': preds}
        print(f"  {name:<25} Accuracy: {accuracy*100:.2f}%")

    print("=" * 45)

    # ── Pick best model ───────────────────────────────────
    best_name = max(results, key=lambda k: results[k]['accuracy'])
    best      = results[best_name]
    print(f"\n🏆 Best Model: {best_name} ({best['accuracy']*100:.2f}%)")

    # ── Save best model ───────────────────────────────────
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/best_model.pkl', 'wb') as f:
        pickle.dump({'name': best_name, 'model': best['model']}, f)
    print(f"✅ Best model saved → outputs/best_model.pkl")

    return results, best_name


if __name__ == '__main__':
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, features, le = preprocess(train_df, test_df)
    results, best = train_all_models(X_train, y_train, X_test, y_test)
