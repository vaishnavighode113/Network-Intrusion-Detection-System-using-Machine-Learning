"""
main.py
Run this file to execute the entire pipeline:
  1. Load & preprocess data
  2. Train all models
  3. Evaluate best model
  4. Generate all visualizations

Usage:
    python main.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

from src.preprocess  import load_data, preprocess
from src.train_model import train_all_models
from src.evaluate    import evaluate
from src.visualize   import (plot_attack_distribution, plot_confusion_matrix,
                              plot_feature_importance, plot_model_comparison)


def main():
    print("=" * 55)
    print("  🔐 Network Intrusion Detection System")
    print("     Using Machine Learning (Python)")
    print("=" * 55)

    # ── Step 1: Load data ─────────────────────────────────
    print("\n📦 Step 1: Loading Data...")
    train_df, test_df = load_data()

    # ── Step 2: Preprocess ────────────────────────────────
    print("\n🧹 Step 2: Preprocessing Data...")
    X_train, X_test, y_train, y_test, features, le = preprocess(train_df, test_df)

    # ── Step 3: Train models ──────────────────────────────
    print("\n🤖 Step 3: Training Models...")
    results, best_name = train_all_models(X_train, y_train, X_test, y_test)

    # ── Step 4: Evaluate ──────────────────────────────────
    print("\n🎯 Step 4: Evaluating Best Model...")
    preds, cm, class_names = evaluate(X_test, y_test, le)

    # ── Step 5: Visualizations ────────────────────────────
    print("\n📈 Step 5: Generating Visualizations...")
    plot_attack_distribution(train_df)
    plot_confusion_matrix(y_test, preds, le.classes_)
    plot_feature_importance(features)
    plot_model_comparison(results)

    # ── Done ──────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  ✅ Pipeline Complete!")
    print("  📁 All outputs saved in outputs/ folder:")
    for f in sorted(os.listdir('outputs')):
        print(f"     • {f}")
    print("=" * 55)


if __name__ == '__main__':
    main()
