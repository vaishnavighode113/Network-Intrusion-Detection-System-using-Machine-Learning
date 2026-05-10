"""
src/visualize.py
Generates and saves all charts to outputs/
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import load_data, preprocess

os.makedirs('outputs', exist_ok=True)
COLORS = ['#2196F3', '#F44336', '#FF9800', '#4CAF50', '#9C27B0']


def plot_attack_distribution(train_df):
    """Bar chart of attack type counts."""
    counts = train_df['label'].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(counts.index, counts.values, color=COLORS, edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_title('Network Traffic — Attack Type Distribution', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Traffic Type', fontsize=12)
    ax.set_ylabel('Number of Records', fontsize=12)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('outputs/attack_distribution.png', dpi=150)
    plt.close()
    print("✅ Saved: outputs/attack_distribution.png")


def plot_confusion_matrix(y_test, preds, class_names):
    """Heatmap confusion matrix."""
    cm  = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=ax)
    ax.set_title('Confusion Matrix — Random Forest', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=150)
    plt.close()
    print("✅ Saved: outputs/confusion_matrix.png")


def plot_feature_importance(feature_names):
    """Top 10 feature importances from Random Forest."""
    with open('outputs/best_model.pkl', 'rb') as f:
        saved = pickle.load(f)
    model = saved['model']

    if not hasattr(model, 'feature_importances_'):
        print("⚠️  Feature importance not available for this model.")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:10]
    top_features = [feature_names[i] for i in indices]
    top_scores   = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top_features[::-1], top_scores[::-1], color='#2196F3', edgecolor='white')
    for bar, val in zip(bars, top_scores[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=10)
    ax.set_title('Top 10 Most Important Features', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Feature Importance Score', fontsize=12)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png', dpi=150)
    plt.close()
    print("✅ Saved: outputs/feature_importance.png")


def plot_model_comparison(results):
    """Bar chart comparing accuracy of all 3 models."""
    names  = list(results.keys())
    scores = [results[n]['accuracy'] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, scores, color=COLORS[:3], edgecolor='white', linewidth=0.8, width=0.5)
    for bar, val in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.savefig('outputs/model_comparison.png', dpi=150)
    plt.close()
    print("✅ Saved: outputs/model_comparison.png")


if __name__ == '__main__':
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, features, le = preprocess(train_df, test_df)

    # Need trained models for comparison plot — import train
    from src.train_model import train_all_models
    results, _ = train_all_models(X_train, y_train, X_test, y_test)
    preds = results['Random Forest']['predictions']

    plot_attack_distribution(train_df)
    plot_confusion_matrix(y_test, preds, le.classes_)
    plot_feature_importance(features)
    plot_model_comparison(results)

    print("\n🎉 All visualizations saved to outputs/")
