import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def evaluate_model_performance(model, X_test, y_test, model_name="Model", reports_path="./reports"):
    """Evaluates model performance and generates classification reports, confusion matrices, and ROC curves."""
    print(f"\n--- Classification Report for {model_name} ---")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    print(f"\n--- Confusion Matrix for {model_name} ---")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title(f"Confusion Matrix for {model_name}")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.savefig(os.path.join(reports_path, f"{model_name}_confusion_matrix.png"))
    plt.close()
    print(f"Confusion matrix saved to {os.path.join(reports_path, f'{model_name}_confusion_matrix.png')}")

    # ROC Curve
    print(f"\n--- ROC Curve for {model_name} ---")
    if hasattr(model, "predict_proba"):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"Receiver Operating Characteristic (ROC) for {model_name}")
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(reports_path, f"{model_name}_roc_curve.png"))
        plt.close()
        print(f"ROC curve saved to {os.path.join(reports_path, f'{model_name}_roc_curve.png')}")
    else:
        print(f"Model {model_name} does not support predict_proba for ROC curve.")

def plot_feature_importance(model, feature_names, model_name="Model", reports_path="./reports"):
    """Plots feature importance for tree-based models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 8))
        plt.title(f"Feature Importance for {model_name}")
        sns.barplot(x=importances[indices], y=np.array(feature_names)[indices])
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(os.path.join(reports_path, f"{model_name}_feature_importance.png"))
        plt.close()
        print(f"Feature importance plot saved to {os.path.join(reports_path, f'{model_name}_feature_importance.png')}")
    elif hasattr(model, "coef_") and model.coef_.ndim == 1:
        # For linear models like Logistic Regression
        coefficients = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
        sorted_indices = np.argsort(np.abs(coefficients))[::-1]
        
        plt.figure(figsize=(10, 8))
        plt.title(f"Feature Coefficients for {model_name}")
        sns.barplot(x=coefficients[sorted_indices], y=np.array(feature_names)[sorted_indices])
        plt.xlabel("Coefficient Value")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(os.path.join(reports_path, f"{model_name}_feature_coefficients.png"))
        plt.close()
        print(f"Feature coefficients plot saved to {os.path.join(reports_path, f'{model_name}_feature_coefficients.png')}")
    else:
        print(f"Model {model_name} does not directly support feature importance plotting.")
