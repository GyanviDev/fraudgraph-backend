"""
train_model.py — FraudGraph
Trains a Random Forest classifier on graph features.
Adds SHAP explainability so every fraud flag comes with a reason.

Outputs:
  fraud_model.pkl   — trained classifier
  shap_explainer.pkl — SHAP TreeExplainer for the model
  feature_names.pkl  — ordered list of feature columns
  evaluation.txt    — precision, recall, F1, confusion matrix
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Note: shap not installed. Run: pip install shap")

# ── Load features ─────────────────────────────────────────────────────────────
df = pd.read_csv("graph_features.csv")
print(f"Loaded {len(df)} user records, {df['label'].sum()} fraud users")

FEATURE_COLS = [
    "out_degree", "in_degree",
    "out_amount_total", "in_amount_total", "amount_ratio",
    "avg_tx_gap_sec", "tx_count_1hr", "unique_receivers",
    "betweenness_centrality", "pagerank",
    "is_in_cycle", "community_fraud_ratio",
]

X = df[FEATURE_COLS].fillna(0)
y = df["label"]

# ── Train / test split (stratified to handle class imbalance) ─────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Model: Random Forest with class balancing ─────────────────────────────────
# class_weight='balanced' is critical — without it the model just predicts
# "not fraud" for everything since fraud is rare.
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# ── Evaluation ────────────────────────────────────────────────────────────────
y_pred     = model.predict(X_test)
y_proba    = model.predict_proba(X_test)[:, 1]

precision  = precision_score(y_test, y_pred)
recall     = recall_score(y_test, y_pred)
f1         = f1_score(y_test, y_pred)
roc_auc    = roc_auc_score(y_test, y_proba)
cm         = confusion_matrix(y_test, y_pred)

cv_scores  = cross_val_score(model, X, y, cv=StratifiedKFold(5), scoring="f1")

report = f"""
=== FraudGraph Model Evaluation ===
Precision : {precision:.3f}   (of flagged, how many are actually fraud?)
Recall    : {recall:.3f}   (of all fraud, how many did we catch?)
F1 Score  : {f1:.3f}
ROC-AUC   : {roc_auc:.3f}

Confusion Matrix:
              Predicted Normal  Predicted Fraud
Actual Normal       {cm[0][0]}              {cm[0][1]}
Actual Fraud        {cm[1][0]}              {cm[1][1]}

5-Fold CV F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}

Feature Importances:
"""
for feat, imp in sorted(zip(FEATURE_COLS, model.feature_importances_),
                         key=lambda x: -x[1]):
    bar = "█" * int(imp * 50)
    report += f"  {feat:<28} {imp:.4f}  {bar}\n"

print(report)

with open("evaluation.txt", "w", encoding="utf-8") as f:
    f.write(report)

# ── SHAP explainer ────────────────────────────────────────────────────────────
if SHAP_AVAILABLE:
    print("Building SHAP explainer...")
    explainer = shap.TreeExplainer(model)
    joblib.dump(explainer, "shap_explainer.pkl")
    print("SHAP explainer saved.")

# ── Save artifacts ────────────────────────────────────────────────────────────
joblib.dump(model,         "fraud_model.pkl")
joblib.dump(FEATURE_COLS,  "feature_names.pkl")

print("\nSaved: fraud_model.pkl, feature_names.pkl, evaluation.txt")
if SHAP_AVAILABLE:
    print("Saved: shap_explainer.pkl")