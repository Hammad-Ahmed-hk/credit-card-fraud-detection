"""Train the fraud model without data leakage. Needs creditcard.csv in this folder."""
import json
import pickle

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Same order as ALL_FEATURES in app.py
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]

df = pd.read_csv("creditcard.csv").drop_duplicates()
X, y = df[FEATURES].to_numpy(), df["Class"].to_numpy()

# 1. Split first, so the test data stays untouched
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Create synthetic fraud rows from the training data only
X_bal, y_bal = SMOTE(random_state=42).fit_resample(X_train, y_train)

# 3. Train (random forests do not need feature scaling)
print("Training, this can take several minutes...")
model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
model.fit(X_bal, y_bal)

# 4. Test on real, imbalanced data
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
metrics = {
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "pr_auc": average_precision_score(y_test, proba),
    "roc_auc": roc_auc_score(y_test, proba),
    "importances": dict(zip(FEATURES, model.feature_importances_.tolist())),
    # One real test row of each kind, for the demo buttons in the app
    "fraud_example": dict(zip(FEATURES, X_test[y_test == 1][proba[y_test == 1].argmax()].tolist())),
    "legit_example": dict(zip(FEATURES, X_test[y_test == 0][proba[y_test == 0].argmin()].tolist())),
}

with open("fraud_detection_rf_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

for name in ("precision", "recall", "pr_auc", "roc_auc"):
    print(f"{name}: {metrics[name]:.4f}")
