# 🛡️ Fraud Shield: Credit Card Fraud Detection

A Streamlit app and training notebook that classify credit card transactions as legitimate or fraudulent with a Random Forest model.

## Results

Measured on 20% of the data held out before any resampling, so the test set keeps the real class imbalance.

| Metric | Score |
|---|---|
| Precision (fraud) | 0.8152 |
| Recall (fraud) | 0.7895 |
| PR-AUC | 0.8081 |
| ROC-AUC | 0.9751 |

The model catches 75 of the 95 frauds in the test set, and 75 of its 92 fraud alerts are correct.

## What's inside

| File | Purpose |
|---|---|
| `train.py` | Trains and evaluates the model, then saves it with its metrics |
| `app.py` | Streamlit app that scores a transaction |
| `fraud_detection_rf_model.pkl` | Trained Random Forest |
| `metrics.json` | Test scores, feature importances and demo examples used by the app |
| `CreditCardFraudDetection.ipynb` | Original exploration (see the note below) |
| `*.png` | Charts from the original notebook |
| `requirements.txt` | Python dependencies |

## Data

[Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle: 284,807 European card transactions, of which 492 are fraud. After removing duplicate rows, 283,726 remain, of which 473 are fraud. Features are `V1` to `V28` (anonymised PCA components) plus `Amount` and `Time`. **The CSV is not included in this repository.**

## Run the app

```bash
git clone https://github.com/Hammad-Ahmed-hk/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
streamlit run app.py
```

The app takes `V1` to `V28`, `Amount` and `Time`. You can type values, paste them or load an example.

## Retrain the model

Download `creditcard.csv` from Kaggle into the project folder, then run:

```bash
python train.py
```

## Method

1. Remove duplicate rows.
2. Split 80/20, keeping the fraud ratio the same in both parts.
3. Apply SMOTE to the training set only.
4. Train a Random Forest (100 trees, max depth 15). No feature scaling is needed.

## About the original notebook

The notebook applied SMOTE before splitting the data, which leaked information into the test set. Its near-perfect scores and charts are not reliable. `train.py` is the corrected version.

## Limitations

- The data covers only two days of transactions, and the split is random rather than by time.
- The features are anonymised, so predictions are hard to explain.
- This is a learning project, not a production fraud system.

## Author

Hammad Ahmed, [@Hammad-Ahmed-hk](https://github.com/Hammad-Ahmed-hk)
