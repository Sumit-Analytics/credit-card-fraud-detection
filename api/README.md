# Credit Card Fraud Detection API

A FastAPI service that scores a credit card transaction's fraud probability using a trained XGBoost model.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the model

Place `creditcard.csv` (from the [Kaggle dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)) in this directory, then run:

```bash
python train_model.py --data creditcard.csv --out model_artifact.joblib
```

This trains an XGBoost pipeline (scaling + model bundled together), picks a serving threshold calibrated for ~90% recall on held-out data, and saves everything needed for inference into `model_artifact.joblib`. Held-out precision/recall/ROC-AUC/PR-AUC are printed to the console and also saved to `model_metadata.json`.

## 3. Run the API

```bash
uvicorn app:app --reload --port 8000
```

Interactive docs: http://127.0.0.1:8000/docs

## 4. Score a transaction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 406.0, "V1": -2.3122, "V2": 1.9519, "V3": -1.6098, "V4": 3.9979,
    "V5": -0.5222, "V6": -1.4265, "V7": -2.5373, "V8": 1.3916, "V9": -2.7700,
    "V10": -2.7722, "V11": 3.2020, "V12": -2.8999, "V13": -0.5952, "V14": -4.2892,
    "V15": 0.3897, "V16": -1.1407, "V17": -2.8300, "V18": -0.0168, "V19": 0.4169,
    "V20": 0.1269, "V21": 0.5178, "V22": -0.0350, "V23": -0.4652, "V24": 0.3202,
    "V25": 0.0445, "V26": 0.1780, "V27": 0.2611, "V28": -0.1433, "Amount": 0.0
  }'
```

Response:

```json
{
  "fraud_probability": 0.97,
  "is_fraud": true,
  "threshold_used": 0.31
}
```

Or use the included test script (requires the API to be running):

```bash
python test_client.py
```

## Endpoints

| Method | Path              | Description                                   |
|--------|-------------------|------------------------------------------------|
| GET    | `/health`         | Model load status + saved test-set metrics     |
| POST   | `/predict`         | Score a single transaction                     |
| POST   | `/predict/batch`   | Score a list of transactions                   |
| GET    | `/docs`            | Interactive Swagger UI                         |

`/predict` and `/predict/batch` accept an optional `?threshold=0.5` query param to override the default decision threshold at request time (e.g. lower it to trade precision for recall).

## Notes

- **V1–V28** are the PCA-transformed features from the original dataset. In a real production system, these would be replaced with your own engineered features (or you'd retrain directly on raw transaction fields).
- The default threshold isn't 0.5 — it's chosen at training time to target ~90% recall (see `--target-recall` in `train_model.py`), since in fraud detection missing a fraud (false negative) is usually far costlier than a false alarm. Adjust `--target-recall` or override per-request via the `threshold` query param to match your own cost tradeoff.
- This is a reference implementation for local/dev use. For production, add: authentication, request logging, input validation against realistic ranges, model versioning, monitoring for prediction drift, and rate limiting.
