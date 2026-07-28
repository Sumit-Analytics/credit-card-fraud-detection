# Credit Card Fraud Detection

End-to-end fraud detection project on the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): EDA, imbalance handling (SMOTE / undersampling), model training (Logistic Regression, Random Forest, XGBoost), hyperparameter tuning, and a deployable FastAPI scoring service.

## Contents

```
notebook/
  credit_card_fraud_detection.ipynb   # EDA, modeling, tuning, evaluation, business impact summary
api/
  train_model.py                      # Trains and saves the production model artifact
  app.py                              # FastAPI service exposing /predict and /predict/batch
  test_client.py                      # Quick script to exercise the running API
  requirements.txt
  README.md                           # API-specific setup/usage instructions
```

## Results summary

| Model                          | Precision | Recall | PR-AUC | ROC-AUC |
|---------------------------------|-----------|--------|--------|---------|
| Logistic Regression (SMOTE)     | see notebook | | | |
| Random Forest (tuned)           | see notebook | | | |
| XGBoost (tuned)                 | see notebook | | | |

Full metrics, plots, and the business-impact translation (estimated $ saved vs. cost of false positives/negatives) are in the notebook.

The `api/` service's production model (XGBoost, trained via `train_model.py`) achieved **ROC-AUC 0.978 / PR-AUC 0.88** on held-out data. At the default serving threshold (calibrated for ~90% recall), precision is ~0.17 — i.e. roughly 5 of every 6 flagged transactions are false alarms at that operating point. That's the real precision/recall tradeoff of this dataset, not a bug — see `api/README.md` for how to adjust the threshold for a different tradeoff.

## Quickstart

**Explore the analysis:**
```bash
jupyter notebook notebook/credit_card_fraud_detection.ipynb
```
(Place `creditcard.csv` from the Kaggle dataset in the same folder as the notebook first — it's not committed to this repo due to size/license.)

**Run the API:**
```bash
cd api
pip install -r requirements.txt
python train_model.py --data /path/to/creditcard.csv
uvicorn app:app --reload --port 8000
```
See `api/README.md` for full endpoint documentation and example requests.

## Data

This repo does not include `creditcard.csv`. Download it from Kaggle and place it wherever the scripts above expect it — it's excluded via `.gitignore` since it's ~150MB and subject to the dataset's own license/terms on Kaggle.

## License

MIT — see `LICENSE`.
