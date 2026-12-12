# CodeAlpha_CreditScoringModel

Machine Learning Internship @ [CodeAlpha](https://www.codealpha.tech) — **Task 1: Credit Scoring Model**

Predicts an individual's creditworthiness from past financial data using classification models.

## Features
- Feature engineering: debt-to-income, loan-to-income, debt per card, late-payment rate, log income
- Preprocessing pipeline: median/mode imputation, scaling, one-hot encoding
- Models compared: Logistic Regression, Decision Tree, Random Forest
- Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Outputs: best model saved, ROC curve, confusion matrix, comparison table
- Scoring function: probability, 300-850 credit score, APPROVE/REJECT decision
- Automated tests with pytest

## Project Structure
```
├── main.py                 # run everything
├── requirements.txt
├── src/
│   ├── data_generator.py   # synthetic dataset
│   ├── features.py         # feature engineering + preprocessing
│   ├── train.py            # training + evaluation
│   └── predict.py          # scoring new applicants
├── tests/test_pipeline.py
├── data/credit_data.csv
├── models/credit_model.joblib
└── reports/                # metrics, ROC curves, confusion matrix
```

## Setup & Run
```bash
git clone https://github.com/hamza-ml75/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel
pip install -r requirements.txt
python main.py                      # synthetic data
python main.py --data my_data.csv   # your own CSV (binary column: creditworthy)
python -m pytest -v                 # run tests
```

## Results (synthetic data, 5000 samples, 20% test split)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.733 | 0.645 | 0.737 | 0.688 | **0.827** |
| Decision Tree | 0.697 | 0.603 | 0.704 | 0.650 | 0.777 |
| Random Forest | 0.732 | 0.651 | 0.707 | 0.678 | 0.808 |

Best model by ROC-AUC: **Logistic Regression**.

## Note on Data
The dataset is synthetic (generated in `src/data_generator.py`) with realistic features: income, debts, payment history, utilization, etc. The pipeline works with any real credit dataset (e.g. German Credit, Give Me Some Credit) via `--data`.

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib, Pytest
