# CustomerIQ — Customer Churn Intelligence Platform

An open-source, end-to-end telecom churn prediction starter project. It includes:
- Reproducible model training and evaluation
- Logistic Regression and Random Forest baselines (optional XGBoost)
- A preprocessing pipeline saved with the trained model
- Streamlit dashboard for CSV uploads and customer-level predictions
- Risk segmentation, simple retention suggestions, and CSV export
- Basic tests and a Google Colab training notebook

> **Important:** This is an educational/portfolio project, not a production decision system. Predictions are estimates, not facts or causal explanations. Validate on representative, consented data before business use. Do not upload personal or confidential customer data to a public demo.

## 1. Quick start (local machine)

```bash
git clone https://github.com/YOUR_USERNAME/CustomerIQ.git
cd CustomerIQ
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

The training script downloads the public IBM Telco sample dataset if it is not already present in `data/raw/`.

## 2. Google Colab

1. Upload/clone this repository in Colab.
2. Run `!pip install -r requirements.txt`.
3. Run `!python train.py`.
4. Run `!streamlit run app.py &` for a temporary demo tunnel if you configure one, or download the model artifact and run the app locally.
5. Colab runtimes are temporary; files stored only in the runtime can disappear after disconnecting.

A notebook is included at `notebooks/CustomerIQ_Colab_Training.ipynb`.

## 3. Expected input CSV for the dashboard

The upload should contain the same predictor columns used by the training dataset, for example:

`gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges`

- `customerID` is optional and used only as a display identifier.
- `Churn` is optional in uploaded data and is ignored during inference.
- The dashboard validates required predictor columns and reports missing ones.
- `TotalCharges` is converted safely; blank values are treated as missing and imputed by the fitted pipeline.

## 4. Model evaluation

The training script reports:
- ROC-AUC
- Accuracy
- Precision
- Recall
- F1
- Confusion matrix

ROC-AUC is useful for ranking customers across thresholds. Recall and precision should be considered alongside it. The default 0.50 threshold is only a starting point; business teams should choose a threshold based on retention capacity and the relative cost of false positives/false negatives.

## 5. Project structure

```text
CustomerIQ/
├── app.py
├── train.py
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── modeling.py
│   └── recommendations.py
├── tests/
│   └── test_data.py
├── notebooks/
│   └── CustomerIQ_Colab_Training.ipynb
├── data/raw/
├── artifacts/
└── reports/
```

## 6. Dataset and limitations

The default training source is the commonly used IBM Telco Customer Churn sample dataset mirrored publicly on GitHub:
https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv

It is a fictional/sample dataset. The model is trained for this telecom schema and must not be assumed to generalize to banking, insurance, SaaS, or another telecom provider without appropriate data, validation, and retraining.

## 7. Privacy and deployment

- Do not commit customer-level personal data, uploaded CSVs, secrets, or private business data.
- Keep `artifacts/*.joblib` out of Git if the artifact is large or contains sensitive training information; use a release or model registry where appropriate.
- For a public hosted demo, use sample data only and clearly disclose that uploaded data is processed by the app host.
- Add authentication, rate limits, monitoring, access controls, audit logging, and a formal privacy/security review before production use.

## License

MIT — see `LICENSE`.
