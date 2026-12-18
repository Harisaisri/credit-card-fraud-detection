# 🛡️ Credit Card Fraud Detection System

## 📌 What This Project Is
This is an end-to-end machine learning web application that detects fraudulent credit card transactions in real time. Because real-world fraud is extremely rare (`0.17%` of transactions), the system uses a tuned **XGBoost** model with an optimized decision threshold (`0.9318`) to catch fraud while minimizing false alarms for legitimate customers.

For every transaction, it returns a risk decision (**APPROVE**, **REVIEW**, or **BLOCK**), explains **why** using **SHAP** charts, and lets users test single transactions, upload batch CSV files, and simulate financial risk costs through an interactive dashboard.

---

## ✨ Key Features
* **Leak-Free ML Pipeline:** Tuned XGBoost model trained on the Kaggle ULB dataset (`284,807` transactions) optimizing PR-AUC.
* **Smart Risk Tiers:** Automatically routes transactions into `APPROVE`, `REVIEW`, or `BLOCK` using a tuned `0.9318` threshold.
* **SHAP Explainability:** Displays the top 3 features driving each prediction with color-coded charts and plain-English summaries.
* **Real-Time & Batch API:** FastAPI backend with single (`/predict`) and vectorized batch CSV (`/predict_batch`) endpoints.
* **Interactive Dashboard:** Streamlit UI with sample transactions, CSV batch upload/export, and a live **Threshold & Business Cost Simulator**.

---

## 🛠️ Tech Stack
* **ML & Explainability:** Python, Scikit-Learn, XGBoost, Imbalanced-Learn, SHAP
* **Backend:** FastAPI, Pydantic, Uvicorn
* **Frontend:** Streamlit, Altair, Pandas
* **Testing & Deployment:** Pytest, Docker

---

## 📁 Project Structure
```text
├── api/
│   └── main.py          # FastAPI endpoints (/health, /predict, /predict_batch)
├── app/
│   └── dashboard.py     # Streamlit frontend dashboard
├── data/
│   └── raw/             # Place creditcard.csv here (ignored by Git)
├── models/              # Saved model pipeline, threshold, and SHAP plots
├── src/                 # Training and explainability scripts
├── tests/               # Pytest automated API tests
├── Dockerfile
└── requirements.txt
```

---

## 🚀 How to Run

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Harisaisri/credit-card-fraud-detection

cd "credit card fraud detection"
python -m venv venv
.\venv\Scripts\Activate.ps1   # On Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add the Dataset *(Optional — only needed for retraining)*
Download `creditcard.csv` from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/raw/creditcard.csv`.

### 3. Start the Backend & Frontend
Open **two terminals** with your virtual environment activated:

**Terminal 1 — Start FastAPI Backend:**
```bash
uvicorn api.main:app --reload
```
*Interactive API docs will be available at `http://127.0.0.1:8000/docs`.*

**Terminal 2 — Start Streamlit Dashboard:**
```bash
streamlit run app/dashboard.py
```
*The dashboard will open automatically at `http://localhost:8501`.*

### 4. Run Automated Tests
```bash
python -m pytest -v
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Checks API and model artifact status |
| `POST` | `/predict` | Scores one transaction and returns top 3 SHAP risk factors |
| `POST` | `/predict_batch` | Scores multiple transactions in a single vectorized request |


**Live Dashboard:** https://credit-card-fraud-detection-dsj3cddbx26odzn8moevjx.streamlit.app/  
**Live API Docs:** https://credit-card-fraud-detection-i5yb.onrender.com/docs
