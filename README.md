# 📉 Customer Churn Prediction using Machine Learning

A machine learning project that predicts whether a telecom customer is likely to **churn** (leave) or **stay**, with an interactive **Streamlit** web app for real-time predictions.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Methodology](#-methodology)
- [Results](#-results)
- [Screenshots](#-screenshots)
- [Installation & Usage](#-installation--usage)
- [Web App Inputs](#-web-app-inputs)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🔍 Overview

Customer churn is one of the biggest revenue risks for subscription businesses. This project trains a **Random Forest** classifier on the Telco Customer Churn dataset to identify customers who are likely to leave, so a business can take action early.

The trained model is served through a simple **Streamlit** interface where a user enters customer details and instantly sees the prediction.

---

## ✨ Features

- Data cleaning and preprocessing (nulls, duplicates, type fixes)
- Label encoding of categorical features and feature scaling
- Class imbalance handling with **SMOTE** and balanced class weights
- Two-model comparison: baseline (all features) vs. improved (selected features)
- Feature importance and correlation heatmap analysis
- Saved model, scaler and encoders using `pickle`
- Interactive **Streamlit** app for live predictions

---

## 🛠 Tech Stack

| Category        | Tools                                   |
| --------------- | --------------------------------------- |
| Language        | Python                                  |
| Data handling   | Pandas, NumPy                           |
| ML              | scikit-learn, imbalanced-learn (SMOTE)  |
| Visualization   | Matplotlib, Seaborn                     |
| Web app         | Streamlit                               |

---

## 📊 Dataset

- **File:** `data/customer_churn.csv`
- **Size:** 7,043 customers, 21 columns
- **Target:** `Churn` (Yes / No) — about 73% No, 27% Yes (imbalanced)
- **Feature groups:**
  - **Demographics:** gender, SeniorCitizen, Partner, Dependents
  - **Services:** PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
  - **Account:** tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges

---

## 📁 Project Structure

```
CUSTOMER-CHURN-PREDICTION-USING-MACHINE-LEARNING/
│
├── data/
│   └── customer_churn.csv      # Raw dataset
│
├── models/
│   ├── model.pkl               # Trained Random Forest model
│   ├── scaler.pkl              # Fitted StandardScaler
│   └── encoders.pkl            # Label encoders
│
├── screenshots/                # Charts and app previews used in this README
│
├── app.py                      # Streamlit web app
├── train_model.py              # Training & evaluation script
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Methodology

1. **Load data** from `data/customer_churn.csv`.
2. **Clean data**
   - Drop `customerID`
   - Convert `TotalCharges` to numeric and drop invalid rows
   - Remove duplicate records
3. **Encode** categorical columns with `LabelEncoder`.
4. **Scale** features with `StandardScaler`.
5. **Model 1 (baseline):** Random Forest on all features.
6. **Analyze** feature importance and the correlation heatmap.
7. **Model 2 (improved):**
   - Uses 7 key features: `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`, `OnlineSecurity`, `TechSupport`
   - Stratified 80/20 train-test split
   - **SMOTE** applied to the training set only
   - Random Forest (`n_estimators=200`, `max_depth=10`, `class_weight="balanced"`)
8. **Save** the final model, scaler and encoders to `models/`.

---

## 📈 Results

Final model (Model 2), evaluated on the held-out 20% test set (1,402 customers):

| Metric               | Score   |
| -------------------- | ------- |
| Accuracy             | ~73.3%  |
| Precision (Churn)    | ~0.50   |
| Recall (Churn)       | ~0.70   |
| F1-score (Churn)     | ~0.58   |

> Recall is prioritized because missing a customer who will churn is usually more costly than flagging one who would have stayed.

**Most influential features:** `MonthlyCharges`, `tenure` and `TotalCharges`.

---

## 🖼 Screenshots

### Model Analysis

**Feature Correlation Heatmap** — `tenure` and `TotalCharges` are strongly correlated (0.83), and `MonthlyCharges` and `TotalCharges` moderately (0.65).

![Feature Correlation Heatmap](screenshots/correlation-heatmap.jpg)

**Feature Importance** — Contribution of each feature to the final Random Forest model.

![Feature Importance](screenshots/feature-importance.jpg)

**Confusion Matrix** — Test-set predictions (0 = Stay, 1 = Churn): 770 true negatives, 261 false positives, 113 false negatives, 258 true positives.

![Confusion Matrix](screenshots/confusion-matrix.jpg)

### Streamlit Web App

| Predicted: Churn | Predicted: Stay |
| :---: | :---: |
| ![Churn prediction](screenshots/app-churn-prediction.jpg) | ![Stay prediction](screenshots/app-stay-prediction.jpg) |
| New customer (1 month tenure), high monthly charges, month-to-month contract | Long-term customer (70 months tenure), moderate monthly charges |

---

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/muqtadirkhxn/CUSTOMER-CHURN-PREDICTION-USING-MACHINE-LEARNING.git
cd CUSTOMER-CHURN-PREDICTION-USING-MACHINE-LEARNING
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Retrain the model

```bash
python train_model.py
```

This prints evaluation metrics, shows the plots, and saves fresh files into `models/`.

### 5. Run the web app

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🖥 Web App Inputs

| Input            | Type            | Options / Range                                              |
| ---------------- | --------------- | ------------------------------------------------------------ |
| Tenure           | Number          | 0 – 72 months                                                |
| Monthly Charges  | Number          | 0 – 200                                                      |
| Total Charges    | Number          | 0 – 10,000                                                   |
| Contract         | Dropdown        | Month-to-month, One year, Two year                           |
| Payment Method   | Dropdown        | Electronic check, Mailed check, Bank transfer, Credit card   |
| Online Security  | Dropdown        | Yes, No, No internet service                                 |
| Tech Support     | Dropdown        | Yes, No, No internet service                                 |

**Output:** 🔴 *Likely to CHURN* or 🟢 *Likely to STAY*

---

## 🔮 Future Improvements

- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV
- Compare with XGBoost, LightGBM and Logistic Regression
- Use `encoders.pkl` inside `app.py` so app and training encodings always match
- Show churn probability and SHAP-based explanations in the app
- Deploy on Streamlit Community Cloud

---

## 👤 Author

**Muqtadir Khan**
Full Stack Developer (MERN / Next.js)

- GitHub: [@muqtadirkhxn](https://github.com/muqtadirkhxn)
- Email: muqtadirkhxn@gmail.com

---

⭐ If you found this project useful, consider giving it a star!
