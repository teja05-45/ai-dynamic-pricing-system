📌 AI-Driven Dynamic Pricing & Revenue Optimization System — End-to-End Machine Learning Project

A production-style end-to-end Machine Learning system that recommends optimal product prices by learning price–demand relationships and maximizing expected revenue under real business constraints.

Designed to demonstrate **real-world ML engineering skills**, including:

- Demand modeling
- Price elasticity estimation
- Revenue optimization
- Business constraints & governance
- Human-in-the-loop approval workflow
- Role-based access (Viewer / Approver)
- Executive-grade Streamlit dashboard

---

## 🚀 Live Demo

👉 Streamlit App  :


---

## 📁 Project Structure

```
dynamic-pricing-system/
│
├── src/
│ ├── init.py
│ ├── feature_engineering.py # Feature creation & transformations
│ ├── train_model.py # Demand model training (XGBoost)
│ ├── elasticity.py # Price elasticity estimation
│ ├── optimizer.py # Revenue optimization logic
│ ├── inference_features.py # Training–serving feature consistency
│ ├── model_features.py # Single source of truth for features
│ └── constraints.py # Business constraints (margin, discount)
│
├── dashboard/
│ └── app.py # Streamlit UI (RBAC + approval workflow)
│
├── data/
│ ├── raw/ # Raw simulated data
│ └── processed/ # Feature-engineered dataset
│
├── models/
│ └── demand_model.pkl # Trained demand prediction model
│
├── requirements.txt
├── README.md
└── .gitignore
```



## 🧠 Key Features

### ✔ End-to-End Pricing System
- Models the **price–demand relationship**
- Predicts demand using XGBoost
- Estimates **price elasticity**
- Simulates multiple price points
- Selects price that maximizes revenue

### ✔ Business Constraints
- Minimum profit margin enforcement
- Maximum discount limits
- Inventory-aware demand capping
- Prevents unrealistic price recommendations

### ✔ Human-in-the-Loop Workflow
- **Viewer** submits pricing requests
- **Approver** reviews and accepts/rejects
- Approval queue & audit log
- CSV export for governance and compliance

### ✔ Streamlit Dashboard
- Executive-friendly UI
- Single-product price simulation
- Batch pricing recommendations
- Revenue curve visualization
- Elasticity insights
- Role-based access control

### ✔ Production-Style ML Engineering
- Time-aware train/test split
- Business-focused evaluation (MAPE)
- Training–serving feature consistency
- Modular, maintainable codebase

---

## 🧪 Machine Learning Approach

### Demand Modeling
- Algorithm: **XGBoost Regressor**
- Target: Normalized demand (units per 1,000 views)
- Features:
  - Price positioning vs competitors
  - Demand history (lags & rolling averages)
  - Inventory pressure
  - Traffic signals
  - Time features

### Elasticity Estimation
- Simulated ± price changes
- Measures sensitivity of demand to price
- Used for pricing insights & governance

### Revenue Optimization
- Simulates candidate prices
- Predicts demand per price
- Applies constraints
- Selects price with maximum expected revenue

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/teja05-45/ai-dynamic-pricing-system.git
cd ai-dynamic-pricing-system
```
Create a virtual environment:

python -m venv venv


Activate it:

Windows

venv\Scripts\activate


macOS / Linux

source venv/bin/activate


Install dependencies:

pip install -r requirements.txt

🧪 Run the ML Pipeline
```
python -m src.feature_engineering
python -m src.train_model
python -m src.elasticity
python -m src.optimizer
```



This will generate:

Feature-engineered dataset

Trained demand model

Elasticity estimates

Price recommendations

🌐 Run Streamlit App
streamlit run dashboard/app.py

App Tabs
| Tab              | Description                           |
| ---------------- | ------------------------------------- |
| Overview         | Business KPIs & system summary        |
| Single Product   | Price simulation & request submission |
| Batch Pricing    | Multi-product recommendations + CSV   |
| Approval Queue   | Approver review & decisions           |
| Elasticity       | Price sensitivity visualization       |
| Model & Features | Transparency & explainability         |


🧭 Future Enhancements

Persist approvals to database (PostgreSQL / SQLite)

Email / Slack notifications for approvers

SLA-based approval tracking

FastAPI pricing microservice

Multi-armed bandits / A/B testing

Real authentication (JWT / OAuth)

👨‍💻 Author

Teja
Machine Learning & Data Science Enthusiast

GitHub: https://github.com/teja05-45

LinkedIn: https://www.linkedin.com/in/teja-matta-602b3531a

