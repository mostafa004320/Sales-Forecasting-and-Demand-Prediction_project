# 📈 Retail Sales Forecasting & Demand Prediction System (End-to-End MLOps)

## 🚀 Project Overview
This repository contains an end-to-end Machine Learning pipeline designed to forecast retail sales and predict product demand. Developed as a capstone project for the **Digital Egypt Pioneers Initiative (DEPI)**, the system processes a massive dataset of over **58 million records**, leveraging advanced feature engineering, tree-based models, and a complete MLOps deployment architecture.

## 🧠 Technical Highlights
* **Big Data Processing:** Implemented memory-efficient chunking techniques to perform Exploratory Data Analysis (EDA) and aggregations on 58M+ rows without memory overflow.
* **Advanced Feature Engineering:** Extracted time-series features (lags, rolling averages) and integrated external variables (e.g., SNAP days, seasonality trends).
* **Statistical Rigor:** Conducted the Augmented Dickey-Fuller (ADF) test and applied first-order differencing to ensure time-series stationarity.
* **Model Optimization:** Trained and fine-tuned an **XGBoost** regressor using `RandomizedSearchCV`, outperforming baseline models with robust $R^2$ and RMSE scores.
* **Production-Ready Deployment:** Bridged Data Science and Software Engineering by deploying the model via a **FastAPI** backend and an interactive **Streamlit** frontend.

## 🏗️ System Architecture (Milestones)
1. **Milestone 1 (Data Collection & EDA):** Memory-optimized data ingestion, missing value imputation, and visual trend analysis.
2. **Milestone 2 (Advanced Analysis):** Stationarity tests and complex feature engineering.
3. **Milestone 3 (Model Training):** Evaluation of multiple algorithms, hyperparameter tuning, and final XGBoost model serialization.
4. **Milestone 4 (MLOps & Deployment):** Development of RESTful API and a real-time interactive user dashboard.

## 💻 Tech Stack
* **Data Processing & EDA:** `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `Statsmodels`
* **Machine Learning:** `Scikit-Learn`, `XGBoost`
* **Backend API:** `FastAPI`, `Uvicorn`
* **Frontend UI:** `Streamlit`

## ⚙️ How to Run (1-Click Setup)
This project is designed for seamless execution. You do not need to manually start separate servers.

1. Clone this repository:
   ```bash
   git clone [https://github.com/beshomagdy2050/sales-forecasting-depi.git](https://github.com/beshomagdy2050/sales-forecasting-depi.git)