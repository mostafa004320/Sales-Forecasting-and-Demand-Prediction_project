import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

print(" Starting Fast Inference and Evaluation Pipeline...")

model_path = "models/xgboost_sales_forecaster.json"
if not os.path.exists(model_path):
    raise FileNotFoundError("Model not found! Run the training notebook first.")

print("Loading trained XGBoost model...")
model = xgb.XGBRegressor(enable_categorical=True)
model.load_model(model_path)

print("Loading processed test data...")
X_test = pd.read_parquet("models/X_test_processed.parquet")
y_test = pd.read_parquet("models/y_test_processed.parquet")['sales']

ftypes = model.get_booster().feature_types
expected_features = model.get_booster().feature_names

# إجبار الترتيب والأنواع
X_test = X_test.reindex(columns=expected_features, fill_value=0)
for i, col in enumerate(expected_features):
    if col in X_test.columns:
        if ftypes and ftypes[i] == 'c':
            X_test[col] = X_test[col].astype(str).astype('category')
        else:
            X_test[col] = pd.to_numeric(X_test[col], errors='coerce').fillna(0).astype('float32')

print("Running Predictions...")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- Final Evaluation ---")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R-squared: {r2:.4f}")

print("\nGenerating Residual Plot...")
residuals = y_test - y_pred

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_pred, y=residuals, alpha=0.3, color='blue')
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Residuals vs Predicted Values')
plt.xlabel('Predicted Sales')
plt.ylabel('Residuals')

plt.savefig('residual_plot.png', dpi=300, bbox_inches='tight')
print(" Residual plot saved successfully as 'residual_plot.png'")