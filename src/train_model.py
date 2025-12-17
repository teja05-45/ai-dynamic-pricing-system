import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_percentage_error

from src.model_features import FEATURES

TARGET = "units_per_1000_views"
MODEL_PATH = "models/demand_model.pkl"

def train():
    df = pd.read_csv("data/processed/pricing_features.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    split_date = df["date"].quantile(0.8)
    train_df = df[df["date"] <= split_date]
    test_df = df[df["date"] > split_date]

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mape = mean_absolute_percentage_error(y_test, preds)

    print("=" * 50)
    print(f"MAPE (Demand Prediction): {mape:.3f}")
    print("=" * 50)

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train()
