import pandas as pd
import numpy as np
import joblib

from src.constraints import apply_constraints
from src.inference_features import build_inference_row

MODEL_PATH = "models/demand_model.pkl"

def recommend_price(df, price_range=0.3, steps=20):
    model = joblib.load(MODEL_PATH)
    results = []

    for product_id, group in df.groupby("product_id"):
        row = group.sort_values("date").iloc[-1].copy()
        base_price = row["price"]
        cost = row["cost"]

        prices = np.linspace(
            base_price * (1 - price_range),
            base_price * (1 + price_range),
            steps
        )

        best_price, best_revenue = base_price, -1

        for price in prices:
            if not apply_constraints(price, cost, base_price=base_price):
                continue

            row["price"] = price
            demand = model.predict(build_inference_row(row))[0]
            demand = min(demand, row["inventory"])

            revenue = price * demand
            if revenue > best_revenue:
                best_price, best_revenue = price, revenue

        results.append({
            "product_id": product_id,
            "current_price": round(base_price, 2),
            "recommended_price": round(best_price, 2),
            "expected_revenue": round(best_revenue, 2)
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    df = pd.read_csv("data/processed/pricing_features.csv")
    df["date"] = pd.to_datetime(df["date"])

    recs = recommend_price(df)
    recs.to_csv("data/processed/price_recommendations.csv", index=False)
    print(recs)
