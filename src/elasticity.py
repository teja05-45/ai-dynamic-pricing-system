import pandas as pd
import joblib
from src.inference_features import build_inference_row

MODEL_PATH = "models/demand_model.pkl"

def estimate_elasticity(df, price_change=0.05):
    model = joblib.load(MODEL_PATH)
    results = []

    for product_id, group in df.groupby("product_id"):
        row = group.sort_values("date").iloc[-1].copy()
        base_price = row["price"]

        base_demand = model.predict(build_inference_row(row))[0]

        row_up = row.copy()
        row_up["price"] = base_price * (1 + price_change)
        demand_up = model.predict(build_inference_row(row_up))[0]

        row_down = row.copy()
        row_down["price"] = base_price * (1 - price_change)
        demand_down = model.predict(build_inference_row(row_down))[0]

        elasticity = ((demand_up - demand_down) / base_demand) / (2 * price_change)

        results.append({
            "product_id": product_id,
            "elasticity": round(elasticity, 3)
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    df = pd.read_csv("data/processed/pricing_features.csv")
    df["date"] = pd.to_datetime(df["date"])

    elasticities = estimate_elasticity(df)
    elasticities.to_csv("data/processed/price_elasticity.csv", index=False)
    print(elasticities)
