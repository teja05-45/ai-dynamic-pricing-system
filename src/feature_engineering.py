import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["product_id", "date"])

    # ---------------- PRICE ----------------
    df["log_price"] = np.log1p(df["price"])
    df["price_vs_competitor"] = df["price"] / df["competitor_price"]
    df["price_gap"] = df["price"] - df["competitor_price"]
    df["price_gap_pct"] = df["price_gap"] / df["competitor_price"]

    df["discount_pct"] = np.where(
        df["is_promo"] == 1,
        (df["competitor_price"] - df["price"]) / df["competitor_price"],
        0
    )

    # ---------------- DEMAND ----------------
    df["units_per_1000_views"] = df["units_sold"] / (df["traffic"] / 1000)
    df["log_traffic"] = np.log1p(df["traffic"])

    df["units_lag_7"] = (
        df.groupby("product_id")["units_per_1000_views"].shift(7)
    )

    df["rolling_7d_mean"] = (
        df.groupby("product_id")["units_per_1000_views"]
        .transform(lambda x: x.rolling(7).mean())
    )

    # ---------------- INVENTORY ----------------
    df["inventory_ratio"] = (
        df["inventory"] /
        df.groupby("product_id")["inventory"].transform("max")
    )

    df["inventory_days_left"] = df["inventory"] / (df["units_sold"] + 1)

    df["inventory_bucket"] = pd.cut(
        df["inventory_ratio"],
        bins=[0, 0.3, 0.7, 1.0],
        labels=["low", "medium", "high"]
    )

    # ---------------- TIME ----------------
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

    # ---------------- ENCODE ----------------
    df = pd.get_dummies(df, columns=["inventory_bucket"], drop_first=True)

    df = df.dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/raw/sales_history.csv")
    df_fe = build_features(df)
    df_fe.to_csv("data/processed/pricing_features.csv", index=False)
    print("Feature engineering complete.")
