import numpy as np
import pandas as pd
from src.model_features import FEATURES

def build_inference_row(row: pd.Series) -> pd.DataFrame:
    row = row.copy()

    row["log_price"] = np.log1p(row["price"])
    row["price_vs_competitor"] = row["price"] / row["competitor_price"]
    row["price_gap"] = row["price"] - row["competitor_price"]
    row["price_gap_pct"] = row["price_gap"] / row["competitor_price"]

    X = (
        row[FEATURES]
        .to_frame()
        .T
        .apply(pd.to_numeric, errors="coerce")
    )

    return X
