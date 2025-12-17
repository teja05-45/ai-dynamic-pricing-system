import numpy as np
import pandas as pd

np.random.seed(42)

def generate_data(n_days=365, n_products=5):
    data = []
    
    for product_id in range(1, n_products + 1):
        base_price = np.random.uniform(10, 100)
        elasticity = np.random.uniform(0.8, 2.0)
        base_demand = np.random.uniform(50, 200)

        for day in range(n_days):
            price = base_price * np.random.uniform(0.8, 1.2)
            traffic = np.random.randint(500, 3000)
            promo = np.random.choice([0, 1], p=[0.8, 0.2])
            competitor_price = price * np.random.uniform(0.9, 1.1)

            demand = (
                base_demand *
                (price / base_price) ** (-elasticity) *
                (1.3 if promo else 1.0) *
                (traffic / 1000)
            )

            units_sold = max(0, int(demand + np.random.normal(0, 5)))

            data.append({
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=day),
                "product_id": product_id,
                "price": round(price, 2),
                "units_sold": units_sold,
                "traffic": traffic,
                "is_promo": promo,
                "competitor_price": round(competitor_price, 2),
                "cost": round(base_price * 0.4, 2),
                "inventory": np.random.randint(50, 500),
                "rating": round(np.random.uniform(3.5, 5.0), 1)
            })

    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("data/raw/sales_history.csv", index=False)
