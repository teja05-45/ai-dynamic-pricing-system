# =========================================================
# AI Dynamic Pricing System — Enterprise Approval Workflow
# =========================================================

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from src.inference_features import build_inference_row

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="AI Dynamic Pricing System",
    page_icon="💰",
    layout="wide"
)

PRIMARY = "#1f4fd8"
SUCCESS = "#16a34a"
WARNING = "#d97706"
INFO = "#2563eb"
DANGER = "#dc2626"

# =========================================================
# SESSION STATE
# =========================================================
if "role" not in st.session_state:
    st.session_state["role"] = None

if "pricing_requests" not in st.session_state:
    st.session_state["pricing_requests"] = []

if "approval_log" not in st.session_state:
    st.session_state["approval_log"] = []

# =========================================================
# 🔐 LOGIN / ROLE SELECTION
# =========================================================
with st.sidebar:
    st.markdown("## 🔐 Access Control")

    if st.session_state["role"] is None:
        role = st.selectbox("Select Role", ["Viewer", "Approver"])
        if st.button("Login"):
            st.session_state["role"] = role
            st.rerun()
    else:
        st.success(f"Logged in as **{st.session_state['role']}**")
        if st.button("Logout"):
            st.session_state["role"] = None
            st.rerun()

if st.session_state["role"] is None:
    st.warning("Please log in to access the system.")
    st.stop()

ROLE = st.session_state["role"]

# =========================================================
# LOADERS
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/pricing_features.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data
def load_elasticity():
    return pd.read_csv("data/processed/price_elasticity.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/demand_model.pkl")

df = load_data()
elasticity_df = load_elasticity()
model = load_model()

# =========================================================
# HEADER
# =========================================================
badge_color = SUCCESS if ROLE == "Approver" else INFO

st.markdown(
    f"""
    <h1 style="color:{PRIMARY};">AI-Driven Dynamic Pricing System</h1>
    <p>
    ML-powered pricing engine with <b>human-in-the-loop governance</b>.
    </p>
    <span style="background:{badge_color};color:white;
          padding:6px 12px;border-radius:16px;font-weight:bold;">
        Role: {ROLE}
    </span>
    """,
    unsafe_allow_html=True
)

st.divider()

# =========================================================
# TABS
# =========================================================
tabs = st.tabs([
    "📊 Overview",
    "🔧 Single Product",
    "📦 Batch Pricing",
    "🧾 Approval Queue",
    "📉 Elasticity",
    "⚙️ Model & Features"
])

# =========================================================
# 📊 OVERVIEW
# =========================================================
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Products", df["product_id"].nunique())
    c2.metric("Avg Price", f"₹{df.groupby('product_id').last()['price'].mean():.2f}")
    c3.metric("Avg Elasticity", f"{elasticity_df['elasticity'].mean():.2f}")

    st.markdown("""
    **Workflow**
    - Viewer analyzes & proposes price changes
    - Approver reviews & approves/rejects
    - All decisions are logged for audit
    """)

# =========================================================
# 🔧 SINGLE PRODUCT (VIEWER ACTION)
# =========================================================
with tabs[1]:
    product_id = st.selectbox("Select Product", sorted(df["product_id"].unique()))

    row = df[df["product_id"] == product_id].sort_values("date").iloc[-1].copy()

    base_price = float(row["price"])
    inventory = int(row["inventory"])

    price = st.slider(
        "Simulated Price",
        min_value=float(base_price * 0.7),
        max_value=float(base_price * 1.3),
        value=float(base_price),
        step=0.5
    )

    row["price"] = price
    demand = model.predict(build_inference_row(row))[0]
    demand = min(demand, inventory)
    revenue = price * demand

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Current Price", f"₹{base_price:.2f}")
    k2.metric("Proposed Price", f"₹{price:.2f}", delta=f"{price-base_price:.2f}")
    k3.metric("Predicted Demand", f"{int(demand)}")
    k4.metric("Expected Revenue", f"₹{int(revenue):,}")

    delta_pct = (price - base_price) / base_price
    if delta_pct > 0.03:
        signal, color = "INCREASE PRICE", SUCCESS
    elif delta_pct < -0.03:
        signal, color = "DECREASE PRICE", WARNING
    else:
        signal, color = "HOLD PRICE", INFO

    st.markdown(
        f"<div style='background:{color};color:white;padding:10px;"
        f"border-radius:6px;width:220px;text-align:center;font-weight:bold;'>"
        f"{signal}</div>",
        unsafe_allow_html=True
    )

    st.divider()
    st.subheader("📤 Send Pricing Request")

    reason = st.text_input(
        "Request Reason (optional)",
        placeholder="e.g. competitor pricing, inventory pressure"
    )

    if ROLE == "Viewer":
        if st.button("Send to Approver"):
            st.session_state["pricing_requests"].append({
                "Product ID": product_id,
                "Current Price": base_price,
                "Proposed Price": price,
                "Expected Revenue": int(revenue),
                "Signal": signal,
                "Reason": reason,
                "Status": "PENDING"
            })
            st.success("Pricing request sent for approval.")
    else:
        st.info("Approvers do not submit requests.")

# =========================================================
# 🧾 APPROVAL QUEUE (APPROVER ACTION)
# =========================================================
with tabs[3]:
    st.subheader("Pricing Approval Queue")

    if ROLE != "Approver":
        st.info("Only approvers can view and act on requests.")
    else:
        pending = [r for r in st.session_state["pricing_requests"] if r["Status"] == "PENDING"]

        if not pending:
            st.success("No pending pricing requests.")
        else:
            for i, req in enumerate(pending):
                st.markdown(f"""
                **Product:** {req['Product ID']}  
                **Current Price:** ₹{req['Current Price']}  
                **Proposed Price:** ₹{req['Proposed Price']}  
                **Expected Revenue:** ₹{req['Expected Revenue']}  
                **Signal:** {req['Signal']}  
                **Reason:** {req['Reason']}
                """)

                c1, c2 = st.columns(2)
                with c1:
                    if st.button("✅ Approve", key=f"approve_{i}"):
                        req["Status"] = "APPROVED"
                        st.session_state["approval_log"].append({**req, "Decision": "APPROVED"})
                        st.rerun()
                with c2:
                    if st.button("❌ Reject", key=f"reject_{i}"):
                        req["Status"] = "REJECTED"
                        st.session_state["approval_log"].append({**req, "Decision": "REJECTED"})
                        st.rerun()

                st.divider()

# =========================================================
# 📦 BATCH PRICING
# =========================================================
with tabs[2]:
    st.subheader("Batch Pricing Recommendations")

    rows = []
    for pid, g in df.groupby("product_id"):
        r = g.sort_values("date").iloc[-1].copy()
        base_price = r["price"]
        inventory = r["inventory"]

        prices = np.linspace(base_price * 0.8, base_price * 1.2, 20)
        best_p, best_rev = base_price, 0

        for p in prices:
            r["price"] = p
            d = model.predict(build_inference_row(r))[0]
            d = min(d, inventory)
            rev = p * d
            if rev > best_rev:
                best_p, best_rev = p, rev

        rows.append({
            "Product ID": pid,
            "Current Price": round(base_price, 2),
            "Recommended Price": round(best_p, 2),
            "Revenue Lift %": round(((best_rev / (base_price * max(d,1))) - 1) * 100, 1)
        })

    batch_df = pd.DataFrame(rows)
    st.dataframe(batch_df, use_container_width=True)

    st.download_button(
        "⬇️ Download CSV",
        data=batch_df.to_csv(index=False),
        file_name="batch_price_recommendations.csv"
    )

# =========================================================
# 📉 ELASTICITY
# =========================================================
with tabs[4]:
    st.bar_chart(elasticity_df.set_index("product_id"))

# =========================================================
# ⚙️ MODEL FEATURES
# =========================================================
with tabs[5]:
    st.code("""
Price: log_price, price_vs_competitor, price_gap, price_gap_pct
Demand: units_lag_7, rolling_7d_mean, log_traffic
Inventory: inventory_ratio, inventory_days_left
Time: is_weekend
""")

# =========================================================
# 📋 APPROVAL LOG
# =========================================================
st.divider()
st.subheader("📋 Approval History")

if ROLE == "Approver" and st.session_state["approval_log"]:
    log_df = pd.DataFrame(st.session_state["approval_log"])
    st.dataframe(log_df, use_container_width=True)

    st.download_button(
        "⬇️ Download Approval Log",
        data=log_df.to_csv(index=False),
        file_name="approval_audit_log.csv"
    )

st.caption(
    "⚠️ ML recommendations are advisory. All price changes require approver validation."
)
