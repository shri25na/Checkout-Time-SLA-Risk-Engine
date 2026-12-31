import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import FEATURE_COLS, haversine_km

st.set_page_config(page_title="Checkout-Time SLA Risk Engine", layout="centered")

REG_FEATURES = [c for c in FEATURE_COLS if c != "estimated_delivery_days"]


@st.cache_resource
def load_artifacts():
    clf = joblib.load("models/best_delivery_risk.joblib")
    p90_model = joblib.load("models/p90_transit_model.joblib")
    sellers = pd.read_csv("models/seller_lookup.csv").sort_values(
        "total_delivered", ascending=False
    )
    states = pd.read_csv("models/state_coords.csv").sort_values("state")
    return clf, p90_model, sellers, states


clf, p90_model, sellers_df, states_df = load_artifacts()
state_lookup = states_df.set_index("state")[["lat", "lng"]].to_dict("index")
global_prior_rate = (
    sellers_df["total_late"].sum() / max(sellers_df["total_delivered"].sum(), 1)
)

st.title("Checkout-Time SLA Risk Engine (Olist)")
st.markdown(
    "Estimate late-delivery risk **at checkout** and compare a promised delivery window "
    "against a quantile-regression (`p90`) SLA recommendation."
)

# Build human-readable seller options (top 150 active sellers + new/unseen option)
top_sellers = sellers_df.head(150).copy()
seller_labels = {
    "NEW_SELLER": "New / Unseen Seller (uses global prior)"
}
for _, row in top_sellers.iterrows():
    sid = row["primary_seller_id"]
    seller_labels[sid] = (
        f"{sid[:8]}... ({row['seller_state']}, {int(row['total_delivered'])} delivered orders)"
    )

state_list = states_df["state"].tolist()
categories = [
    "bed_bath_table", "health_beauty", "sports_leisure", "furniture_decor",
    "computers_accessories", "housewares", "watches_gifts", "telephony",
    "auto", "toys", "cool_stuff", "garden_tools", "electronics", "unknown",
]

col1, col2 = st.columns(2)
with col1:
    selected_seller = st.selectbox(
        "Seller Profile",
        options=list(seller_labels.keys()),
        format_func=lambda k: seller_labels[k],
    )
    if selected_seller == "NEW_SELLER":
        seller_state = st.selectbox("Seller State (for new seller)", state_list, index=state_list.index("SP") if "SP" in state_list else 0)
        s_coords = state_lookup.get(seller_state, {"lat": np.nan, "lng": np.nan})
        seller_lat, seller_lng = s_coords["lat"], s_coords["lng"]
        seller_is_new, seller_prior_orders = 1, 0
        seller_causal_late_rate = float(global_prior_rate)
    else:
        s_row = top_sellers.loc[top_sellers["primary_seller_id"] == selected_seller].iloc[0]
        seller_state = s_row["seller_state"]
        seller_lat, seller_lng = s_row["seller_lat"], s_row["seller_lng"]
        seller_is_new = 0
        seller_prior_orders = int(s_row["total_delivered"])
        seller_causal_late_rate = float(s_row["smoothed_late_rate"])

    customer_state = st.selectbox(
        "Customer State",
        state_list,
        index=state_list.index("BA") if "BA" in state_list else 0,
    )
    estimated_delivery_days = st.slider("Promised Delivery Window (days)", 3, 60, 20)

with col2:
    primary_category = st.selectbox("Product Category", categories, index=0)
    total_price = st.number_input("Order Price (BRL)", min_value=10.0, value=120.0, step=10.0)
    total_freight = st.number_input("Freight Cost (BRL)", min_value=0.0, value=25.0, step=5.0)
    total_weight_g = st.number_input("Total Weight (g)", min_value=50, value=800, step=50)
    item_count = st.number_input("Item Count", min_value=1, max_value=20, value=1)

with st.expander("Advanced Order Details"):
    total_volume_cm3 = st.number_input("Total Volume (cm³)", min_value=100.0, value=3000.0, step=250.0)
    primary_payment_type = st.selectbox("Payment Type", ["credit_card", "boleto", "voucher", "debit_card"])
    max_installments = st.slider("Payment Installments", 1, 24, 3)
    purchase_dayofweek = st.selectbox(
        "Day of Week (0=Mon, 6=Sun)", list(range(7)), index=2
    )
    purchase_hour = st.slider("Checkout Hour (24h)", 0, 23, 14)

# Compute distance automatically from seller coordinates & customer state centroid
c_coords = state_lookup.get(customer_state, {"lat": np.nan, "lng": np.nan})
if pd.notna(seller_lat) and pd.notna(seller_lng) and pd.notna(c_coords["lat"]) and pd.notna(c_coords["lng"]):
    dist_km = float(haversine_km(seller_lat, seller_lng, c_coords["lat"], c_coords["lng"]))
    coords_missing = 0
else:
    dist_km = np.nan
    coords_missing = 1

input_row = pd.DataFrame([{
    "customer_state": customer_state,
    "seller_state": seller_state,
    "primary_category": primary_category,
    "primary_payment_type": primary_payment_type,
    "distinct_sellers": 1,
    "item_count": item_count,
    "total_price": float(total_price),
    "total_freight": float(total_freight),
    "total_weight_g": float(total_weight_g),
    "total_volume_cm3": float(total_volume_cm3),
    "total_payment_value": float(total_price + total_freight),
    "max_installments": max_installments,
    "payment_count": 1,
    "haversine_km": dist_km,
    "is_interstate": int(customer_state != seller_state),
    "coords_missing": coords_missing,
    "estimated_delivery_days": float(estimated_delivery_days),
    "freight_ratio": float(total_freight) / (float(total_price) + 1e-5),
    "price_per_item": float(total_price) / item_count,
    "is_multi_seller": 0,
    "product_density": float(total_weight_g) / (float(total_volume_cm3) + 1.0),
    "purchase_dayofweek": purchase_dayofweek,
    "purchase_hour": purchase_hour,
    "is_weekend": int(purchase_dayofweek in [5, 6]),
    "seller_is_new": seller_is_new,
    "seller_prior_orders": seller_prior_orders,
    "seller_causal_late_rate": seller_causal_late_rate,
}])

# Info strip showing computed backend features
dist_label = f"{dist_km:,.0f} km" if coords_missing == 0 else "Unavailable (imputed)"
st.caption(
    f"Auto-computed: **{seller_state} → {customer_state}** ({dist_label}) | "
    f"Seller smoothed late rate: **{seller_causal_late_rate * 100:.1f}%** "
    f"({seller_prior_orders} delivered orders)"
)

if st.button("Evaluate Checkout Risk & SLA", type="primary"):
    risk_score = float(clf.predict_proba(input_row[FEATURE_COLS])[0, 1])
    rec_p90 = float(np.clip(p90_model.predict(input_row[REG_FEATURES])[0], 1.0, 120.0))
    sla_gap = rec_p90 - estimated_delivery_days

    m1, m2, m3 = st.columns(3)
    m1.metric("Relative Risk Score", f"{risk_score * 100:.1f}%")
    m2.metric("Suggested p90 SLA", f"{rec_p90:.1f} days")
    m3.metric("Buffer vs Promised", f"{sla_gap:+.1f} days")

    if sla_gap > 1.5:
        st.warning(
            f"Promised window ({estimated_delivery_days} days) is tighter than the model's "
            f"p90 transit estimate ({rec_p90:.1f} days). Consider adding ~{int(np.ceil(sla_gap))} day(s) of SLA buffer."
        )
    else:
        st.success(
            f"Promised window ({estimated_delivery_days} days) is comfortably aligned with the "
            f"model's p90 estimate ({rec_p90:.1f} days)."
        )

    st.caption(
        "The relative risk score comes from a class-weighted Logistic Regression model "
        "(used for ranking orders rather than as a calibrated probability). "
        "The p90 LightGBM regressor was trained on historical orders including surge months, "
        "so its estimate tends to be conservative during calmer periods."
    )
