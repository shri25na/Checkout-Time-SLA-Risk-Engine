import numpy as np

FEATURE_COLS = [
    "customer_state", "seller_state", "primary_category", "primary_payment_type",
    "distinct_sellers", "item_count", "total_price", "total_freight",
    "total_weight_g", "total_volume_cm3", "total_payment_value",
    "max_installments", "payment_count", "haversine_km", "is_interstate",
    "coords_missing", "estimated_delivery_days", "freight_ratio",
    "price_per_item", "is_multi_seller", "product_density",
    "purchase_dayofweek", "purchase_hour", "is_weekend",
    "seller_is_new", "seller_prior_orders", "seller_causal_late_rate",
]

FORBIDDEN_COLS = {
    "order_id", "customer_id", "customer_unique_id", "order_status",
    "order_approved_at", "order_delivered_carrier_date",
    "order_delivered_customer_date", "order_estimated_delivery_date",
    "delay_days", "actual_transit_days", "avg_review_score", "review_count",
    "is_late", "seller_prior_late", "purchase_month", "is_q4_peak",
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometers (works on scalars, arrays, and Series)."""
    earth_radius_km = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * earth_radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
