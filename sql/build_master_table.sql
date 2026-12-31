-- Rebuild the master order-level table cleanly every time this script runs
DROP TABLE IF EXISTS master_orders;

CREATE TABLE master_orders AS
WITH
-- 1. Deduplicate geolocation to 1 coordinate pair per zip code prefix
geo_agg AS (
    SELECT
        geolocation_zip_code_prefix,
        AVG(geolocation_lat) AS lat,
        AVG(geolocation_lng) AS lng
    FROM olist_geolocation_dataset
    GROUP BY geolocation_zip_code_prefix
),

-- 2. Aggregate item, product, and category details to 1 row per order
items_agg AS (
    SELECT
        oi.order_id,
        COUNT(oi.order_item_id) AS item_count,
        COUNT(DISTINCT oi.seller_id) AS distinct_sellers,
        MIN(oi.seller_id) AS primary_seller_id,
        SUM(oi.price) AS total_price,
        SUM(oi.freight_value) AS total_freight,
        SUM(p.product_weight_g) AS total_weight_g,
        SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm) AS total_volume_cm3,
        MIN(COALESCE(t.product_category_name_english, p.product_category_name, 'unknown')) AS primary_category
    FROM olist_order_items_dataset oi
    LEFT JOIN olist_products_dataset p
        ON oi.product_id = p.product_id
    LEFT JOIN product_category_name_translation t
        ON p.product_category_name = t.product_category_name
    GROUP BY oi.order_id
),

-- 3. Aggregate split payments to 1 row per order
payments_agg AS (
    SELECT
        order_id,
        SUM(payment_value) AS total_payment_value,
        MAX(payment_installments) AS max_installments,
        COUNT(*) AS payment_count,
        MIN(payment_type) AS primary_payment_type
    FROM olist_order_payments_dataset
    GROUP BY order_id
),

-- 4. Aggregate duplicate reviews to 1 row per order
reviews_agg AS (
    SELECT
        order_id,
        ROUND(AVG(review_score), 2) AS avg_review_score,
        COUNT(review_id) AS review_count
    FROM olist_order_reviews_dataset
    GROUP BY order_id
)

-- Final order-level join
SELECT
    o.order_id,
    o.customer_id,
    c.customer_unique_id,
    o.order_status,

    -- Cast text timestamps into proper PostgreSQL TIMESTAMP types
    NULLIF(o.order_purchase_timestamp, '')::TIMESTAMP AS order_purchase_timestamp,
    NULLIF(o.order_approved_at, '')::TIMESTAMP AS order_approved_at,
    NULLIF(o.order_delivered_carrier_date, '')::TIMESTAMP AS order_delivered_carrier_date,
    NULLIF(o.order_delivered_customer_date, '')::TIMESTAMP AS order_delivered_customer_date,
    NULLIF(o.order_estimated_delivery_date, '')::TIMESTAMP AS order_estimated_delivery_date,

    -- Customer location
    c.customer_zip_code_prefix,
    c.customer_city,
    c.customer_state,
    cg.lat AS customer_lat,
    cg.lng AS customer_lng,

    -- Seller & item metrics
    ia.primary_seller_id,
    ia.distinct_sellers,
    s.seller_zip_code_prefix,
    s.seller_city,
    s.seller_state,
    sg.lat AS seller_lat,
    sg.lng AS seller_lng,
    ia.item_count,
    ia.total_price,
    ia.total_freight,
    ia.total_weight_g,
    ia.total_volume_cm3,
    ia.primary_category,

    -- Payment & review metrics
    pa.total_payment_value,
    pa.max_installments,
    pa.payment_count,
    pa.primary_payment_type,
    ra.avg_review_score,
    ra.review_count

FROM olist_orders_dataset o
LEFT JOIN olist_customers_dataset c
    ON o.customer_id = c.customer_id
LEFT JOIN geo_agg cg
    ON c.customer_zip_code_prefix = cg.geolocation_zip_code_prefix
LEFT JOIN items_agg ia
    ON o.order_id = ia.order_id
LEFT JOIN olist_sellers_dataset s
    ON ia.primary_seller_id = s.seller_id
LEFT JOIN geo_agg sg
    ON s.seller_zip_code_prefix = sg.geolocation_zip_code_prefix
LEFT JOIN payments_agg pa
    ON o.order_id = pa.order_id
LEFT JOIN reviews_agg ra
    ON o.order_id = ra.order_id;
