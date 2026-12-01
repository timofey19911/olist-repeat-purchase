from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import load_raw_tables

TRAIN_CUTOFFS = ["2017-11-01", "2018-02-01"]
TEST_CUTOFF = "2018-05-25"
HORIZON_DAYS = 90


def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_float_dtype(dtype):
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(dtype):
            df[col] = df[col].astype(np.int32)
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            if col not in ("customer_unique_id", "cutoff_date"):
                df[col] = df[col].astype("category")
    return df


def build_snapshot(
    tables: dict[str, pd.DataFrame],
    cutoff_str: str,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    cutoff = pd.Timestamp(cutoff_str)
    horizon_end = cutoff + pd.Timedelta(days=horizon_days)

    orders = tables["orders"].merge(
        tables["customers"][["customer_id", "customer_unique_id", "customer_state"]],
        on="customer_id",
        how="left",
    )

    hist_orders = orders[orders["order_purchase_timestamp"] < cutoff].copy()
    assert hist_orders["order_purchase_timestamp"].max() < cutoff, "Data leakage in history!"

    base_users = hist_orders.loc[
        ~hist_orders["order_status"].isin(["canceled", "unavailable"]),
        "customer_unique_id",
    ].unique()
    hist_orders = hist_orders[hist_orders["customer_unique_id"].isin(base_users)].copy()

    # Таргет: хотя бы 1 доставленный заказ в окне [cutoff, cutoff + horizon_days)
    future_buyers = set(
        orders.loc[
            (orders["order_status"] == "delivered")
            & (orders["order_purchase_timestamp"] >= cutoff)
            & (orders["order_purchase_timestamp"] < horizon_end),
            "customer_unique_id",
        ]
    )

    # 1. RFM и временная динамика
    hist_sorted = hist_orders.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    hist_sorted["days_since_order"] = (
        cutoff - hist_sorted["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    hist_sorted["order_gap_days"] = (
        hist_sorted.groupby("customer_unique_id")["order_purchase_timestamp"]
        .diff()
        .dt.total_seconds()
        / 86400.0
    )
    hist_sorted["in_last_30d"] = (hist_sorted["days_since_order"] <= 30).astype(np.int32)
    hist_sorted["in_last_90d"] = (hist_sorted["days_since_order"] <= 90).astype(np.int32)
    hist_sorted["is_canceled"] = hist_sorted["order_status"].isin(["canceled", "unavailable"]).astype(np.int32)

    # Point-in-time доставка: факт доставки известен только если доставлено до cutoff
    delivered_known = (
        hist_sorted["order_delivered_customer_date"].notna()
        & (hist_sorted["order_delivered_customer_date"] < cutoff)
    )
    hist_sorted["delivered_known"] = delivered_known.astype(np.int32)
    hist_sorted["delivery_days"] = np.where(
        delivered_known,
        (hist_sorted["order_delivered_customer_date"] - hist_sorted["order_purchase_timestamp"]).dt.total_seconds()
        / 86400.0,
        np.nan,
    )
    hist_sorted["delivery_delay_days"] = np.where(
        delivered_known,
        (hist_sorted["order_delivered_customer_date"] - hist_sorted["order_estimated_delivery_date"]).dt.total_seconds()
        / 86400.0,
        np.nan,
    )
    hist_sorted["is_late_known"] = np.where(
        delivered_known,
        (hist_sorted["order_delivered_customer_date"] > hist_sorted["order_estimated_delivery_date"]).astype(float),
        np.where(hist_sorted["order_estimated_delivery_date"] < cutoff, 1.0, np.nan),
    )

    user_orders = hist_sorted.groupby("customer_unique_id").agg(
        recency_days=("days_since_order", "min"),
        tenure_days=("days_since_order", "max"),
        frequency=("order_id", "nunique"),
        orders_last_30d=("in_last_30d", "sum"),
        orders_last_90d=("in_last_90d", "sum"),
        avg_gap_days=("order_gap_days", "mean"),
        canceled_orders=("is_canceled", "sum"),
        delivered_known_ratio=("delivered_known", "mean"),
        delivery_days_mean=("delivery_days", "mean"),
        delivery_delay_mean=("delivery_delay_days", "mean"),
        delivery_delay_max=("delivery_delay_days", "max"),
        late_delivery_ratio=("is_late_known", "mean"),
        customer_state=("customer_state", "last"),
        last_purchase_ts=("order_purchase_timestamp", "max"),
    )

    user_orders["last_order_dow"] = user_orders["last_purchase_ts"].dt.day_of_week
    user_orders["last_order_month"] = user_orders["last_purchase_ts"].dt.month
    user_orders["last_order_is_weekend"] = (user_orders["last_order_dow"] >= 5).astype(np.int32)
    user_orders["is_repeat_buyer_hist"] = (user_orders["frequency"] > 1).astype(np.int32)
    user_orders = user_orders.drop(columns=["last_purchase_ts"])

    # 2. Товары, корзина и география продавца
    products = tables["products"][
        ["product_id", "product_category_name", "product_photos_qty", "product_weight_g"]
    ].merge(tables["category_translation"], on="product_category_name", how="left")
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )

    items = (
        hist_orders[["order_id", "customer_unique_id", "customer_state"]]
        .merge(tables["order_items"], on="order_id", how="inner")
        .merge(products[["product_id", "category", "product_photos_qty", "product_weight_g"]], on="product_id", how="left")
        .merge(tables["sellers"][["seller_id", "seller_state"]], on="seller_id", how="left")
    )
    items["same_state"] = (items["customer_state"] == items["seller_state"]).astype(np.float32)

    order_totals = items.groupby(["customer_unique_id", "order_id"], as_index=False).agg(
        order_price=("price", "sum"),
        order_freight=("freight_value", "sum"),
        order_items_cnt=("order_item_id", "count"),
    )
    user_monetary = order_totals.groupby("customer_unique_id").agg(
        monetary_sum=("order_price", "sum"),
        monetary_mean=("order_price", "mean"),
        monetary_max=("order_price", "max"),
        freight_sum=("order_freight", "sum"),
        items_per_order_mean=("order_items_cnt", "mean"),
    )
    user_monetary["freight_ratio"] = user_monetary["freight_sum"] / (
        user_monetary["monetary_sum"] + user_monetary["freight_sum"] + 1e-5
    )

    user_items = items.groupby("customer_unique_id").agg(
        items_total=("order_item_id", "count"),
        n_unique_products=("product_id", "nunique"),
        n_unique_categories=("category", "nunique"),
        n_unique_sellers=("seller_id", "nunique"),
        same_state_ratio=("same_state", "mean"),
        avg_product_weight_g=("product_weight_g", "mean"),
        avg_photos_qty=("product_photos_qty", "mean"),
    )

    top_cat = (
        items.groupby(["customer_unique_id", "category"], as_index=False)
        .size()
        .sort_values(["customer_unique_id", "size"], ascending=[True, False])
        .drop_duplicates("customer_unique_id")
        .set_index("customer_unique_id")["category"]
        .rename("top_category")
    )

    # 3. Платежи и рассрочка
    payments = hist_orders[["order_id", "customer_unique_id"]].merge(
        tables["order_payments"], on="order_id", how="inner"
    )
    payments["is_credit_card"] = (payments["payment_type"] == "credit_card").astype(np.int32)
    payments["is_boleto"] = (payments["payment_type"] == "boleto").astype(np.int32)
    payments["is_voucher"] = (payments["payment_type"] == "voucher").astype(np.int32)

    user_payments = payments.groupby("customer_unique_id").agg(
        payment_value_sum=("payment_value", "sum"),
        installments_mean=("payment_installments", "mean"),
        installments_max=("payment_installments", "max"),
        used_credit_card=("is_credit_card", "max"),
        used_boleto=("is_boleto", "max"),
        used_voucher=("is_voucher", "max"),
        n_payment_types=("payment_type", "nunique"),
    )

    # 4. Отзывы (point-in-time: только отзывы, созданные до cutoff)
    reviews = hist_orders[["order_id", "customer_unique_id"]].merge(
        tables["order_reviews"], on="order_id", how="inner"
    )
    reviews = reviews[reviews["review_answer_timestamp"] < cutoff].copy()
    reviews["is_bad_review"] = (reviews["review_score"] <= 2).astype(np.int32)
    reviews["has_comment"] = reviews["review_comment_message"].notna().astype(np.int32)

    user_reviews = reviews.groupby("customer_unique_id").agg(
        review_score_mean=("review_score", "mean"),
        review_score_min=("review_score", "min"),
        bad_review_ratio=("is_bad_review", "mean"),
        has_review_comment=("has_comment", "max"),
        n_reviews=("review_score", "count"),
    )

    # Объединение всех блоков
    df = (
        user_orders
        .join(user_monetary, how="left")
        .join(user_items, how="left")
        .join(top_cat, how="left")
        .join(user_payments, how="left")
        .join(user_reviews, how="left")
        .reset_index()
    )

    df["top_category"] = df["top_category"].fillna("unknown")
    df["n_reviews"] = df["n_reviews"].fillna(0)
    df["cutoff_date"] = cutoff_str
    df["target"] = df["customer_unique_id"].isin(future_buyers).astype(np.int32)

    return reduce_memory_usage(df)


def build_train_test_datasets(
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tables is None:
        tables = load_raw_tables()

    train_parts = [build_snapshot(tables, c) for c in TRAIN_CUTOFFS]
    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = build_snapshot(tables, TEST_CUTOFF)

    # Приводим категориальные колонки к единому списку категорий после concat
    for col in ["customer_state", "top_category"]:
        train_df[col] = train_df[col].astype("category")
        test_df[col] = test_df[col].astype("category")

    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = build_train_test_datasets()
    print(f"Train shape: {train_df.shape} | Positives: {train_df['target'].sum()} ({train_df['target'].mean()*100:.2f}%)")
    print(f"Test  shape: {test_df.shape} | Positives: {test_df['target'].sum()} ({test_df['target'].mean()*100:.2f}%)")
    print(f"Train RAM:   {train_df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
    print(f"Всего фичей: {train_df.shape[1] - 3}")
    print("Топ-5 колонок с пропусками (доля):")
    print(train_df.isna().mean().sort_values(ascending=False).head(5).round(3).to_string())
