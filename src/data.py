from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

ORDER_DATE_COLS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

REVIEW_DATE_COLS = [
    "review_creation_date",
    "review_answer_timestamp",
]


def load_raw_tables(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    missing = [fname for fname in FILES.values() if not (data_dir / fname).exists()]
    if missing:
        raise FileNotFoundError(
            f"Не найдены CSV в {data_dir}:\n  - " + "\n  - ".join(missing)
        )

    tables = {}
    for name, fname in FILES.items():
        path = data_dir / fname
        if name == "orders":
            tables[name] = pd.read_csv(path, parse_dates=ORDER_DATE_COLS)
        elif name == "order_reviews":
            tables[name] = pd.read_csv(path, parse_dates=REVIEW_DATE_COLS)
        else:
            tables[name] = pd.read_csv(path)
    return tables
