"""Step 2: point-in-time features and labels. Features only ever see rows dated before the cutoff."""
import numpy as np
import pandas as pd

HORIZON = pd.Timedelta(days=90)
ACTIVE_DAYS = 180
FEATURES = ["recency", "tenure", "orders", "spend", "spend_90", "orders_90", "avg_order",
            "cancel_value", "products", "is_single", "is_uk"]

def build_features(tx, cutoff):
    past = tx[tx.InvoiceDate < cutoff]  # cancellations made after the cutoff are dropped here too
    sales, cancels = past[~past.is_cancel], past[past.is_cancel]
    g = sales.groupby("CustomerID")
    f = pd.DataFrame({"recency": (cutoff - g.InvoiceDate.max()).dt.days,
                      "tenure": (cutoff - g.InvoiceDate.min()).dt.days,
                      "orders": g.Invoice.nunique(), "spend": g.Revenue.sum(),
                      "products": g.StockCode.nunique(),
                      "is_uk": g.Country.agg(lambda s: int((s == "United Kingdom").mean() > 0.5))})
    last90 = cutoff - HORIZON
    recent = sales[sales.InvoiceDate >= last90]
    f["orders_90"] = recent.groupby("CustomerID").Invoice.nunique()
    net_90 = past[past.InvoiceDate >= last90].groupby("CustomerID").Revenue.sum()
    f["spend_90"] = net_90.clip(lower=0)
    f["cancel_value"] = -cancels.groupby("CustomerID").Revenue.sum()
    f[["orders_90", "spend_90", "cancel_value"]] = f[["orders_90", "spend_90", "cancel_value"]].fillna(0)
    f["avg_order"] = f.spend / f.orders
    f["is_single"] = (f.orders == 1).astype(int)
    return f[f.recency <= ACTIVE_DAYS][FEATURES]

def build_labels(tx, cutoff, customers):
    """churned = 1 when there is no purchase in [cutoff, cutoff + 90 days)."""
    nxt = tx[(~tx.is_cancel) & (tx.InvoiceDate >= cutoff) & (tx.InvoiceDate < cutoff + HORIZON)]
    return pd.Series((~customers.isin(nxt.CustomerID)).astype(int), index=customers, name="churned")

def transform(X):
    """Log-scale skewed columns so wholesale buyers do not dominate the fit."""
    X = X.copy()
    for c in ["recency", "tenure", "orders", "spend", "spend_90", "orders_90", "avg_order", "cancel_value", "products"]:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X
