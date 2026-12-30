"""Step 1: raw Excel -> clean transactions, customer table, reconciled quality report."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, REP = ROOT / "data/raw/online_retail_II.xlsx", ROOT / "data/processed", ROOT / "reports"

def load_raw():
    sheets = pd.read_excel(RAW, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    return pd.concat([d.assign(sheet=i) for i, d in enumerate(sheets.values())], ignore_index=True)

def clean(raw):
    """Every raw row gets exactly one status, so rows and revenue always reconcile."""
    df = raw.rename(columns={"Customer ID": "CustomerID"}).copy()
    df["Revenue"] = df.Quantity * df.Price
    reason = pd.Series("kept", index=df.index)
    def mark(mask, label):
        reason[mask & (reason == "kept")] = label
    # The two sheets both contain 1-9 Dec 2010: keep the second sheet's copy.
    mark((df.sheet == 0) & (df.InvoiceDate >= df.loc[df.sheet == 1, "InvoiceDate"].min()), "sheet_overlap")
    mark(df.drop(columns="sheet").duplicated(), "exact_duplicate")
    mark(~df.StockCode.str.match(r"^\d{5}"), "non_product_code")
    mark(df.Price <= 0, "zero_or_negative_price")
    cancel = df.Invoice.str.startswith("C") | (df.Quantity < 0)
    mark(df.CustomerID.isna(), "missing_customer_id")
    df["status"] = reason
    df["is_cancel"] = cancel
    return df

def quality_report(df):
    label = df.status.where(df.status != "kept", df.is_cancel.map({True: "kept_cancellation", False: "kept_sale"}))
    rep = df.groupby(label).Revenue.agg(rows="size", revenue="sum")
    rep.loc["TOTAL_RAW"] = [len(df), df.Revenue.sum()]
    parts = rep.drop("TOTAL_RAW")
    assert parts.rows.sum() == len(df), "row totals do not reconcile"
    assert abs(parts.revenue.sum() - df.Revenue.sum()) < 0.01, "revenue does not reconcile"
    return rep.round(2)

def customer_table(tx):
    s, c = tx[~tx.is_cancel], tx[tx.is_cancel]
    t = s.groupby("CustomerID").agg(first_purchase=("InvoiceDate", "min"), last_purchase=("InvoiceDate", "max"),
                                    orders=("Invoice", "nunique"), gross_revenue=("Revenue", "sum"))
    t = t.reindex(sorted(set(tx.CustomerID)))
    t["cancelled_revenue"] = c.groupby("CustomerID").Revenue.sum()
    t[["orders", "gross_revenue", "cancelled_revenue"]] = t[["orders", "gross_revenue", "cancelled_revenue"]].fillna(0)
    t["net_revenue"] = t.gross_revenue + t.cancelled_revenue
    by_country = tx.groupby(["CustomerID", "Country"]).size().reset_index(name="n")
    by_country = by_country.sort_values(["CustomerID", "n", "Country"], ascending=[True, False, True])
    t["main_country"] = by_country.drop_duplicates("CustomerID").set_index("CustomerID").Country
    t["n_countries"] = tx.groupby("CustomerID").Country.nunique()
    q4 = s[s.InvoiceDate.dt.month >= 10].groupby("CustomerID").Revenue.sum()
    t["q4_share"] = (q4 / t.gross_revenue).reindex(t.index).fillna(0)
    t["wholesale_top1pct"] = t.net_revenue > t.net_revenue.quantile(0.99)  # descriptive only, never a model feature
    return t.rename_axis("CustomerID").reset_index()

def main():
    OUT.mkdir(parents=True, exist_ok=True); REP.mkdir(exist_ok=True)
    df = clean(load_raw())
    quality_report(df).to_csv(REP / "data_quality.csv")
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "CustomerID", "Country", "Revenue"]
    gz = {"method": "gzip", "mtime": 0}
    df.loc[df.status != "kept", cols + ["status"]].to_csv(OUT / "removed_rows.csv.gz", index=False, compression=gz)
    tx = df.loc[df.status == "kept", cols + ["is_cancel"]].copy()
    tx["CustomerID"] = tx.CustomerID.astype(int)
    tx.to_csv(OUT / "transactions_clean.csv.gz", index=False, compression=gz)
    customer_table(tx).to_csv(OUT / "customers.csv", index=False, float_format="%.2f")
    tx.groupby(tx.InvoiceDate.dt.strftime("%Y-%m").rename("month")).Revenue.sum().round(2).to_csv(REP / "monthly_revenue.csv")
    return tx

if __name__ == "__main__":
    main()
