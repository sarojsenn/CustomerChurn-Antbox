import pandas as pd
from src.clean import clean, quality_report
from src.features import build_features, build_labels

def tx(rows):
    return pd.DataFrame([{"Invoice": i, "CustomerID": 1, "InvoiceDate": pd.Timestamp(d), "Revenue": r,
                          "StockCode": "10000", "Country": "United Kingdom", "is_cancel": r < 0}
                         for i, d, r in rows])

def test_future_rows_never_change_features():
    cutoff = pd.Timestamp("2011-06-01")
    past = tx([("1", "2011-05-01", 100)])
    future = tx([("C2", "2011-06-05", -100), ("3", "2011-06-01", 999)])  # late cancel + boundary sale
    pd.testing.assert_frame_equal(build_features(past, cutoff), build_features(pd.concat([past, future]), cutoff))

def test_earlier_cancellation_is_netted():
    f = build_features(tx([("1", "2011-05-01", 100), ("C2", "2011-05-03", -40)]), pd.Timestamp("2011-06-01"))
    assert f.spend_90.iloc[0] == 60

def test_label_window():
    c = pd.Timestamp("2011-06-01")
    assert build_labels(tx([("1", "2011-06-02", 5)]), c, pd.Index([1])).iloc[0] == 0
    assert build_labels(tx([("1", "2011-09-15", 5)]), c, pd.Index([1])).iloc[0] == 1

def test_totals_reconcile():
    raw = pd.DataFrame({"Invoice": ["1", "1", "C2"], "StockCode": ["10000", "POST", "10000"],
                        "Description": "x", "Quantity": [2, 1, -1], "Price": 5.0, "Customer ID": [1, 1, None],
                        "InvoiceDate": pd.Timestamp("2011-01-01"), "Country": "UK", "sheet": 1})
    rep = quality_report(clean(raw))
    assert rep.loc["TOTAL_RAW", "rows"] == 3
