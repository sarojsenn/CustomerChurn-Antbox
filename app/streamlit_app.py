import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import policy

st.set_page_config(page_title="Customers worth saving", layout="wide")

@st.cache_data
def load(name):
    return pd.read_csv(ROOT / "reports" / name)

pred = load("test_predictions.csv")
st.title("Customers worth saving")
st.caption(f"Out-of-time test: {len(pred):,} active customers, 10 Sep to 9 Dec 2011. Money is in dataset units.")

budget = st.sidebar.slider("Budget", 500, 30000, 5000, 500)
cost = st.sidebar.slider("Offer cost per customer", 1, 50, 15)
margin = st.sidebar.slider("Gross margin", 0.05, 0.80, 0.30, 0.05)
save = st.sidebar.slider("Save rate", 0.05, 0.80, 0.25, 0.05)

res = pd.DataFrame(policy.summary(pred, budget, cost, margin, save))
for col, r in zip(st.columns(3), res.itertuples()):
    col.metric(r.policy, f"{r.net_profit:,.0f}", f"ROI {r.roi:.0%}", delta_color="off")
st.bar_chart(res, x="policy", y="net_profit")
st.dataframe(res, hide_index=True)
st.caption("ci_low and ci_high are a 95% bootstrap interval over the targeted customers.")

st.subheader("Look up a customer")
cid = st.selectbox("Customer ID", sorted(pred.CustomerID))
row = pred[pred.CustomerID == cid].iloc[0]
ev = row.p_churn * save * margin * row.spend_90 - cost
chosen = policy.evaluate(pred, budget, cost, margin, save)["C. Expected value"][0]
a, b, c = st.columns(3)
a.metric("Chance of leaving", f"{row.p_churn:.0%}")
b.metric("Expected net value", f"{ev:,.2f}")
c.metric("Decision", "Target" if cid in set(chosen.CustomerID) else "Skip")
if ev > 0 and cid not in set(chosen.CustomerID):
    st.info("Worth targeting, but ranks below the budget cut-off.")

with st.expander("Data quality and model results"):
    st.write("Data quality (rows and revenue reconcile)")
    st.dataframe(load("data_quality.csv"), hide_index=True)
    st.write("Model against baseline, every window")
    st.dataframe(load("model_metrics.csv"), hide_index=True)
    st.write("Policies with default settings, every window")
    st.dataframe(load("policy_results.csv"), hide_index=True)
    st.image(str(ROOT / "reports/reliability.png"), width=520)
