"""Step 4: the three targeting policies. Shared by the pipeline and the app."""
import numpy as np

def evaluate(df, budget=5000, cost=15, margin=0.30, save=0.25):
    """Return {policy: (targeted rows, per-customer realised profit)}."""
    df = df.assign(ev=df.p_churn * save * margin * df.spend_90 - cost)
    n = int(budget // cost) if cost > 0 else len(df)
    def top(d, col):
        return d.sort_values([col, "CustomerID"], ascending=[False, True]).head(n)
    picks = {"A. Heuristic (recency)": top(df, "recency"),
             "B. Churn only": top(df, "p_churn"),
             "C. Expected value": top(df[df.ev > 0], "ev")}
    return {k: (d, d.churned * save * margin * d.spend_90 - cost) for k, d in picks.items()}

def summary(df, budget=5000, cost=15, margin=0.30, save=0.25, boot=1000):
    rows = []
    rng = np.random.default_rng(42)
    for name, (d, profit) in evaluate(df, budget, cost, margin, save).items():
        v = profit.to_numpy()
        sims = rng.choice(v, (boot, len(v))).sum(axis=1) if len(v) else np.zeros(1)
        lo, hi = np.percentile(sims, [2.5, 97.5])
        spent = len(v) * cost
        rows.append({"policy": name, "targeted": len(v), "churners_reached": int(d.churned.sum()),
                     "spend": spent, "net_profit": round(v.sum(), 2),
                     "roi": round(v.sum() / spent, 3) if spent else 0.0,
                     "ci_low": round(lo, 2), "ci_high": round(hi, 2)})
    return rows
