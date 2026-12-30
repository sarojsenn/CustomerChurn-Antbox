"""Run everything: python -m src.pipeline"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import clean, policy
from src.features import HORIZON, FEATURES, build_features, build_labels, transform

TEST_CUTOFF = pd.Timestamp("2011-09-10")
CUTOFFS = [TEST_CUTOFF - HORIZON * i for i in range(4, -1, -1)]  # non-overlapping 90-day horizons

def snapshot(tx, c):
    X = build_features(tx, c)
    return X, build_labels(tx, c, X.index)

def main():
    tx = clean.main()
    snaps = {c: snapshot(tx, c) for c in CUTOFFS}
    metrics, checks = [], []
    for i, test in enumerate(CUTOFFS[1:], 1):
        train = CUTOFFS[:i]
        assert max(train) + HORIZON <= test, "training labels overlap the test period"
        X_tr = pd.concat([snaps[c][0] for c in train]); y_tr = pd.concat([snaps[c][1] for c in train])
        X_te, y_te = snaps[test]
        # Leakage check on real data: deleting every row from the cutoff onward must not change features.
        pd.testing.assert_frame_equal(X_te, build_features(tx[tx.InvoiceDate < test], test))
        checks.append({"test_cutoff": test.date(), "last_train_label_end": (max(train) + HORIZON).date(),
                       "features_unchanged_without_future": True})
        for name, cols in {"recency_baseline": ["recency"], "logistic_regression": FEATURES}.items():
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
            m.fit(transform(X_tr)[cols], y_tr)
            p = m.predict_proba(transform(X_te)[cols])[:, 1]
            metrics.append({"test_cutoff": test.date(), "model": name, "customers": len(y_te),
                            "churn_rate": y_te.mean(), "pr_auc": average_precision_score(y_te, p),
                            "roc_auc": roc_auc_score(y_te, p), "brier": brier_score_loss(y_te, p)})
            if test == TEST_CUTOFF:
                frac, mean = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
                plt.plot(mean, frac, marker="o", label=name)
        pred = X_te[["recency", "orders", "spend_90"]].assign(p_churn=p, churned=y_te).reset_index()
        rows = policy.summary(pred)
        for r in rows:
            r["test_cutoff"] = test.date()
        checks[-1]["policies"] = rows
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    plt.xlabel("Predicted churn probability"); plt.ylabel("Observed churn rate")
    plt.title("Reliability, test window from 10 Sep 2011"); plt.legend()
    plt.savefig(clean.REP / "reliability.png", dpi=130, bbox_inches="tight")
    pred.round(6).to_csv(clean.REP / "test_predictions.csv", index=False)
    pd.DataFrame(metrics).round(4).to_csv(clean.REP / "model_metrics.csv", index=False)
    pd.DataFrame([r for c in checks for r in c.pop("policies")]).to_csv(clean.REP / "policy_results.csv", index=False)
    pd.DataFrame(checks).to_csv(clean.REP / "leakage_checks.csv", index=False)

if __name__ == "__main__":
    main()
