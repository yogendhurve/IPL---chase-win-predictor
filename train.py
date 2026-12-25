"""Train baselines + LR + LightGBM with a time-based split; save metrics, plots, model, replay data."""
import os, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
from sklearn.calibration import calibration_curve
from lightgbm import LGBMClassifier

FEATS = ["runs_left", "balls_left", "wickets_left", "crr", "rrr", "rr_diff", "runs_last30"]
TEST_FROM = 2023   # train: < 2023, test: >= 2023 (time-based, no leakage)
os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/features.csv")
tr, te = df[df.year < TEST_FROM].copy(), df[df.year >= TEST_FROM].copy()
print(f"train {len(tr)} rows / {tr.match_id.nunique()} matches | test {len(te)} rows / {te.match_id.nunique()} matches")

preds = {}
# Baseline 0: constant prior
preds["Prior (train win rate)"] = np.full(len(te), tr.label.mean())
# Baseline A: run-rate rule (RRR < CRR), probability = empirical win rate of each group in train
lo = tr[tr.rr_diff < 0].label.mean(); hi = tr[tr.rr_diff >= 0].label.mean()
preds["Rule: RRR<CRR"] = np.where(te.rr_diff < 0, lo, hi)
# Baseline B: logistic regression
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[FEATS], tr.label)
preds["Logistic Regression"] = lr.predict_proba(te[FEATS])[:, 1]
# Main: LightGBM
gbm = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(tr[FEATS], tr.label)
preds["LightGBM"] = gbm.predict_proba(te[FEATS])[:, 1]

res = pd.DataFrame([{
    "model": k, "log_loss": log_loss(te.label, np.clip(p, 1e-4, 1 - 1e-4)),
    "brier": brier_score_loss(te.label, p), "accuracy": accuracy_score(te.label, p > 0.5)}
    for k, p in preds.items()]).round(4)
base = res.loc[res.model == "Rule: RRR<CRR", "log_loss"].iloc[0]
res["logloss_gain_vs_rule_%"] = ((base - res.log_loss) / base * 100).round(1)
res.to_csv("reports/results.csv", index=False)
print("\n", res.to_string(index=False))

# Calibration plot
plt.figure(figsize=(5, 5)); plt.plot([0, 1], [0, 1], "k--", label="perfect")
for k in ["Logistic Regression", "LightGBM"]:
    fy, fx = calibration_curve(te.label, preds[k], n_bins=10, strategy="quantile")
    plt.plot(fx, fy, marker="o", label=k)
plt.xlabel("Predicted win prob"); plt.ylabel("Actual win rate"); plt.legend(); plt.title("Calibration (test seasons)")
plt.tight_layout(); plt.savefig("reports/calibration.png", dpi=120); plt.close()

# Insight: avg win-prob change on a wicket ball, by phase
te["p"] = preds["LightGBM"]
te = te.sort_values(["match_id", "ball"])
te["delta"] = (te.p - te.groupby("match_id").p.shift(1)) * 100
te["phase"] = pd.cut(te.over, [0, 6, 15, 20], labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
ins = te[te.wicket == 1].groupby("phase", observed=True).delta.agg(["mean", "count"]).round(2)
ins.columns = ["avg_winprob_change_pp", "n_wickets"]
ins.to_csv("reports/wicket_cost.csv"); print("\nWicket cost:\n", ins)

# Save artifacts for the app
joblib.dump(gbm, "model.joblib")
te["label_txt"] = te.date + " | " + te.batting_team + " chasing " + te.target.astype(str) + " vs " + te.bowling_team
te[["match_id", "label_txt", "ball", "p", "label"]].round(4).to_csv("replay.csv", index=False)
print("\nSaved model.joblib, replay.csv, reports/")
