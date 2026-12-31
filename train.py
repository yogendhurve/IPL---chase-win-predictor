"""v2: baselines, monotone LightGBM, bootstrap CIs, ECE, Win-Probability-Added (WPA) player impact."""
import os, json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, accuracy_score
from sklearn.calibration import calibration_curve
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMClassifier

FEATS = ["runs_left", "balls_left", "wickets_left", "crr", "rrr", "rr_diff", "runs_last30"]
# domain knowledge: more runs left / higher RRR can never help the chasing team; more balls/wickets left never hurt
MONO = [-1, 1, 1, 0, -1, -1, 0]
TEST_FROM = 2023
os.makedirs("reports", exist_ok=True)


def gbm(mono=True):
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                          monotone_constraints=MONO if mono else None)


def ece(y, p, bins=10):
    b = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"y": np.asarray(y), "p": p, "b": b}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((abs(g.y - g.p) * g.n).sum() / g.n.sum())


def row_loss(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


df = pd.read_csv("data/features.csv")
d = df[df.final == 0]                       # model is trained/evaluated on undecided states only
tr, te = d[d.year < TEST_FROM].copy(), d[d.year >= TEST_FROM].copy()
print(f"train {len(tr)} rows/{tr.match_id.nunique()} matches | test {len(te)} rows/{te.match_id.nunique()} matches")

# ---------- models ----------
P = {}
P["Prior (train win rate)"] = np.full(len(te), tr.label.mean())
lo, hi = tr[tr.rr_diff < 0].label.mean(), tr[tr.rr_diff >= 0].label.mean()
P["Rule: RRR<CRR"] = np.where(te.rr_diff < 0, lo, hi)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[FEATS], tr.label)
P["Logistic Regression"] = lr.predict_proba(te[FEATS])[:, 1]
P["LightGBM"] = gbm(False).fit(tr[FEATS], tr.label).predict_proba(te[FEATS])[:, 1]
final = gbm(True).fit(tr[FEATS], tr.label)
P["LightGBM (monotone)"] = final.predict_proba(te[FEATS])[:, 1]

# ---------- cluster bootstrap over matches (1000 resamples) ----------
codes, uniq = pd.factorize(te.match_id)
n = len(uniq); cnt = np.bincount(codes, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (1000, n))
boot = {k: np.bincount(codes, weights=row_loss(te.label.values, p), minlength=n)[idx].sum(1) / cnt[idx].sum(1)
        for k, p in P.items()}
ci = lambda a: np.percentile(a, [2.5, 97.5]).round(4)
rule = boot["Rule: RRR<CRR"]

rows = []
for k, p in P.items():
    ll = row_loss(te.label.values, p).mean()
    g = (rule - boot[k]) / rule * 100
    rows.append({"model": k, "log_loss": round(ll, 4), "ll_ci_low": ci(boot[k])[0], "ll_ci_high": ci(boot[k])[1],
                 "brier": round(brier_score_loss(te.label, p), 4), "accuracy": round(accuracy_score(te.label, p > 0.5), 4),
                 "ece": round(ece(te.label, p), 4),
                 "gain_vs_rule_%": round((row_loss(te.label.values, P["Rule: RRR<CRR"]).mean() - ll) / row_loss(te.label.values, P["Rule: RRR<CRR"]).mean() * 100, 1),
                 "gain_ci_low": round(np.percentile(g, 2.5), 1), "gain_ci_high": round(np.percentile(g, 97.5), 1)})
res = pd.DataFrame(rows); res.to_csv("reports/results.csv", index=False)
print("\n", res.to_string(index=False))

diff = boot["LightGBM (monotone)"] - boot["Logistic Regression"]
summary = {"mono_minus_lr_logloss": round(float(diff.mean()), 4), "ci": ci(diff).tolist(),
           "interpretation": "CI includes 0 => LR and LightGBM statistically tied" if ci(diff)[0] < 0 < ci(diff)[1]
           else "difference is statistically significant"}
json.dump(summary, open("reports/summary.json", "w"), indent=1); print("\nMono-LGBM minus LR log-loss:", summary)

plt.figure(figsize=(5, 5)); plt.plot([0, 1], [0, 1], "k--", label="perfect")
for k in ["Logistic Regression", "LightGBM (monotone)"]:
    fy, fx = calibration_curve(te.label, P[k], n_bins=10, strategy="quantile")
    plt.plot(fx, fy, marker="o", label=k)
plt.xlabel("Predicted win prob"); plt.ylabel("Actual win rate"); plt.legend(); plt.title("Calibration (test seasons)")
plt.tight_layout(); plt.savefig("reports/calibration.png", dpi=120); plt.close()

# ---------- wicket cost by phase (test seasons, monotone model) ----------
te["p"] = P["LightGBM (monotone)"]; t2 = te.sort_values(["match_id", "ball"])
t2["delta"] = (t2.p - t2.groupby("match_id").p.shift(1)) * 100
t2["phase"] = pd.cut(t2.over, [0, 6, 15, 20], labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
ins = t2[t2.wicket == 1].groupby("phase", observed=True).delta.agg(["mean", "count"]).round(2)
ins.columns = ["avg_winprob_change_pp", "n_wickets"]; ins.to_csv("reports/wicket_cost.csv"); print("\n", ins)

# ---------- Win Probability Added: out-of-fold predictions on ALL seasons ----------
df = df.sort_values(["match_id", "ball"]).reset_index(drop=True)
d = df[df.final == 0]
st = d.groupby("match_id").first()[["target"]].copy()          # start-of-chase state (ball 0)
st["runs_left"], st["balls_left"], st["wickets_left"] = st.target, 120, 10
st["crr"], st["rrr"], st["runs_last30"] = 0.0, st.target / 120 * 6, 0
st["rr_diff"] = st.rrr
p_ball = np.zeros(len(d)); p0 = pd.Series(index=st.index, dtype=float)
for a, b in GroupKFold(5).split(d, d.label, d.match_id):
    m = gbm(True).fit(d.iloc[a][FEATS], d.iloc[a].label)
    p_ball[b] = m.predict_proba(d.iloc[b][FEATS])[:, 1]
    mids = d.iloc[b].match_id.unique(); p0.loc[mids] = m.predict_proba(st.loc[mids, FEATS])[:, 1]
df["p"] = np.nan; df.loc[d.index, "p"] = p_ball
df.loc[df.final == 1, "p"] = df.loc[df.final == 1, "label"]     # decisive ball: probability becomes 0 or 1
prev = df.groupby("match_id").p.shift(1)
df["delta"] = (df.p - prev.fillna(df.match_id.map(p0))) * 100   # percentage points of win prob gained by chasing side

bat = df.groupby("batter").agg(balls=("delta", "size"), wpa_total=("delta", "sum"))
bowl = df.groupby("bowler").agg(balls=("delta", "size"), wpa_total=("delta", lambda x: -x.sum()))
for name, t in [("batters", bat), ("bowlers", bowl)]:
    t["wpa_per_100_balls"] = t.wpa_total / t.balls * 100
    t = t[t.balls >= 30].round(2).sort_values("wpa_total", ascending=False)
    t.to_csv(f"reports/wpa_{name}.csv"); print(f"\nTop {name} (>=200 balls):\n", t[t.balls >= 200].head(8))

# ---------- artifacts for the app ----------
joblib.dump(final, "model.joblib")
t2["label_txt"] = t2.date + " | " + t2.batting_team + " chasing " + t2.target.astype(str) + " vs " + t2.bowling_team
t2[["match_id", "label_txt", "ball", "p", "label"]].round(4).to_csv("replay.csv", index=False)
print("\nSaved model.joblib, replay.csv, reports/")
