import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="IPL Chase Win Probability", page_icon="🏏")
st.title("🏏 IPL Chase Win Probability")
st.caption("LightGBM trained on ball-by-ball IPL chases (Cricsheet). Tested on unseen 2023+ seasons.")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


model = load()
t1, t2, t3 = st.tabs(["Predict", "Match replay", "Model report"])

with t1:
    c1, c2 = st.columns(2)
    target = c1.number_input("Target", 60, 300, 180)
    runs = c1.number_input("Runs scored", 0, 299, 90)
    wk = c1.slider("Wickets lost", 0, 9, 3)
    ov = c2.slider("Overs completed", 0, 19, 10)
    bl_in = c2.slider("Balls in current over", 0, 5, 0)
    last5 = c2.number_input("Runs in last 5 overs", 0, 150, min(runs, 45))
    b = ov * 6 + bl_in
    if b == 0 or runs >= target:
        st.info("Enter a state after at least one ball and before the target is reached.")
    else:
        left, bleft = target - runs, 120 - b
        x = pd.DataFrame([dict(runs_left=left, balls_left=bleft, wickets_left=10 - wk,
                               crr=runs / b * 6, rrr=left / bleft * 6,
                               rr_diff=left / bleft * 6 - runs / b * 6,
                               runs_last30=last5 if b > 30 else runs)])
        p = float(model.predict_proba(x)[0, 1])
        st.metric("Chasing team win probability", f"{p:.1%}")
        st.progress(p)
        st.write(f"Needs **{left}** off **{bleft}** balls (RRR {x.rrr[0]:.2f}, CRR {x.crr[0]:.2f}).")

with t2:
    rp = pd.read_csv("replay.csv")
    pick = st.selectbox("Pick a match", sorted(rp.label_txt.unique()))
    m = rp[rp.label_txt == pick].set_index("ball").p
    st.line_chart(m.rename("Chasing team win prob"))
    st.write("Result: **chasing team " + ("won" if rp[rp.label_txt == pick].label.iloc[0] else "lost") + "**")

with t3:
    st.subheader("Held-out test results (seasons 2023+)")
    st.dataframe(pd.read_csv("reports/results.csv"), hide_index=True)
    st.image("reports/calibration.png")
    st.subheader("Avg win-probability change on a wicket ball")
    st.dataframe(pd.read_csv("reports/wicket_cost.csv"), hide_index=True)
