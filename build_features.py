"""Download Cricsheet IPL data and build a ball-by-ball table for 2nd innings (chase)."""
import json, glob, os, io, zipfile, urllib.request
import pandas as pd

URL = "https://cricsheet.org/downloads/ipl_json.zip"
RAW = "data/raw"


def download():
    if glob.glob(f"{RAW}/*.json"):
        return
    os.makedirs(RAW, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req).read())).extractall(RAW)


def parse_match(path):
    m = json.load(open(path))
    info, out = m["info"], m.get("info", {}).get("outcome", {})
    # skip no-result, ties (super over), and rain-affected (D/L) matches
    if "winner" not in out or "method" in out or len(m["innings"]) < 2:
        return []
    inn = m["innings"][1]
    tgt = inn.get("target", {})
    if inn.get("super_over") or "runs" not in tgt or tgt.get("overs", 20) != 20:
        return []
    target, label = tgt["runs"], int(out["winner"] == inn["team"])
    bat = inn["team"]
    bowl = [t for t in info["teams"] if t != bat][0]
    mid = os.path.basename(path)[:-5]
    date = info["dates"][0]

    runs = wk = b = 0
    cum, rows = [0], []  # cum[b] = runs after b legal balls
    for ov in inn["overs"]:
        for d in ov["deliveries"]:
            runs += d["runs"]["total"]
            nw = len(d.get("wickets", []))
            wk += nw
            ex = d.get("extras", {})
            if "wides" in ex or "noballs" in ex:   # not a legal ball
                cum[-1] = runs
                continue
            b += 1
            cum.append(runs)
            left, bl, wl = target - runs, 120 - b, 10 - wk
            done = left <= 0 or wl <= 0 or bl <= 0
            blk = max(bl, 1)
            rows.append(dict(
                match_id=mid, date=date, year=int(date[:4]), venue=info.get("venue", ""),
                batting_team=bat, bowling_team=bowl, target=target,
                batter=d.get("batter", ""), bowler=d.get("bowler", ""),
                ball=b, over=(b - 1) // 6 + 1,
                runs_left=left, balls_left=bl, wickets_left=wl,
                crr=runs / b * 6, rrr=left / blk * 6,
                rr_diff=left / blk * 6 - runs / b * 6,
                runs_last30=runs - cum[max(0, b - 30)],
                wicket=int(nw > 0), final=int(done), label=label))
            if done:   # decisive ball kept (final=1) so its impact can be credited; excluded from model training
                return rows
    return rows


if __name__ == "__main__":
    download()
    rows = []
    for p in sorted(glob.glob(f"{RAW}/*.json")):
        rows += parse_match(p)
    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/features.csv", index=False)
    print(df.shape, "rows |", df.match_id.nunique(), "matches | years", df.year.min(), "-", df.year.max())
