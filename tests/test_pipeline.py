"""Offline end-to-end check on synthetic data. Run: python tests/test_pipeline.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import cfb_predictor as c


def build(tmp, last_done_week):
    c.DATA = os.path.join(tmp, "data")
    os.makedirs(c.DATA, exist_ok=True)
    for fn in os.listdir(c.DATA):
        os.remove(os.path.join(c.DATA, fn))
    g, l = c.synthetic_league(last_done_week=last_done_week)
    json.dump(g, open(f"{c.DATA}/games_x.json", "w"))
    json.dump(l, open(f"{c.DATA}/lines_x.json", "w"))
    return c.load_all()


with tempfile.TemporaryDirectory() as tmp:
    out, log, rec = (os.path.join(tmp, n) for n in ("predictions.json", "log.json", "record.json"))

    # Stage A: weeks 1-8 played, "now" is Nov 1 -> weeks 9-12 are upcoming and get logged
    df = build(tmp, 8)
    preds = c.run_predict(df, 2026, out, log_path=log, record_path=rec, now=pd.Timestamp("2026-11-01", tz="UTC"))
    assert len(preds) == 4 * 30, len(preds)
    data = json.load(open(out))
    assert set(data) == {"generated_at", "season", "games"} and len(data["games"]) == 120
    assert all(k in data["games"][0] for k in ("home_conf", "spread_home", "total", "market_spread_home", "home_win_prob"))
    assert json.load(open(rec))["summary"] is None            # nothing finished yet
    assert len(json.load(open(log))) == 120

    # Stage B: weeks 9-10 finish, "now" is Nov 15 -> those 60 logged games must be graded
    df = build(tmp, 10)
    preds = c.run_predict(df, 2026, out, log_path=log, record_path=rec, now=pd.Timestamp("2026-11-15", tz="UTC"))
    assert len(preds) == 2 * 30, len(preds)                      # weeks 11-12 still upcoming
    r = json.load(open(rec))
    s = r["summary"]
    assert s["games"] == 60, s
    su = s["straight_up"]
    decided = su["wins"] + su["losses"]
    assert 55 <= decided <= 60, su                               # exact ties are ungraded, not wrong
    assert 0.5 < su["wins"] / decided < 0.95, su                 # model should beat a coin flip on fake data
    assert len(r["recent"]) == 40                                # capped list
    # logged picks for finished games must not be overwritten by later runs
    lg = json.load(open(log))
    assert len(lg) == 120
    print("graded:", s["games"], "SU", su, "ATS", s["vs_spread"], "O/U", s["over_under"])

    # season helper
    assert c.current_season(pd.Timestamp("2027-01-10", tz="UTC")) == 2026
    assert c.current_season(pd.Timestamp("2026-11-24", tz="UTC")) == 2026
    assert c.current_season(pd.Timestamp("2026-07-02", tz="UTC")) == 2026

    # offseason: no upcoming games should write an empty file, not crash
    df = build(tmp, 12)
    preds = c.run_predict(df, 2026, out, log_path=log, record_path=rec, now=pd.Timestamp("2026-12-20", tz="UTC"))
    assert preds == [] and json.load(open(out))["games"] == []
    assert json.load(open(rec))["summary"]["games"] == 120
    print("ALL PIPELINE TESTS PASSED")
