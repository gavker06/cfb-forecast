"""Offline check of the playoff simulator on synthetic data. Run: python tests/test_playoff.py"""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cfb_predictor as c
import playoff

CONFS = ["SEC", "Big Ten", "Big 12", "ACC", "Mountain West", "Sun Belt"]

with tempfile.TemporaryDirectory() as tmp:
    c.DATA = os.path.join(tmp, "data")
    os.makedirs(c.DATA)
    games, lines = c.synthetic_league(last_done_week=10, confs=CONFS)
    gid = max(g["id"] for g in games) + 1

    def title(home, away, conf, completed, hp=None, ap=None):
        global gid
        g = dict(id=gid, season=2026, week=14, seasonType="regular", startDate="2026-12-05T18:00:00.000Z",
                 neutralSite=True, conferenceGame=True, homeTeam=home, awayTeam=away,
                 homeConference=conf, awayConference=conf, homePoints=hp, awayPoints=ap,
                 completed=completed, notes=f"{conf} Championship")
        gid += 1
        return g
    games.append(title("Team00", "Team06", "SEC", False))                 # scheduled, not played
    games.append(title("Team01", "Team07", "Big Ten", True, 30, 20))      # already played: Team01 won
    json.dump(games, open(f"{c.DATA}/games_x.json", "w"))
    json.dump(lines, open(f"{c.DATA}/lines_x.json", "w"))
    df = c.load_all()

    out = os.path.join(tmp, "playoff.json")
    t0 = time.time()
    rows = playoff.run(df, 2026, out, n_sims=2000, seed=1)
    print(f"simulated in {time.time() - t0:.1f}s")
    d = json.load(open(out))
    assert d["status"] == "ok" and d["sims_valid"] == 2000, d["status"]
    T = {r["team"]: r for r in d["teams"]}
    tot = lambda k: sum(r[k] for r in d["teams"])
    assert abs(tot("p_playoff") - 12) < 0.15, tot("p_playoff")
    assert abs(tot("p_bye") - 4) < 0.1, tot("p_bye")
    assert abs(tot("p_semifinal") - 4) < 0.1 and abs(tot("p_final") - 2) < 0.1
    assert abs(tot("p_champion") - 1) < 0.05, tot("p_champion")
    for r in d["teams"]:
        assert r["p_champion"] <= r["p_final"] <= r["p_semifinal"] <= r["p_quarterfinal"] <= r["p_playoff"] + 1e-9, r
        assert r["p_bye"] <= r["p_quarterfinal"] + 1e-9
    # finished Big Ten title game: Team01 is champion with certainty and therefore always in the field
    assert T["Team01"]["p_conf_champ"] == 1.0 and T["Team01"]["p_playoff"] >= 0.999, T["Team01"]
    # scheduled SEC title game: only those two can be champion, and they split it
    assert abs(T["Team00"]["p_conf_champ"] + T["Team06"]["p_conf_champ"] - 1) < 1e-6
    assert T["Team00"]["p_title_game"] == 1.0 and T["Team06"]["p_title_game"] == 1.0
    others = [r for r in d["teams"] if r["conf"] == "SEC" and r["team"] not in ("Team00", "Team06")]
    assert all(r["p_conf_champ"] == 0 for r in others)
    # bracket shape
    seeds = d["seeds"]
    assert [s["seed"] for s in seeds] == list(range(1, 13)) and len({s["team"] for s in seeds}) == 12
    rounds = d["bracket"]["rounds"]
    assert [len(r["games"]) for r in rounds] == [4, 4, 2, 1], [len(r["games"]) for r in rounds]
    assert rounds[0]["games"][0]["a"]["seed"] == 5 and rounds[0]["games"][0]["b"]["seed"] == 12
    assert rounds[0]["games"][3]["a"]["seed"] == 8 and rounds[0]["games"][3]["b"]["seed"] == 9
    assert [g["a"]["seed"] for g in rounds[1]["games"]] == [1, 2, 3, 4]       # byes play in the quarterfinals
    assert d["bracket"]["champion"] in {s["team"] for s in seeds}
    best = d["teams"][0]
    print("top team:", best["team"], "make", best["p_playoff"], "title", best["p_champion"])

    if os.environ.get("SAVE_SAMPLE"):
        import shutil
        shutil.copy(out, os.environ["SAVE_SAMPLE"])

    # field already set -> skip politely
    games.append(dict(id=gid, season=2026, week=15, seasonType="postseason", startDate="2026-12-19T18:00:00.000Z",
                      neutralSite=False, conferenceGame=False, homeTeam="Team00", awayTeam="Team02",
                      homeConference="SEC", awayConference="Big 12", homePoints=None, awayPoints=None,
                      completed=False, notes="College Football Playoff First Round"))
    json.dump(games, open(f"{c.DATA}/games_x.json", "w"))
    assert playoff.run(c.load_all(), 2026, out, n_sims=200) is None and json.load(open(out))["status"] == "field_set"
    print("ALL PLAYOFF TESTS PASSED")
