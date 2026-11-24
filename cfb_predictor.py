#!/usr/bin/env python3
"""
College football predictor pipeline (Power 4 focus, playoff-ready).

Commands
  update         One-shot job used by the scheduled GitHub workflow: fills in missing history,
                 refreshes the current season, writes docs/predictions.json, logs predictions,
                 and grades finished games into docs/record.json
  fetch          Download games + betting lines from CollegeFootballData.com into ./data
  teams          Download team colors into docs/teams.json (used for helmet icons)
  predict        Train on everything completed, write predictions (and grade logged picks)
  backtest       Walk-forward test: train on earlier seasons, score a held-out season
  history-files  Print raw-data files for finished seasons (the workflow commits only these)
  demo           Run the pipeline on synthetic data (no API key needed)

Setup
  pip install numpy pandas scikit-learn
  export CFBD_API_KEY='...'   (free key from collegefootballdata.com)

IMPORTANT: confirm field names against the current CFBD API docs on first run. The code
accepts camelCase and snake_case names, but the API has changed before.
"""
import argparse, json, math, os, sys, time
import urllib.error, urllib.parse, urllib.request
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor  # handles missing lines natively

API = "https://api.collegefootballdata.com"
DATA = "data"
DOCS = "docs"
POWER4 = {"SEC", "Big Ten", "Big 12", "ACC"}   # plus Notre Dame, handled below
HFA = 2.5            # home-field advantage in points for the rating system
K = 0.07             # rating learning rate
REGRESS = 0.30       # share of rating pulled toward mean each offseason
START_RATING = -12.0 # unknown / lower-division teams start below FBS average
MARGIN_CAP = 28      # cap blowouts so they don't over-move ratings


def current_season(now=None):
    """Football seasons run Aug-Jan. Jan/Feb bowls and playoff games belong to the prior year."""
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 7 else now.year - 1


# ----------------------------------------------------------------- fetching
def api_get(path, params, retries=3):
    key = os.environ.get("CFBD_API_KEY")
    if not key:
        sys.exit("Set CFBD_API_KEY first (free at collegefootballdata.com).")
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                sys.exit("CFBD rejected the API key (401). Check the CFBD_API_KEY value.")
            if e.code == 429:
                sys.exit("CFBD says the monthly request quota is used up (429).")
            if e.code >= 500 and attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise
        except urllib.error.URLError:
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1))
                continue
            raise


def fetch_years(years):
    os.makedirs(DATA, exist_ok=True)
    for yr in years:
        for st in ("regular", "postseason"):
            games = api_get("/games", {"year": yr, "seasonType": st, "classification": "fbs"})
            json.dump(games, open(f"{DATA}/games_{yr}_{st}.json", "w"))
            lines = api_get("/lines", {"year": yr, "seasonType": st})
            json.dump(lines, open(f"{DATA}/lines_{yr}_{st}.json", "w"))
            print(f"{yr} {st}: {len(games)} games, {len(lines)} line records")
            time.sleep(0.5)


def cmd_fetch(a):
    if a.current:
        s = current_season()
        fetch_years([s])
    else:
        fetch_years(range(a.start, a.end + 1))


def _color(v):
    if not v:
        return None
    v = str(v).strip()
    return v if v.startswith("#") else "#" + v


def cmd_teams(season=None):
    season = season or current_season()
    raw = api_get("/teams/fbs", {"year": season})
    out = {}
    for t in raw:
        name = pick(t, "school")
        if not name:
            continue
        out[name] = dict(color=_color(pick(t, "color")),
                         alt=_color(pick(t, "alternateColor", "alt_color", "alternate_color")),
                         abbr=pick(t, "abbreviation"),
                         conference=pick(t, "conference"))
    os.makedirs(DOCS, exist_ok=True)
    json.dump(out, open(f"{DOCS}/teams.json", "w"), indent=1)
    print(f"Wrote {len(out)} teams to {DOCS}/teams.json")


def cmd_update(a):
    s = current_season()
    missing = [y for y in range(a.history_start, s) if not os.path.exists(f"{DATA}/games_{y}_regular.json")]
    if missing:
        print(f"Fetching missing history: {missing}")
        fetch_years(missing)
    if not os.path.exists(f"{DOCS}/teams.json"):
        try:
            cmd_teams(s)
        except Exception as e:  # colors are cosmetic; never fail the whole job on them
            print(f"Warning: could not fetch team colors ({e}). The site will use fallback colors.")
    fetch_years([s])
    df = load_all()
    run_predict(df, s, f"{DOCS}/predictions.json", True, True,
                log_path=f"{DOCS}/log.json", record_path=f"{DOCS}/record.json")
    cmd_playoff(df, s)


def cmd_playoff(df=None, season=None, sims=10000):
    """Playoff odds. Isolated so a failure here never blocks the daily predictions."""
    import traceback
    try:
        import playoff
        playoff.run(df if df is not None else load_all(), season or current_season(),
                    f"{DOCS}/playoff.json", n_sims=sims)
    except Exception:
        traceback.print_exc()
        print("Warning: playoff odds step failed; predictions are unaffected.")


def cmd_history_files(a):
    s = current_season()
    if not os.path.isdir(DATA):
        return
    for fn in sorted(os.listdir(DATA)):
        parts = fn.replace(".json", "").split("_")
        if len(parts) >= 3 and parts[0] in ("games", "lines") and parts[1].isdigit() and int(parts[1]) < s:
            print(f"{DATA}/{fn}")


# ------------------------------------------------------------- data loading
def pick(d, *names, default=None):
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


def parse_games(raw_games, raw_lines):
    """Normalize raw API records into one DataFrame (one row per game)."""
    line_by_id = {}
    for rec in raw_lines:
        gid = pick(rec, "id", "gameId", "game_id")
        spreads, totals = [], []
        for ln in rec.get("lines", []):
            s = pick(ln, "spread")
            t = pick(ln, "overUnder", "over_under")
            if s is not None:
                spreads.append(float(s))
            if t is not None:
                totals.append(float(t))
        # CFBD spread is from the HOME team's view: negative = home favored.
        line_by_id[gid] = (np.mean(spreads) if spreads else np.nan,
                           np.mean(totals) if totals else np.nan)
    rows = []
    for g in raw_games:
        gid = pick(g, "id")
        sp, tot = line_by_id.get(gid, (np.nan, np.nan))
        rows.append(dict(
            id=gid,
            season=pick(g, "season"),
            week=pick(g, "week"),
            season_type=pick(g, "seasonType", "season_type", default="regular"),
            date=pick(g, "startDate", "start_date"),
            neutral=bool(pick(g, "neutralSite", "neutral_site", default=False)),
            conf_game=bool(pick(g, "conferenceGame", "conference_game", default=False)),
            home=pick(g, "homeTeam", "home_team"),
            away=pick(g, "awayTeam", "away_team"),
            home_conf=pick(g, "homeConference", "home_conference"),
            away_conf=pick(g, "awayConference", "away_conference"),
            home_pts=pick(g, "homePoints", "home_points"),
            away_pts=pick(g, "awayPoints", "away_points"),
            completed=bool(pick(g, "completed", default=False)),
            notes=pick(g, "notes"),
            line_home_spread=sp,
            line_total=tot,
        ))
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    return df.sort_values(["date", "id"]).reset_index(drop=True)


def load_all():
    games, lines = [], []
    if os.path.isdir(DATA):
        for fn in sorted(os.listdir(DATA)):
            p = f"{DATA}/{fn}"
            if fn.startswith("games_"):
                games += json.load(open(p))
            elif fn.startswith("lines_"):
                lines += json.load(open(p))
    if not games:
        sys.exit("No data found. Run `fetch` first (or `demo`).")
    return parse_games(games, lines)


# -------------------------------------------------------- feature building
def is_power4(conf, team):
    return conf in POWER4 or team == "Notre Dame"


def build_features(df):
    """Walk games in date order. Features use only information known BEFORE kickoff
    (no leakage), then update ratings/stats with the result."""
    rating = defaultdict(lambda: START_RATING)
    hist = defaultdict(list)          # team -> [(date, pf, pa)]
    last_season = {}
    feats = []

    def rolling(team, n=5):
        h = hist[team][-n:]
        if not h:
            return 24.0, 24.0, 0
        return (np.mean([x[1] for x in h]), np.mean([x[2] for x in h]), len(h))

    def rest(team, date):
        h = hist[team]
        return min((date - h[-1][0]).days, 14) if h else 7

    for _, g in df.iterrows():
        h, a = g["home"], g["away"]
        # offseason regression to the mean, applied lazily on first game of a season
        for t in (h, a):
            if last_season.get(t) is not None and last_season[t] != g["season"]:
                rating[t] = rating[t] * (1 - REGRESS)
            last_season[t] = g["season"]
        hf, ha, hn = rolling(h)
        af, aa, an = rolling(a)
        hfa = 0.0 if g["neutral"] else HFA
        feats.append(dict(
            id=g["id"],
            rating_diff=rating[h] - rating[a] + hfa,
            h_pf=hf, h_pa=ha, a_pf=af, a_pa=aa,
            h_games=hn, a_games=an,
            rest_diff=rest(h, g["date"]) - rest(a, g["date"]),
            post=int(g["season_type"] == "postseason"),
            exp_total=(hf + aa) / 2 + (af + ha) / 2,
        ))
        if g["completed"] and pd.notna(g["home_pts"]):
            margin = float(g["home_pts"] - g["away_pts"])
            err = max(-MARGIN_CAP, min(MARGIN_CAP, margin)) - (rating[h] - rating[a] + hfa)
            rating[h] += K * err
            rating[a] -= K * err
            hist[h].append((g["date"], g["home_pts"], g["away_pts"]))
            hist[a].append((g["date"], g["away_pts"], g["home_pts"]))
    out = df.merge(pd.DataFrame(feats), on="id")
    out["neutral"] = out["neutral"].astype(int)
    out["conf_game"] = out["conf_game"].astype(int)
    # market-implied home margin (CFBD spread is negative when home is favored)
    out["line_margin"] = -out["line_home_spread"]
    return out, dict(rating)


FEATURES = ["rating_diff", "neutral", "conf_game", "h_pf", "h_pa", "a_pf", "a_pa",
            "h_games", "a_games", "rest_diff", "post", "exp_total"]
LINE_FEATURES = ["line_margin", "line_total"]


def feature_cols(use_line):
    """use_line=True lets the model see the market spread/total as inputs, so it can learn
    when the market is right (injuries, QB news) and when its own ratings add value."""
    return FEATURES + LINE_FEATURES if use_line else FEATURES


def fit_models(train, cols):
    y_margin = train["home_pts"] - train["away_pts"]
    y_total = train["home_pts"] + train["away_pts"]
    kw = dict(max_iter=250, max_depth=3, learning_rate=0.04, min_samples_leaf=30,
              l2_regularization=1.0, random_state=7)
    mm = HistGradientBoostingRegressor(**kw).fit(train[cols], y_margin)
    mt = HistGradientBoostingRegressor(**kw).fit(train[cols], y_total)
    return mm, mt


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ------------------------------------------------------------------ backtest
def run_backtest(df, test_season, power4_only=True, use_line=False):
    cols = feature_cols(use_line)
    feat, _ = build_features(df)
    done = feat[feat["completed"] & feat["home_pts"].notna()]
    if power4_only:
        mask = [is_power4(r.home_conf, r.home) or is_power4(r.away_conf, r.away)
                for r in done.itertuples()]
        scope = done[mask]
    else:
        scope = done
    train = done[done["season"] < test_season]          # train on ALL earlier games
    test = scope[scope["season"] == test_season]
    if len(train) < 200 or test.empty:
        sys.exit("Not enough data for that split.")
    mm, mt = fit_models(train, cols)
    pm, pt = mm.predict(test[cols]), mt.predict(test[cols])
    am, at = test["home_pts"] - test["away_pts"], test["home_pts"] + test["away_pts"]
    res = {
        "games": len(test),
        "margin_MAE": float(np.mean(np.abs(pm - am))),
        "total_MAE": float(np.mean(np.abs(pt - at))),
        "straight_up_acc": float(np.mean(np.sign(pm) == np.sign(am))),
    }
    sd = float(np.std(am - pm))
    res["margin_resid_sd"] = sd
    p = np.array([norm_cdf(m / sd) for m in pm])
    res["brier"] = float(np.mean((p - (am > 0)) ** 2))
    has = test["line_home_spread"].notna().values
    if has.sum() > 20:
        line_margin = -test["line_home_spread"].values[has]   # home margin implied by line
        res["line_games"] = int(has.sum())
        res["line_margin_MAE"] = float(np.mean(np.abs(line_margin - am.values[has])))
        res["model_margin_MAE_same_games"] = float(np.mean(np.abs(pm[has] - am.values[has])))
        res["line_straight_up_acc"] = float(np.mean(np.sign(line_margin) == np.sign(am.values[has])))
        edge = pm[has] - line_margin
        graded = (am.values[has] - line_margin) != 0
        bet_home = edge > 0
        won = np.where(bet_home, am.values[has] > line_margin, am.values[has] < line_margin)
        sel = graded & (np.abs(edge) > 0)
        res["ats_pct"] = float(np.mean(won[sel]))
        res["ats_bets"] = int(sel.sum())
    ht = test["line_total"].notna().values
    if ht.sum() > 20:
        at_h, pt_h, lt = at.values[ht], pt[ht], test["line_total"].values[ht]
        res["total_games_with_line"] = int(ht.sum())
        res["line_total_MAE"] = float(np.mean(np.abs(lt - at_h)))
        res["model_total_MAE_same_games"] = float(np.mean(np.abs(pt_h - at_h)))
        edge_t = pt_h - lt
        graded_t = (at_h != lt) & (edge_t != 0)
        won_t = np.where(edge_t > 0, at_h > lt, at_h < lt)
        res["ou_pct"] = float(np.mean(won_t[graded_t]))
        res["ou_bets"] = int(graded_t.sum())
        big = graded_t & (np.abs(edge_t) >= 3)
        if big.sum() >= 20:
            res["ou_pct_edge_3plus"] = float(np.mean(won_t[big]))
            res["ou_bets_edge_3plus"] = int(big.sum())
    return res


# ------------------------------------------------------------------- predict
def _s(x):
    return x if isinstance(x, str) else None


def _write_json(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)


def update_log_and_record(feat, preds, log_path, record_path, now, season, keep_recent=40):
    """Remember the last pre-kickoff prediction for every game, then grade finished games.
    Grading uses the market line recorded when the pick was logged (not a later closing line)."""
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    for p in preds:
        if pd.Timestamp(p["date"]) > now:           # never overwrite a pick once the game has started
            log[str(p["id"])] = {**p, "logged_at": now.isoformat()}
    done = feat[feat["completed"] & feat["home_pts"].notna()].drop_duplicates("id").set_index("id")
    graded = []
    for gid, p in log.items():
        if p.get("season") != season or int(gid) not in done.index:
            continue
        r = done.loc[int(gid)]
        am, at = float(r["home_pts"] - r["away_pts"]), float(r["home_pts"] + r["away_pts"])
        pm = -float(p["spread_home"])
        item = dict(id=int(gid), date=p["date"], home=p["home"], away=p["away"],
                    home_pts=int(r["home_pts"]), away_pts=int(r["away_pts"]),
                    pred_margin=pm, pred_total=float(p["total"]),
                    market_spread_home=p.get("market_spread_home"), market_total=p.get("market_total"),
                    su=None, ats=None, ou=None)
        if am != 0 and pm != 0:
            item["su"] = bool((pm > 0) == (am > 0))
        ms = p.get("market_spread_home")
        if ms is not None:
            mm = -float(ms)
            edge = pm - mm
            if edge != 0 and am != mm:
                item["ats"] = bool((am > mm) if edge > 0 else (am < mm))
        mt = p.get("market_total")
        if mt is not None:
            e = float(p["total"]) - float(mt)
            if e != 0 and at != float(mt):
                item["ou"] = bool((at > float(mt)) if e > 0 else (at < float(mt)))
        graded.append(item)

    def rec(key):
        vals = [g[key] for g in graded if g[key] is not None]
        return dict(wins=int(sum(vals)), losses=int(len(vals) - sum(vals)))

    summary = None
    if graded:
        with_mkt = [g for g in graded if g["market_spread_home"] is not None]
        actual = lambda g: g["home_pts"] - g["away_pts"]
        summary = dict(
            games=len(graded), straight_up=rec("su"), vs_spread=rec("ats"), over_under=rec("ou"),
            margin_mae_model=float(np.mean([abs(g["pred_margin"] - actual(g)) for g in graded])),
            margin_mae_market=float(np.mean([abs(-g["market_spread_home"] - actual(g)) for g in with_mkt])) if with_mkt else None,
        )
    graded.sort(key=lambda g: g["date"], reverse=True)
    _write_json(log_path, log)
    _write_json(record_path, dict(generated_at=now.isoformat(), season=season,
                                  summary=summary, recent=graded[:keep_recent]))
    print(f"Graded {len(graded)} finished games for {season}.")


def run_predict(df, season, out_path, power4_only=True, use_line=True,
                log_path=None, record_path=None, now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    cols = feature_cols(use_line)
    feat, ratings = build_features(df)
    done = feat[feat["completed"] & feat["home_pts"].notna()]
    upcoming = feat[(feat["season"] == season) & (~feat["completed"])]
    if power4_only and len(upcoming):
        mask = [is_power4(r.home_conf, r.home) or is_power4(r.away_conf, r.away)
                for r in upcoming.itertuples()]
        upcoming = upcoming[mask]
    preds = []
    if upcoming.empty:
        print(f"No upcoming games found for {season}.")
    else:
        mm, mt = fit_models(done, cols)
        # in-sample residual SD is optimistic; floor it at the out-of-sample level seen in backtests
        sd = max(float(np.std((done["home_pts"] - done["away_pts"]) - mm.predict(done[cols]))), 12.0)
        for r, pm, pt in zip(upcoming.itertuples(), mm.predict(upcoming[cols]), mt.predict(upcoming[cols])):
            p_home = norm_cdf(pm / sd)
            preds.append(dict(
                id=int(r.id), season=int(r.season),
                week=None if pd.isna(r.week) else int(r.week),
                date=r.date.isoformat(), home=r.home, away=r.away,
                home_conf=_s(r.home_conf), away_conf=_s(r.away_conf),
                neutral=bool(r.neutral), season_type=r.season_type, notes=_s(r.notes),
                pick=r.home if pm >= 0 else r.away,
                home_win_prob=round(100 * p_home, 1),
                spread_home=round(-pm * 2) / 2,        # sportsbook convention: negative = home favored
                total=round(pt * 2) / 2,
                market_spread_home=None if pd.isna(r.line_home_spread) else float(r.line_home_spread),
                market_total=None if pd.isna(r.line_total) else float(r.line_total),
            ))
    _write_json(out_path, dict(generated_at=now.isoformat(), season=season, games=preds))
    print(f"Wrote {len(preds)} predictions to {out_path}")
    if log_path and record_path:
        update_log_and_record(feat, preds, log_path, record_path, now, season)
    return preds


# ---------------------------------------------------------------------- demo
def synthetic_league(seasons=range(2019, 2027), n_teams=60, seed=3, last_done_week=10, confs=None):
    """Fake league with known team strength so we can confirm the pipeline learns it."""
    rng = np.random.default_rng(seed)
    teams = [f"Team{i:02d}" for i in range(n_teams)]
    confs = confs or ["SEC", "Big Ten", "Big 12", "ACC"]
    conf = {t: confs[i % len(confs)] for i, t in enumerate(teams)}
    strength = {t: rng.normal(0, 9) for t in teams}
    games, lines, gid = [], [], 1
    for yr in seasons:
        for t in teams:
            strength[t] = 0.8 * strength[t] + rng.normal(0, 3)
        for wk in range(1, 13):
            order = rng.permutation(teams)
            for i in range(0, n_teams, 2):
                h, a = order[i], order[i + 1]
                m = strength[h] - strength[a] + 2.5 + rng.normal(0, 13)
                tot = 54 + rng.normal(0, 10)
                done = not (yr == seasons[-1] and wk > last_done_week)
                date = datetime(yr, 9, 1) + pd.Timedelta(days=7 * wk)
                games.append(dict(id=gid, season=yr, week=wk, seasonType="regular",
                                  startDate=date.strftime("%Y-%m-%dT18:00:00.000Z"),
                                  neutralSite=False, conferenceGame=conf[h] == conf[a],
                                  homeTeam=h, awayTeam=a, homeConference=conf[h], awayConference=conf[a],
                                  homePoints=int(max(0, round((tot + m) / 2))) if done else None,
                                  awayPoints=int(max(0, round((tot - m) / 2))) if done else None,
                                  completed=done))
                # fake market: knows true strength (so it's hard to beat), with some noise
                lines.append(dict(id=gid, lines=[dict(spread=round(-(strength[h] - strength[a] + 2.5) + rng.normal(0, 1.5), 1),
                                                      overUnder=round(54 + rng.normal(0, 2), 1))]))
                gid += 1
    return games, lines


def cmd_demo(a):
    global DATA
    DATA = "demo_data"
    os.makedirs(DATA, exist_ok=True)
    g, l = synthetic_league()
    json.dump(g, open(f"{DATA}/games_demo.json", "w"))
    json.dump(l, open(f"{DATA}/lines_demo.json", "w"))
    df = load_all()
    for use_line in (False, True):
        print(f"== Backtest on synthetic 2025 season ({'WITH line' if use_line else 'ratings only'}) ==")
        for k, v in run_backtest(df, 2025, use_line=use_line).items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print("== Predict synthetic 2026 upcoming games ==")
    preds = run_predict(df, 2026, "demo_predictions.json", now=pd.Timestamp("2026-11-01", tz="UTC"))
    print(json.dumps(preds[0], indent=2))


# ----------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--start", type=int, default=2015); f.add_argument("--end", type=int, default=current_season())
    f.add_argument("--current", action="store_true", help="only the in-progress season")
    sub.add_parser("teams")
    pf = sub.add_parser("playoff"); pf.add_argument("--sims", type=int, default=10000)
    u = sub.add_parser("update"); u.add_argument("--history-start", type=int, default=2018)
    sub.add_parser("history-files")
    b = sub.add_parser("backtest"); b.add_argument("--test-season", type=int, required=True); b.add_argument("--all-fbs", action="store_true")
    p = sub.add_parser("predict"); p.add_argument("--season", default="auto"); p.add_argument("--out", default=f"{DOCS}/predictions.json"); p.add_argument("--all-fbs", action="store_true")
    p.add_argument("--no-line", action="store_true", help="ignore the betting line; ratings-only model")
    p.add_argument("--log", default=None, help="prediction log path (enables grading)"); p.add_argument("--record", default=None)
    sub.add_parser("demo")
    a = ap.parse_args()
    if a.cmd == "fetch":
        cmd_fetch(a)
    elif a.cmd == "teams":
        cmd_teams()
    elif a.cmd == "playoff":
        cmd_playoff(sims=a.sims)
    elif a.cmd == "update":
        cmd_update(a)
    elif a.cmd == "history-files":
        cmd_history_files(a)
    elif a.cmd == "backtest":
        df = load_all()
        for use_line in (False, True):
            print(f"\n=== {'WITH betting line as input' if use_line else 'RATINGS ONLY (no line)'} ===")
            for k, v in run_backtest(df, a.test_season, not a.all_fbs, use_line).items():
                print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    elif a.cmd == "predict":
        season = current_season() if a.season == "auto" else int(a.season)
        run_predict(load_all(), season, a.out, not a.all_fbs, not a.no_line, a.log, a.record)
    else:
        cmd_demo(a)


if __name__ == "__main__":
    main()
