#!/usr/bin/env python3
"""
Playoff odds and projected bracket (Monte Carlo), for the 12-team College Football Playoff.

Each simulation:
  1. plays out every remaining regular-season game (model margin + random noise)
  2. runs each conference's title game (the scheduled game if CFBD lists it, otherwise the
     top two in the conference standings)
  3. ranks teams with a committee proxy (model rating minus a penalty per loss)
  4. picks the field: the four Power 4 champions, the best-ranked Group of Six team, Notre Dame
     if it ranks in the top 12, then the best remaining teams until there are 12
  5. seeds straight by ranking (auto-bid teams ranked outside the top 12 sit at the bottom),
     top four get byes, first-round games are on the higher seed's campus, then the bracket is played

Known simplifications are listed in ASSUMPTIONS and shown on the website.
"""
import math, re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import cfb_predictor as c

LOSS_PEN = 3.0        # rating points subtracted per loss when ranking teams (committee proxy)
FIELD = 12
CFP_RE = re.compile(r"college football playoff|\bcfp\b", re.I)

ASSUMPTIONS = [
    "The committee ranking is approximated: model rating minus 3 points per loss. It is not calibrated against past committee rankings yet.",
    "Conference standings use conference win percentage with the team rating as the tiebreaker (head-to-head and other tiebreakers are not modeled).",
    "Unscheduled title games pair the top two teams in the standings. Power 4 title games are neutral site; other conferences' top seed hosts.",
    "The highest-ranked Group of Six team gets the automatic bid, whether or not it wins its conference.",
    "Playoff games after the first round are played at neutral sites with no re-seeding. First-round games are at the higher seed's campus.",
    "Injuries, quarterback changes and opt-outs are not modeled.",
]


def _s(x):
    return isinstance(x, str) and x != ""


def _phi(m):
    return 0.5 * (1 + np.vectorize(math.erf)(m / math.sqrt(2)))


def title_game_mask(cur):
    """Conference championship games: noted as a championship, or neutral-site same-conference games in December."""
    same = cur["home_conf"].notna() & (cur["home_conf"] == cur["away_conf"])
    note = cur["notes"].fillna("").astype(str).str.contains("championship", case=False)
    dec = (cur["date"].dt.month == 12) & (cur["neutral"].astype(int) == 1)
    return same & (note | dec)


def run(df, season, out_path, n_sims=10000, seed=2026):
    base = dict(generated_at=datetime.now(timezone.utc).isoformat(), season=season,
                n_sims=n_sims, assumptions=ASSUMPTIONS)

    # Once the committee's field is set, CFBD lists the real playoff games; the main predictions cover them.
    post = df[(df["season"] == season) & (df["season_type"] == "postseason")]
    if len(post) and post["notes"].fillna("").astype(str).str.contains(CFP_RE).any():
        c._write_json(out_path, dict(base, status="field_set", teams=[], seeds=[], bracket=None))
        print("Playoff field already set; skipping odds simulation.")
        return None

    feat, ratings = c.build_features(df)
    done = feat[feat["completed"] & feat["home_pts"].notna()]
    cur = feat[(feat["season"] == season) & (feat["season_type"] == "regular")].copy()
    if cur.empty:
        c._write_json(out_path, dict(base, status="no_data", teams=[], seeds=[], bracket=None))
        return None

    # ---- how rating gaps turn into expected margins (fit on recent completed games) ----
    rec = done[done["season"] >= season - 3]
    x = rec["rating_diff"].values.astype(float)
    y = (rec["home_pts"] - rec["away_pts"]).values.astype(float)
    slope, icpt = np.polyfit(x, y, 1)
    sd = float(np.clip((y - (slope * x + icpt)).std(), 13.0, 16.0))
    slope = float(np.clip(slope, 0.5, 1.5))

    # ---- teams, conferences, records ----
    team_conf = {}
    for r in cur.itertuples():
        if _s(r.home_conf):
            team_conf[r.home] = r.home_conf
        if _s(r.away_conf):
            team_conf[r.away] = r.away_conf
    teams = sorted(set(cur["home"]) | set(cur["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    rating = np.array([ratings.get(t, c.START_RATING) for t in teams], dtype=float)

    tmask = title_game_mask(cur)
    title, regular = cur[tmask], cur[~tmask]
    comp = regular[regular["completed"] & regular["home_pts"].notna()]
    rem = regular[~regular["completed"]]

    base_w, base_l = np.zeros(n, int), np.zeros(n, int)
    cw, cl = np.zeros(n, int), np.zeros(n, int)
    for r in comp.itertuples():
        if r.home_pts == r.away_pts:
            continue
        h, a = idx[r.home], idx[r.away]
        hw = r.home_pts > r.away_pts
        base_w[h if hw else a] += 1
        base_l[a if hw else h] += 1
        if _s(r.home_conf) and r.home_conf == r.away_conf:
            cw[h if hw else a] += 1
            cl[a if hw else h] += 1
    # title games already played count toward records, not toward standings
    for r in title[title["completed"] & title["home_pts"].notna()].itertuples():
        hw = r.home_pts > r.away_pts
        base_w[idx[r.home] if hw else idx[r.away]] += 1
        base_l[idx[r.away] if hw else idx[r.home]] += 1

    # ---- margin predictions for games still to play (model that sees the betting line) ----
    cols = c.feature_cols(True)
    mm, _ = c.fit_models(done, cols)
    pm_rem = mm.predict(rem[cols]) if len(rem) else np.array([])

    rng = np.random.default_rng(seed)
    S = n_sims
    W = np.tile(base_w, (S, 1)).astype(np.int16)
    L = np.tile(base_l, (S, 1)).astype(np.int16)
    CW = np.tile(cw, (S, 1)).astype(np.int16)
    CL = np.tile(cl, (S, 1)).astype(np.int16)
    for g, r in enumerate(rem.itertuples()):
        h, a = idx[r.home], idx[r.away]
        hw = (pm_rem[g] + sd * rng.standard_normal(S)) > 0
        W[:, h] += hw; L[:, h] += ~hw
        W[:, a] += ~hw; L[:, a] += hw
        if _s(r.home_conf) and r.home_conf == r.away_conf:
            CW[:, h] += hw; CL[:, h] += ~hw
            CW[:, a] += ~hw; CL[:, a] += hw

    # ---- conference title games ----
    members = {}
    for t, cf in team_conf.items():
        members.setdefault(cf, []).append(idx[t])
    p4_confs = [cf for cf in members if cf in c.POWER4]
    g6_confs = [cf for cf in members if cf not in c.POWER4 and not re.search("independ", cf, re.I)]
    champ = {}                  # conference -> champion team index in each simulation
    in_title = np.zeros(n)      # chance each team plays in its conference title game
    ar = np.arange(S)
    for cf, mem in members.items():
        if re.search("independ", cf, re.I) or len(mem) < 6:
            continue
        mem = np.array(mem)
        tg = title[title["home_conf"] == cf]
        if len(tg):
            r = tg.iloc[-1]
            h, a = idx[r["home"]], idx[r["away"]]
            in_title[h] = 1.0
            in_title[a] = 1.0
            if r["completed"] and pd.notna(r["home_pts"]):
                champ[cf] = np.full(S, h if r["home_pts"] > r["away_pts"] else a)
                continue                                   # result already in base records
            pm = float(mm.predict(pd.DataFrame([r[cols].astype(float)]))[0])
            hw = (pm + sd * rng.standard_normal(S)) > 0
            ch, lo = np.where(hw, h, a), np.where(hw, a, h)
        else:
            pct = CW[:, mem] / np.maximum(CW[:, mem] + CL[:, mem], 1)
            key = pct + rating[mem][None, :] * 1e-5
            top = np.argsort(-key, axis=1)[:, :2]
            t1, t2 = mem[top[:, 0]], mem[top[:, 1]]
            host = 0.0 if cf in c.POWER4 else c.HFA
            hw = (slope * (rating[t1] - rating[t2] + host) + (0 if cf in c.POWER4 else icpt)
                  + sd * rng.standard_normal(S)) > 0
            ch, lo = np.where(hw, t1, t2), np.where(hw, t2, t1)
            np.add.at(in_title, t1, 1.0 / S)
            np.add.at(in_title, t2, 1.0 / S)
        np.add.at(W, (ar, ch), 1)
        np.add.at(L, (ar, lo), 1)
        champ[cf] = ch

    # ---- ranking proxy and eligibility ----
    eligible = np.array([(t in team_conf) for t in teams])
    score = np.where(eligible[None, :], rating[None, :] - LOSS_PEN * L, -1e9)
    g6_idx = np.array([i for cf in g6_confs for i in members[cf]], dtype=int)
    nd = idx.get("Notre Dame")

    # ---- game win probabilities between any two teams ----
    M = slope * (rating[:, None] - rating[None, :])
    P_neu = _phi(M / sd)                                    # neutral site: row team beats column team
    P_home = _phi((M + slope * c.HFA + icpt) / sd)          # row team hosts

    # ---- selection + bracket simulation ----
    make, bye, qf, sf, fin, champ_w = (np.zeros(n) for _ in range(6))
    seed_sum = np.zeros(n)
    U = rng.random((S, 11))
    valid = 0
    for s in range(S):
        sc = score[s]
        order = np.argsort(-sc)
        rk = np.empty(n, int)
        rk[order] = np.arange(1, n + 1)
        autos = {int(champ[cf][s]) for cf in p4_confs if cf in champ}
        if len(g6_idx):
            autos.add(int(g6_idx[np.argmax(sc[g6_idx])]))
        if nd is not None and eligible[nd] and rk[nd] <= FIELD:
            autos.add(nd)
        field = list(autos)
        for t in order:
            if len(field) >= FIELD or sc[t] <= -1e8:
                break
            if t not in autos:
                field.append(int(t))
        if len(field) < FIELD:
            continue
        valid += 1
        field.sort(key=lambda t: ((t in autos and rk[t] > FIELD), rk[t]))   # far-down auto bids sit at the bottom
        for k, t in enumerate(field):
            make[t] += 1
            seed_sum[t] += k + 1
        for t in field[:4]:
            bye[t] += 1
        u = U[s]
        w1 = []                                            # first round: 5v12, 6v11, 7v10, 8v9, higher seed hosts
        for j, (hi, lo) in enumerate([(4, 11), (5, 10), (6, 9), (7, 8)]):
            a, b = field[hi], field[lo]
            w1.append(a if u[j] < P_home[a, b] else b)
        qw = []                                            # quarterfinals, no re-seeding
        for j, (a, b) in enumerate([(field[0], w1[3]), (field[1], w1[2]), (field[2], w1[1]), (field[3], w1[0])]):
            qf[a] += 1; qf[b] += 1
            qw.append(a if u[4 + j] < P_neu[a, b] else b)
        fw = []                                            # semifinals: pod 1 v pod 4, pod 2 v pod 3
        for j, (a, b) in enumerate([(qw[0], qw[3]), (qw[1], qw[2])]):
            sf[a] += 1; sf[b] += 1
            fw.append(a if u[8 + j] < P_neu[a, b] else b)
        fin[fw[0]] += 1; fin[fw[1]] += 1
        champ_w[fw[0] if u[10] < P_neu[fw[0], fw[1]] else fw[1]] += 1
    V = max(valid, 1)

    # ---- team table ----
    champ_counts = np.zeros(n)
    for arr in champ.values():
        champ_counts += np.bincount(arr, minlength=n) / S
    rows = []
    for i, t in enumerate(teams):
        if not eligible[i] or (make[i] / V < 0.001 and champ_counts[i] < 0.01):
            continue
        rows.append(dict(
            team=t, conf=team_conf.get(t), rating=round(float(rating[i]), 1),
            record=f"{base_w[i]}-{base_l[i]}",
            p_title_game=round(float(min(in_title[i], 1.0)), 3),
            p_conf_champ=round(float(champ_counts[i]), 3),
            p_playoff=round(float(make[i] / V), 3), p_bye=round(float(bye[i] / V), 3),
            p_quarterfinal=round(float(qf[i] / V), 3), p_semifinal=round(float(sf[i] / V), 3),
            p_final=round(float(fin[i] / V), 3), p_champion=round(float(champ_w[i] / V), 3),
            avg_seed=round(float(seed_sum[i] / make[i]), 1) if make[i] else None,
        ))
    rows.sort(key=lambda r: (-r["p_playoff"], -r["p_champion"]))
    rows = rows[:40]

    # ---- projected ("most likely") bracket: the 12 likeliest teams, ordered by average seed ----
    cand = sorted((i for i in range(n) if make[i]), key=lambda i: -make[i])[:FIELD]
    cand.sort(key=lambda i: seed_sum[i] / make[i])
    seeds = [dict(seed=k + 1, team=teams[i], p_make=round(float(make[i] / V), 3)) for k, i in enumerate(cand)]
    bracket = None
    if len(cand) == FIELD:
        def game(a, b, sa, sb, home=False):
            p = float((P_home if home else P_neu)[a, b])
            return dict(a=dict(team=teams[a], seed=sa), b=dict(team=teams[b], seed=sb), p_a=round(p, 3),
                        winner=teams[a] if p >= 0.5 else teams[b], _w=a if p >= 0.5 else b,
                        host=teams[a] if home else None)
        g1 = [game(cand[hi], cand[lo], hi + 1, lo + 1, True) for hi, lo in [(4, 11), (5, 10), (6, 9), (7, 8)]]
        w1 = [g["_w"] for g in g1]
        seed_of = {cand[k]: k + 1 for k in range(FIELD)}
        g2 = [game(cand[0], w1[3], 1, seed_of[w1[3]]), game(cand[1], w1[2], 2, seed_of[w1[2]]),
              game(cand[2], w1[1], 3, seed_of[w1[1]]), game(cand[3], w1[0], 4, seed_of[w1[0]])]
        w2 = [g["_w"] for g in g2]
        g3 = [game(w2[0], w2[3], seed_of[w2[0]], seed_of[w2[3]]), game(w2[1], w2[2], seed_of[w2[1]], seed_of[w2[2]])]
        w3 = [g["_w"] for g in g3]
        g4 = game(w3[0], w3[1], seed_of[w3[0]], seed_of[w3[1]])
        rounds = []
        for nm, gs in (("First round", g1), ("Quarterfinals", g2), ("Semifinals", g3), ("Championship", [g4])):
            rounds.append(dict(name=nm, games=[{k: v for k, v in g.items() if k != "_w"} for g in gs]))
        bracket = dict(rounds=rounds, champion=g4["winner"],
                       champion_p=round(float(P_neu[g4["_w"], w3[1] if g4["_w"] == w3[0] else w3[0]]), 3))

    c._write_json(out_path, dict(base, status="ok", sims_valid=valid, teams=rows, seeds=seeds, bracket=bracket))
    print(f"Wrote playoff odds for {len(rows)} teams to {out_path} ({valid} valid simulations).")
    return rows
