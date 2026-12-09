"""Contexto del partido: clasificación, forma, forma casa/fuera, rendimiento contra rivales de nivel parecido y estilo.
Se calcula 'hacia delante' (solo con partidos anteriores) para poder probarlo en el backtest sin hacer trampa."""
from collections import defaultdict

import numpy as np
import pandas as pd

PRIOR_PPG, PRIOR_N = 1.4, 3  # puntos/partido medios: contrae a la media cuando hay pocos partidos
FEATS = ["f_puesto", "f_ppg", "f_forma", "f_forma_campo", "f_nivel", "f_xg"]


def _ppg(pts, n=None):
    p = pts if n is None else pts[-n:]
    return (sum(p) + PRIOR_PPG * PRIOR_N) / (len(p) + PRIOR_N)


class Season:
    """Estado de una temporada que se va actualizando partido a partido."""

    def __init__(self):
        self.games = defaultdict(list)  # equipo -> [dict]

    def table(self):
        rows = [(t, sum(g["pts"] for g in gs) / max(len(gs), 1), sum(g["gf"] - g["ga"] for g in gs)) for t, gs in self.games.items()]
        rows.sort(key=lambda r: (r[1], r[2]), reverse=True)
        return {r[0]: i + 1 for i, r in enumerate(rows)}

    @staticmethod
    def tier(rank, n):
        return 0 if rank <= n / 3 else 1 if rank <= 2 * n / 3 else 2  # 0 = tercio alto, 2 = tercio bajo

    def team(self, t, venue, ranks, n):
        gs = self.games.get(t, [])
        pts = [g["pts"] for g in gs]
        ven = [g["pts"] for g in gs if g["venue"] == venue]
        xg = [g["xgf"] - g["xga"] for g in gs]
        return {"rank": ranks.get(t, n / 2), "ppg": _ppg(pts), "forma": _ppg(pts, 5), "forma_campo": _ppg(ven, 5),
                "xg": float(np.mean(xg)) if xg else 0.0, "gs": gs}

    def vs_tier_games(self, t, venue, tier, ranks, n):
        return [g for g in self.games.get(t, []) if g["venue"] == venue and self.tier(ranks.get(g["opp"], n / 2), n) == tier]

    def add(self, r):
        hg, ag = r["FTHG"], r["FTAG"]
        hx, ax = r.get("HxG", np.nan), r.get("AxG", np.nan)
        hx, ax = (hg, ag) if pd.isna(hx) or pd.isna(ax) else (0.5 * hg + 0.5 * hx, 0.5 * ag + 0.5 * ax)
        ph = 3 if hg > ag else 1 if hg == ag else 0
        pa = 3 if ag > hg else 1 if hg == ag else 0
        self.games[r["HomeTeam"]].append({"venue": "H", "opp": r["AwayTeam"], "gf": hg, "ga": ag, "pts": ph, "xgf": hx, "xga": ax})
        self.games[r["AwayTeam"]].append({"venue": "A", "opp": r["HomeTeam"], "gf": ag, "ga": hg, "pts": pa, "xgf": ax, "xga": hx})


def match_features(S, home, away):
    ranks = S.table()
    n = max(len(ranks), 2)
    h, a = S.team(home, "H", ranks, n), S.team(away, "A", ranks, n)
    hv = _ppg([g["pts"] for g in S.vs_tier_games(home, "H", S.tier(a["rank"], n), ranks, n)])
    av = _ppg([g["pts"] for g in S.vs_tier_games(away, "A", S.tier(h["rank"], n), ranks, n)])
    return {"f_puesto": (a["rank"] - h["rank"]) / n, "f_ppg": h["ppg"] - a["ppg"], "f_forma": h["forma"] - a["forma"],
            "f_forma_campo": h["forma_campo"] - a["forma_campo"], "f_nivel": hv - av, "f_xg": h["xg"] - a["xg"]}


def build(df):
    """Rasgos de cada partido calculados solo con lo jugado antes en esa temporada."""
    out = []
    for _, g in df.groupby("Season", sort=True):
        S = Season()
        for idx, r in g.sort_values("Date").iterrows():
            out.append({"idx": idx, **match_features(S, r["HomeTeam"], r["AwayTeam"])})
            S.add(r)
    return pd.DataFrame(out).set_index("idx")


def context(df, home, away):
    """Tabla de contexto para mostrar en la app (temporada actual)."""
    cur = df[df["Season"] == df["Season"].max()] if "Season" in df else df
    S = Season()
    for _, r in cur.sort_values("Date").iterrows():
        S.add(r)
    ranks = S.table()
    n = max(len(ranks), 2)
    names = {0: "tercio alto", 1: "zona media", 2: "tercio bajo"}
    res = lambda lst: "".join("V" if g["pts"] == 3 else "E" if g["pts"] == 1 else "D" for g in lst) or "-"
    rows = {}
    for t, ven, opp in ((home, "H", away), (away, "A", home)):
        gs = S.games.get(t, [])
        vg = [g for g in gs if g["venue"] == ven]
        lvl = S.tier(ranks.get(opp, n / 2), n)
        vt = S.vs_tier_games(t, ven, lvl, ranks, n)
        rows[t] = {
            "Puesto": f'{ranks.get(t, "-")}º de {n}',
            "Puntos/partido": round(sum(g["pts"] for g in gs) / max(len(gs), 1), 2),
            "Forma (últ. 5)": res(gs[-5:]),
            "Puntos últ. 5": sum(g["pts"] for g in gs[-5:]),
            "Forma casa/fuera según hoy (últ. 5)": res(vg[-5:]),
            "Puntos/partido casa/fuera según hoy": round(sum(g["pts"] for g in vg) / max(len(vg), 1), 2),
            "Nivel del rival hoy": names[lvl],
            "Vs rivales de ese nivel (casa/fuera según hoy)": f"{len(vt)} PJ · {res(vt)}",
            "Pts/partido vs ese nivel": round(sum(g["pts"] for g in vt) / len(vt), 2) if vt else "-",
            "Goles vs ese nivel (favor-contra)":
                f"{np.mean([g['gf'] for g in vt]):.1f} - {np.mean([g['ga'] for g in vt]):.1f}" if vt else "-",
            "xG favor - contra por partido": f"{np.mean([g['xgf'] for g in gs]):.2f} - {np.mean([g['xga'] for g in gs]):.2f}" if gs else "-",
        }
    return pd.DataFrame(rows).astype(str).rename(columns={home: f"{home} (casa)", away: f"{away} (fuera)"})


# ---------- apuestas de «gran valor»: cuota alta con argumentos a favor ----------
# Las razones NO cambian la probabilidad (en el backtest no mejoraron a las cuotas): se muestran para decidir.
VALOR_PMIN, VALOR_PMAX, VALOR_MIN_RAZONES = 0.30, 0.62, 2


def _pts(gf, ga):
    return np.where(gf > ga, 3, np.where(gf == ga, 1, 0))


def razones(df, home, away, markets, sq_home=None, sq_away=None):
    """Selecciones con probabilidad media (cuota justa ≈1.6–3.3) y al menos 2 argumentos de la temporada actual:
    casa/fuera, racha, goles y córners/tarjetas de sus partidos, bajas del rival y goleadores en forma."""
    cur = df[df["Season"] == df["Season"].max()] if "Season" in df else df
    cur = cur.sort_values("Date")
    R = {k: [] for k in ("1", "2", "X", "over", "btts", "corn", "cards")}
    lg_corn = (cur["HC"] + cur["AC"]).mean() if "HC" in cur else np.nan
    lg_cards = (cur["HY"] + cur["AY"]).mean() if "HY" in cur else np.nan
    for team, side, rival_side, g, gf, ga, c, cr, y, yr, cond in (
            (home, "1", "2", cur[cur.HomeTeam == home], "FTHG", "FTAG", "HC", "AC", "HY", "AY", "en casa"),
            (away, "2", "1", cur[cur.AwayTeam == away], "FTAG", "FTHG", "AC", "HC", "AY", "HY", "fuera")):
        if len(g) >= 3:
            ppg = _pts(g[gf], g[ga]).mean()
            if ppg >= 2.0:
                R[side].append(f"{team} {cond}: {ppg:.1f} pts/partido ({len(g)} PJ)")
            elif ppg <= 0.9:
                R[rival_side].append(f"{team} {cond} solo hace {ppg:.1f} pts/partido")
            if g[ga].mean() >= 1.6:
                R[rival_side].append(f"{team} encaja {g[ga].mean():.1f} goles/partido {cond}")
            if (g[gf] == g[ga]).mean() >= 0.4:
                R["X"].append(f"{team} empata el {(g[gf] == g[ga]).mean():.0%} de sus partidos {cond}")
            o25 = (g[gf] + g[ga] > 2.5).mean()
            if o25 >= 0.6:
                R["over"].append(f"{o25:.0%} de los partidos de {team} {cond} con +2.5 goles")
            bt = ((g[gf] > 0) & (g[ga] > 0)).mean()
            if bt >= 0.6:
                R["btts"].append(f"marcan los dos en el {bt:.0%} de los partidos de {team} {cond}")
            if c in g and g[c].notna().sum() >= 3 and (g[c] + g[cr]).mean() >= 1.15 * lg_corn:
                R["corn"].append(f"partidos de {team} {cond}: {(g[c] + g[cr]).mean():.1f} córners (media liga {lg_corn:.1f})")
            if y in g and (g[y] + g[yr]).mean() >= 1.15 * lg_cards:
                R["cards"].append(f"partidos de {team} {cond}: {(g[y] + g[yr]).mean():.1f} amarillas (media liga {lg_cards:.1f})")
        last = cur[(cur.HomeTeam == team) | (cur.AwayTeam == team)].tail(5)
        if len(last) == 5:
            p5 = int(np.where(last.HomeTeam == team, _pts(last.FTHG, last.FTAG), _pts(last.FTAG, last.FTHG)).sum())
            if p5 >= 11:
                R[side].append(f"{team} en racha: {p5} de 15 puntos en los últimos 5")
            elif p5 <= 3:
                R[rival_side].append(f"{team} en mala racha: {p5} de 15 puntos en los últimos 5")
    for team, side, rival_side, sq in ((home, "1", "2", sq_home), (away, "2", "1", sq_away)):
        if sq is None or sq.empty:
            continue
        bajas = sq[sq["Lesión"] != ""]
        if len(bajas) >= 2:
            R[rival_side].append(f"{team} con {len(bajas)} bajas/dudas ({', '.join(bajas['Jugador'].head(3))})")
        top = sq[(sq["PJ"] >= 5) & (sq["Goles"] / sq["PJ"].clip(lower=1) >= 0.5) & (sq["Lesión"] == "")]
        if not top.empty:  # una sola razón por equipo, para no inflar el recuento con varios delanteros
            txt = f"{team} con goleadores en forma: " + ", ".join(f"{p.Jugador} {p.Goles} en {p.PJ}" for p in top.itertuples())
            R[side].append("JUG:" + txt)
            R["over"].append("JUG:" + txt)
    probs = {m["Mercado"]: m["Prob"] for m in markets}

    def linea(word):  # la línea de córners/tarjetas cuya probabilidad cae más cerca de una cuota ≈2
        c = [k for k in probs if k.startswith("Más de") and k.endswith(word) and VALOR_PMIN <= probs[k] <= VALOR_PMAX]
        return min(c, key=lambda k: abs(probs[k] - 0.48)) if c else None

    names = {"1": "1 (gana local)", "2": "2 (gana visitante)", "X": "X (empate)", "over": "Más de 2.5 goles",
             "btts": "Ambos marcan: Sí", "corn": linea("córners"), "cards": linea("amarillas")}
    out = []
    for k, rs in R.items():
        mk = names[k]
        juego = [x for x in rs if not x.startswith("JUG:")]  # exige algo del juego (casa/fuera, racha…), no solo jugadores
        if mk in probs and VALOR_PMIN <= probs[mk] <= VALOR_PMAX and len(rs) >= VALOR_MIN_RAZONES and juego:
            out.append({"Mercado": mk, "Prob": probs[mk], "Argumentos": len(rs),
                        "Por qué puede salir": " · ".join(x.removeprefix("JUG:") for x in rs)})
    return out
