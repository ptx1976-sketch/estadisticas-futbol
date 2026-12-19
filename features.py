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


# ---------- «cuotas estrella»: cuota ≥ 1,50 con puntos a favor por factor ----------
# Los puntos NO cambian la probabilidad (en el backtest de contexto no mejoraron a las cuotas): son razones para decidir.
CUOTA_MIN, ESTRELLA_PMIN, ESTRELLA_MIN_PTS, CAT_MAX = 1.50, 0.28, 3, 3
CATS = ["Tendencia", "Clasificación", "Casa/fuera", "Goles", "Estilos", "Jugadores", "Tipsters"]
SOLIDA_PTS = 6  # «sólida»: ≥6 puntos netos, nada en contra y statarea (si hay dato) no la ve por debajo del 50 %
# una sola selección por grupo y partido (la más probable): así no salen a la vez «gana local» y «gana visitante»
GRUPO = {**dict.fromkeys(["1", "X", "2", "1X", "X2", "Hm", "Am", "H15", "A15"], "resultado"),
         **dict.fromkeys(["o25", "o35", "u25", "u15", "btts", "nobtts"], "goles"),
         "corn_o": "córners", "corn_u": "córners", "cards_o": "tarjetas", "cards_u": "tarjetas"}
TIP_KEY = {"1": "1", "X": "X", "2": "2", "1X": "1X", "X2": "X2"}
NOMBRES = {"1": "1 (gana local)", "X": "X (empate)", "2": "2 (gana visitante)", "1X": "1X (doble oportunidad)",
           "X2": "X2 (doble oportunidad)", "o25": "Más de 2.5 goles", "u25": "Menos de 2.5 goles",
           "o35": "Más de 3.5 goles", "u15": "Menos de 1.5 goles", "btts": "Ambos marcan: Sí", "nobtts": "Ambos marcan: No",
           "Hm": "Local marca", "Am": "Visitante marca", "H15": "Local +1.5 goles", "A15": "Visitante +1.5 goles"}
CONTRA = {"1": "2", "2": "1", "1X": "2", "X2": "1", "X": "12", "o25": "u25", "u25": "o25", "o35": "u25", "u15": "o25",
          "btts": "nobtts", "nobtts": "btts", "Hm": "nobtts", "Am": "nobtts", "H15": "u25", "A15": "u25",
          "corn_o": "corn_u", "corn_u": "corn_o", "cards_o": "cards_u", "cards_u": "cards_o"}


def _pts(gf, ga):
    return np.where(gf > ga, 3, np.where(gf == ga, 1, 0))


def _media(g, c):
    return g[c].mean() if c in g and g[c].notna().sum() >= 3 else np.nan


def estrellas(df, home, away, markets, sq_home=None, sq_away=None, sa=None):
    """Selecciones con cuota ≥ 1,50 (real si la hay, si no la justa) puntuadas por tendencia, clasificación, casa/fuera,
    goles a favor/contra, enfrentamiento de estilos (tiros, córners, faltas, xG), jugadores y tipsters (statarea: su %,
    su TIP y los votos de sus usuarios; sa = fila de statarea.emparejar o None). Puntos = a favor − en contra."""
    import statarea
    cur = (df[df["Season"] == df["Season"].max()] if "Season" in df else df).sort_values("Date")
    cur = cur[cur["FTHG"].notna()] if "FTHG" in cur else cur
    pts = defaultdict(lambda: dict.fromkeys(CATS, 0))
    why = defaultdict(list)

    def add(keys, cat, p, txt):
        for k in keys:
            pts[k][cat] = min(pts[k][cat] + p, CAT_MAX)
            why[k].append(txt)

    S = Season()
    for _, r in cur.iterrows():
        S.add(r)
    ranks = S.table()
    n = max(len(ranks), 2)
    lg = {c: pd.concat([cur[h], cur[a]]).mean() if h in cur else np.nan
          for c, h, a in (("tiros", "HST", "AST"), ("corn", "HC", "AC"), ("faltas", "HF", "AF"), ("am", "HY", "AY"))}
    lado = {}
    for team, rival, ven, cond, win, rwin, sc, s15, gf, ga, x, xr in (
            (home, away, "H", "en casa", ("1", "1X"), ("2", "X2"), "Hm", "H15", "FTHG", "FTAG", "H", "A"),
            (away, home, "A", "fuera", ("2", "X2"), ("1", "1X"), "Am", "A15", "FTAG", "FTHG", "A", "H")):
        g = cur[cur.HomeTeam == team] if ven == "H" else cur[cur.AwayTeam == team]
        todos = cur[(cur.HomeTeam == team) | (cur.AwayTeam == team)]
        lado[team] = (g, x, xr)
        # tendencia: últimos 5 partidos
        last = todos.tail(5)
        if len(last) == 5:
            p5 = int(np.where(last.HomeTeam == team, _pts(last.FTHG, last.FTAG), _pts(last.FTAG, last.FTHG)).sum())
            if p5 >= 9:
                add(win, "Tendencia", 2 if p5 >= 11 else 1, f"{team} en racha: {p5}/15 pts en los últimos 5")
            elif p5 <= 5:
                add(rwin, "Tendencia", 2 if p5 <= 3 else 1, f"{team} en mala racha: {p5}/15 pts en los últimos 5")
        # clasificación y rendimiento contra rivales de ese nivel
        if team in ranks and rival in ranks and len(todos) >= 5:
            r1, r2 = ranks[team], ranks[rival]
            if S.tier(r1, n) == 0 and S.tier(r2, n) == 2:
                add(win, "Clasificación", 2, f"{team} {r1}º contra el {r2}º (tercio alto vs tercio bajo)")
            elif r2 - r1 >= n / 3:
                add(win, "Clasificación", 1, f"{team} {r1}º, {r2 - r1} puestos por encima del rival")
            vt = S.vs_tier_games(team, ven, S.tier(r2, n), ranks, n)
            if len(vt) >= 3:
                p = np.mean([v["pts"] for v in vt])
                if p >= 2.0:
                    add(win, "Clasificación", 1, f"{team} {cond} vs rivales de ese nivel: {p:.1f} pts/partido")
                elif p <= 0.7:
                    add(rwin, "Clasificación", 1, f"{team} {cond} vs rivales de ese nivel: solo {p:.1f} pts/partido")
        if len(g) < 3:
            continue
        # casa / fuera
        ppg = _pts(g[gf], g[ga]).mean()
        if ppg >= 1.7:
            add(win, "Casa/fuera", 2 if ppg >= 2.0 else 1, f"{team} {cond}: {ppg:.1f} pts/partido ({len(g)} PJ)")
        elif ppg <= 0.9:
            add(rwin, "Casa/fuera", 2 if ppg <= 0.6 else 1, f"{team} {cond} solo hace {ppg:.1f} pts/partido")
        if (g[gf] == g[ga]).mean() >= 0.4:
            add(["X"], "Casa/fuera", 1, f"{team} empata el {(g[gf] == g[ga]).mean():.0%} de sus partidos {cond}")
        # goles a favor y en contra
        mf, mc = g[gf].mean(), g[ga].mean()
        if mf >= 1.8:
            add(list(win) + [sc, s15, "o25"], "Goles", 1, f"{team} marca {mf:.1f} goles/partido {cond}")
        elif mf <= 0.8:
            add([rwin[0], "u25", "nobtts"], "Goles", 1, f"{team} solo marca {mf:.1f} goles/partido {cond}")
        if mc >= 1.6:
            add([rwin[0], "o25", "btts", "Am" if ven == "H" else "Hm"], "Goles", 1, f"{team} encaja {mc:.1f} goles/partido {cond}")
        elif mc <= 0.8:
            add([win[1], "u25", "nobtts"], "Goles", 1, f"{team} solo encaja {mc:.1f} goles/partido {cond}")
        tot = g[gf] + g[ga]
        if (tot > 2.5).mean() >= 0.6:
            add(["o25", "o35"], "Goles", 1, f"{(tot > 2.5).mean():.0%} de los partidos de {team} {cond} con +2.5 goles")
        elif (tot < 2.5).mean() >= 0.65:
            add(["u25", "u15"], "Goles", 1, f"{(tot < 2.5).mean():.0%} de los partidos de {team} {cond} con -2.5 goles")
        bt = ((g[gf] > 0) & (g[ga] > 0)).mean()
        if bt >= 0.6:
            add(["btts"], "Goles", 1, f"marcan los dos en el {bt:.0%} de los partidos de {team} {cond}")
        elif bt <= 0.3:
            add(["nobtts"], "Goles", 1, f"solo marcan los dos en el {bt:.0%} de los partidos de {team} {cond}")

    # enfrentamiento de estilos (tiros a puerta, córners, faltas/tarjetas, xG) — aproximación sin formaciones tácticas
    if len(lado) == 2 and all(len(v[0]) >= 3 for v in lado.values()):
        (gh, xh, xa), (ga_, _, _) = lado[home], lado[away]
        st = lambda g, c: _media(g, c)
        ataque_h, conc_h = st(gh, f"{xh}ST"), st(gh, f"{xa}ST")
        ataque_a, conc_a = st(ga_, f"{xa}ST"), st(ga_, f"{xh}ST")
        L = lg["tiros"]
        for team, at, rconc, win, sc in ((home, ataque_h, conc_a, ("1", "1X"), "Hm"), (away, ataque_a, conc_h, ("2", "X2"), "Am")):
            if at >= 1.15 * L and rconc >= 1.1 * L:
                add(list(win) + [sc, "o25"], "Estilos", 2,
                    f"{team} genera {at:.1f} tiros a puerta y el rival concede {rconc:.1f} (media {L:.1f})")
        if ataque_h >= 1.1 * L and ataque_a >= 1.1 * L:
            add(["btts", "o25"], "Estilos", 1, f"dos equipos de ataque: {ataque_h:.1f} y {ataque_a:.1f} tiros a puerta/partido")
        if conc_h <= 0.85 * L and conc_a <= 0.85 * L:
            add(["u25", "nobtts", "X"], "Estilos", 1, f"dos defensas cerradas: conceden {conc_h:.1f} y {conc_a:.1f} tiros a puerta")
        if "HxG" in cur and gh["HxG"].notna().sum() >= 3 and ga_["AxG"].notna().sum() >= 3:
            dh, da = (gh.HxG - gh.AxG).mean(), (ga_.AxG - ga_.HxG).mean()
            if dh - da >= 0.8:
                add(["1", "1X"], "Estilos", 1, f"dominio por xG: {home} {dh:+.2f} en casa, {away} {da:+.2f} fuera")
            elif da - dh >= 0.8:
                add(["2", "X2"], "Estilos", 1, f"dominio por xG: {away} {da:+.2f} fuera, {home} {dh:+.2f} en casa")
        for key, c, word in (("corn", "C", "córners"), ("am", "Y", "amarillas")):
            mh, ma = (gh[f"H{c}"] + gh[f"A{c}"]).mean(), (ga_[f"H{c}"] + ga_[f"A{c}"]).mean()
            if pd.isna(lg[key]) or pd.isna(mh) or pd.isna(ma):
                continue
            base = 2 * lg[key]
            fh = (gh["HF"] + gh["AF"]).mean() if key == "am" and "HF" in gh else np.nan
            fa = (ga_["HF"] + ga_["AF"]).mean() if key == "am" and "HF" in ga_ else np.nan
            extra = f" · faltas {fh:.0f} y {fa:.0f}" if not pd.isna(fh) and not pd.isna(fa) else ""
            k = "corn" if key == "corn" else "cards"
            if mh >= 1.1 * base and ma >= 1.1 * base:
                add([f"{k}_o"], "Estilos", 2, f"partidos de los dos con muchos {word}: {mh:.1f} y {ma:.1f} (media {base:.1f}){extra}")
            elif mh <= 0.9 * base and ma <= 0.9 * base:
                add([f"{k}_u"], "Estilos", 2, f"partidos de los dos con pocos {word}: {mh:.1f} y {ma:.1f} (media {base:.1f})")

    # jugadores con más proyección (plantilla ESPN): goleadores, asistentes y tarjeteros
    for team, win, sc, s15, rwin, sq in ((home, ("1", "1X"), "Hm", "H15", ("2", "X2"), sq_home),
                                         (away, ("2", "X2"), "Am", "A15", ("1", "1X"), sq_away)):
        if sq is None or sq.empty:
            continue
        sano = sq[sq["Lesión"] == ""] if "Lesión" in sq else sq
        pj = sano["PJ"].clip(lower=1)
        top = sano[(sano["PJ"] >= 5) & (sano["Goles"] / pj >= 0.5)]
        if not top.empty:
            add([win[0], sc, s15, "o25"], "Jugadores", min(len(top), 2),
                f"{team} goleadores en forma: " + ", ".join(f"{p.Jugador} {p.Goles} en {p.PJ}" for p in top.head(3).itertuples()))
        if "Asist" in sano:
            asi = sano[(sano["PJ"] >= 5) & (sano["Asist"] / pj >= 0.3)]
            if not asi.empty:
                add([sc, s15], "Jugadores", 1, f"{team} asistentes: " + ", ".join(f"{p.Jugador} {p.Asist}" for p in asi.head(2).itertuples()))
        if "Amarillas" in sano:
            dur = sano[(sano["PJ"] >= 5) & (sano["Amarillas"] / pj >= 0.3)]
            if len(dur) >= 2:
                add(["cards_o"], "Jugadores", 1, f"{team} con {len(dur)} jugadores de mucha tarjeta ({', '.join(dur['Jugador'].head(3))})")
        bajas = sq[sq["Lesión"] != ""] if "Lesión" in sq else sq.iloc[:0]
        if len(bajas) >= 2:
            add(rwin, "Jugadores", 1, f"{team} con {len(bajas)} bajas/dudas ({', '.join(bajas['Jugador'].head(3))})")

    # tipsters y fuente paralela (statarea): sus probabilidades, su TIP y los votos de sus usuarios en 1X2
    sp, (vt, nv) = statarea.probs(sa), statarea.votos(sa)
    for k, mk in NOMBRES.items():
        if sp.get(mk, 0) >= 0.55:
            add([k], "Tipsters", 2 if sp[mk] >= 0.65 else 1, f"statarea le da un {sp[mk]:.0%}")
        if nv >= 10 and vt.get(mk, 0) >= 0.6:
            add([k], "Tipsters", 1, f"{vt[mk]:.0%} de {nv} tipsters de statarea votan esto")
    if sa is not None and TIP_KEY.get(sa.get("TIP")):
        add([TIP_KEY[sa["TIP"]]], "Tipsters", 1, f"TIP de statarea: {sa['TIP']}")

    probs = {m["Mercado"]: m["Prob"] for m in markets}
    cuotas = {m["Mercado"]: m.get("Cuota") for m in markets}
    cuota = lambda mk: cuotas.get(mk) or 1 / probs[mk]

    def linea(word, over):  # la línea de córners/tarjetas con cuota ≥ 1,50 más cercana al 50 %
        c = [k for k in probs if k.startswith("Más de" if over else "Menos de") and k.endswith(word)
             and probs[k] >= ESTRELLA_PMIN and cuota(k) >= CUOTA_MIN]
        return min(c, key=lambda k: abs(probs[k] - 0.5)) if c else None

    names = {**NOMBRES, "corn_o": linea("córners", True), "corn_u": linea("córners", False),
             "cards_o": linea("amarillas", True), "cards_u": linea("amarillas", False)}
    total = lambda k: sum(pts[k].values()) if k in pts else 0
    out = []
    for k, cats in pts.items():
        mk = names.get(k)
        if mk not in probs or probs[mk] < ESTRELLA_PMIN or cuota(mk) < CUOTA_MIN:
            continue
        contra = max(total(c) for c in CONTRA.get(k, "")) if k == "X" else total(CONTRA.get(k))
        neto = sum(cats.values()) - contra
        juego = [c for c in CATS if c != "Jugadores" and cats[c] > 0]
        if neto >= ESTRELLA_MIN_PTS and len([c for c in CATS if cats[c] > 0]) >= 2 and juego:
            spk = sp.get(mk)
            out.append({"_g": GRUPO.get(k, k), "Mercado": mk, "Prob": probs[mk], "Cuota": round(cuota(mk), 2), "Puntos": neto,
                        "En contra": contra, "Estrellas": "★" * min(5, (neto + 1) // 2),
                        "Sólida": neto >= SOLIDA_PTS and contra == 0 and (spk is None or spk >= 0.5),
                        "Statarea %": None if spk is None else round(spk * 100), **cats,
                        "Por qué puede salir": " · ".join(why[k])})
    mejor = {}
    for x in sorted(out, key=lambda x: -x["Prob"]):  # la más probable de cada grupo
        mejor.setdefault(x.pop("_g"), x)
    return sorted(mejor.values(), key=lambda x: (-x["Puntos"], -x["Prob"]))
