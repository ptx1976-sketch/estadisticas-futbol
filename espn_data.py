"""Datos ESPN: partidos de la temporada en todas las competiciones (liga, copas, UEFA), estadísticas por partido
de equipos y jugadores (fueras de juego, paradas, posesión…) y marcadores en vivo."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from data import espn

# slug ESPN -> nombre. Ligas + copas + UEFA (los ids de equipo de ESPN son los mismos en todas)
COMPS = {
    "eng.1": "Premier League", "esp.1": "LaLiga", "ger.1": "Bundesliga", "ita.1": "Serie A", "fra.1": "Ligue 1",
    "ned.1": "Eredivisie", "por.1": "Primeira Liga", "tur.1": "Süper Lig", "bel.1": "Pro League (Bélgica)",
    "aut.1": "Bundesliga Austria", "nor.1": "Eliteserien", "swe.1": "Allsvenskan",
    "eng.2": "Championship", "esp.2": "LaLiga 2", "ger.2": "2. Bundesliga", "ita.2": "Serie B", "fra.2": "Ligue 2",
    "uefa.champions": "Champions League", "uefa.europa": "Europa League", "uefa.europa.conf": "Conference League",
    "esp.copa_del_rey": "Copa del Rey", "eng.fa": "FA Cup", "eng.league_cup": "Copa de la Liga (ING)",
    "ger.dfb_pokal": "DFB Pokal", "ita.coppa_italia": "Coppa Italia", "fra.coupe_de_france": "Copa de Francia",
    "ned.cup": "Copa (Países Bajos)", "por.taca.portugal": "Taça de Portugal",
}
FINAL = "post"


def _months(slug, atras=0):
    """Meses de la temporada actual de una competición (o desde `atras` años antes), hasta el mes que viene."""
    lg = espn(f"{slug}/scoreboard", 1800).get("leagues", [{}])[0]
    start = pd.Timestamp(lg.get("season", {}).get("startDate", pd.Timestamp.now() - pd.Timedelta(days=200))).tz_localize(None)
    end = pd.Timestamp.now() + pd.DateOffset(months=1)
    return pd.period_range(start - pd.DateOffset(years=atras), end, freq="M")


def _month_events(slug, m):
    past = m < pd.Timestamp.now().to_period("M")
    try:
        return espn(f"{slug}/scoreboard?dates={m:%Y%m}&limit=500", 30 * 86400 if past else 900).get("events", [])
    except Exception as e:
        print(f"[espn] {slug} {m}: {e}", flush=True)
        return []


def _stat(comp, name):
    v = next((s.get("displayValue") for s in comp.get("statistics", []) if s["name"] == name), None)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _am(x):
    """Cuota americana (+150 / -200) a decimal."""
    try:
        x = float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return np.nan
    return 1 + x / 100 if x > 0 else 1 + 100 / -x if x < 0 else np.nan


def dk_odds(c):
    """Cuotas de DraftKings que ESPN publica en el calendario (1X2 y la línea principal de goles)."""
    o = (c.get("odds") or [None])[0] or {}  # ESPN a veces manda [null]
    ml, tot = o.get("moneyline") or {}, o.get("total") or {}
    g = lambda d, k: _am((d.get(k) or {}).get("close", {}).get("odds"))
    return {"DK1": g(ml, "home"), "DKX": g(ml, "draw"), "DK2": g(ml, "away"),
            "DKOU": pd.to_numeric(o.get("overUnder"), errors="coerce"), "DKO": g(tot, "over"), "DKU": g(tot, "under")}


def event_row(e, slug):
    c = e["competitions"][0]
    t = {x["homeAway"]: x for x in c["competitors"]}
    h, a = t["home"], t["away"]
    cards = {}
    for d in c.get("details", []):
        txt = d.get("type", {}).get("text", "")
        k = "Y" if "Yellow" in txt else "R" if "Red" in txt else None
        if k:
            key = (d.get("team", {}).get("id"), k)
            cards[key] = cards.get(key, 0) + 1
    st = e["status"]["type"]
    hg, ag = pd.to_numeric(h.get("score"), errors="coerce"), pd.to_numeric(a.get("score"), errors="coerce")
    return {
        "id": e["id"], "slug": slug, "Competición": COMPS.get(slug, slug),
        "Date": pd.Timestamp(e["date"]).tz_convert("Europe/Madrid").tz_localize(None), "estado": st["state"],
        "HomeTeam": h["team"]["displayName"], "AwayTeam": a["team"]["displayName"],
        "home_id": h["team"]["id"], "away_id": a["team"]["id"],
        "FTHG": hg, "FTAG": ag, "FTR": "H" if hg > ag else "A" if hg < ag else "D",
        "HS": _stat(h, "totalShots"), "AS": _stat(a, "totalShots"),
        "HST": _stat(h, "shotsOnTarget"), "AST": _stat(a, "shotsOnTarget"),
        "HC": _stat(h, "wonCorners"), "AC": _stat(a, "wonCorners"),
        "HF": _stat(h, "foulsCommitted"), "AF": _stat(a, "foulsCommitted"),
        "HY": cards.get((h["team"]["id"], "Y"), 0), "AY": cards.get((a["team"]["id"], "Y"), 0),
        "HR": cards.get((h["team"]["id"], "R"), 0), "AR": cards.get((a["team"]["id"], "R"), 0),
        **dk_odds(c),
    }


def season(slug):
    """Todos los partidos de la temporada de una competición (jugados y próximos)."""
    # ESPN anuncia la temporada nueva meses antes de que empiece: si una liga aún no ha jugado, se añade la anterior
    for atras in (0, 1) if slug.endswith((".1", ".2")) else (0,):
        with ThreadPoolExecutor(8) as ex:
            evs = [e for lst in ex.map(lambda m: _month_events(slug, m), _months(slug, atras)) for e in lst]
        rows = {e["id"]: event_row(e, slug) for e in evs}
        if any(r["estado"] == FINAL for r in rows.values()):
            break
    if not rows:  # con columnas: quien la usa lee m.HomeTeam, m.home_id… sin comprobar si está vacía
        return pd.DataFrame(columns=["id", "slug", "Competición", "Date", "estado", "HomeTeam", "AwayTeam", "home_id", "away_id"])
    return pd.DataFrame(rows.values()).sort_values("Date").reset_index(drop=True)


def all_seasons(slugs=None):
    slugs = slugs or list(COMPS)
    with ThreadPoolExecutor(6) as ex:
        dfs = list(ex.map(lambda s: _safe(season, s), slugs))
    return pd.concat([d for d in dfs if d is not None and not d.empty], ignore_index=True)


# ---------- estadísticas por partido (boxscore) ----------
TEAM_STATS = {"totalShots": "Tiros", "shotsOnTarget": "Tiros a puerta", "wonCorners": "Córners",
              "foulsCommitted": "Faltas", "yellowCards": "Amarillas", "redCards": "Rojas",
              "offsides": "Fueras de juego", "saves": "Paradas", "possessionPct": "Posesión %",
              "blockedShots": "Tiros bloqueados", "totalTackles": "Entradas", "interceptions": "Intercepciones",
              "totalPasses": "Pases", "totalLongBalls": "Balones largos", "totalCrosses": "Centros"}
PLAYER_STATS = {"appearances": "PJ", "subIns": "Suplente", "totalGoals": "Goles", "goalAssists": "Asist",
                "totalShots": "Tiros", "shotsOnTarget": "A puerta", "yellowCards": "Amarillas", "redCards": "Rojas",
                "foulsCommitted": "Faltas", "foulsSuffered": "Faltas recibidas", "offsides": "Fueras de juego",
                "saves": "Paradas", "goalsConceded": "Goles encajados"}


def summary(slug, event_id, finished=True):
    return espn(f"{slug}/summary?event={event_id}", 365 * 86400 if finished else 120)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def match_detail(row, team_id):
    """(fila de equipo, filas de jugadores) de un partido jugado, vistas desde team_id."""
    s = summary(row["slug"], row["id"])
    home = row["home_id"] == team_id
    base = {"Fecha": row["Date"], "Competición": row["Competición"], "Condición": "Casa" if home else "Fuera",
            "Rival": row["AwayTeam"] if home else row["HomeTeam"]}
    gf, gc = (row["FTHG"], row["FTAG"]) if home else (row["FTAG"], row["FTHG"])
    team = {**base, "Resultado": "V" if gf > gc else "E" if gf == gc else "D", "Goles": gf, "Goles (rival)": gc}
    # primero las propias y después las del rival (ESPN las da en orden local/visitante)
    for t in sorted(s.get("boxscore", {}).get("teams", []), key=lambda t: t["team"]["id"] != team_id):
        suffix = "" if t["team"]["id"] == team_id else " (rival)"
        for st in t.get("statistics", []):
            if st["name"] in TEAM_STATS:
                team[TEAM_STATS[st["name"]] + suffix] = _f(st.get("displayValue"))
    players = []
    for r in s.get("rosters", []):
        if r["team"]["id"] != team_id:
            continue
        for p in r.get("roster", []):
            st = {x["name"]: x.get("value") for x in p.get("stats", [])}
            if not st.get("appearances"):
                continue
            players.append({**base, "Jugador": p["athlete"]["displayName"],
                            "Pos": p.get("position", {}).get("abbreviation", ""), "Titular": int(bool(p.get("starter"))),
                            **{v: st.get(k, 0) or 0 for k, v in PLAYER_STATS.items()}})
    return team, players


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        print(f"[espn] {fn.__name__}: {type(e).__name__}: {e}", flush=True)
        return None


def team_log(allm, team_id):
    """Historial de la temporada de un equipo en todas las competiciones: (partidos, jugadores por partido)."""
    m = allm[((allm.home_id == team_id) | (allm.away_id == team_id)) & (allm.estado == FINAL)]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: _safe(match_detail, r, team_id), [r for _, r in m.iterrows()]))
    res = [x for x in res if x]
    teams = pd.DataFrame([t for t, _ in res])
    players = pd.DataFrame([p for _, ps in res for p in ps])
    return (teams.sort_values("Fecha") if not teams.empty else teams), players


def team_summary(log):
    """Totales y medias por partido: General / Casa / Fuera."""
    num = log.select_dtypes("number")
    out = {}
    for cond in ("General", "Casa", "Fuera"):
        d = num if cond == "General" else num[log["Condición"] == cond]
        out[(cond, f"Total ({len(d)} PJ)")] = d.sum()
        out[(cond, "Media")] = d.mean()
    df = pd.DataFrame(out).round(2)
    pct = [i for i in df.index if "%" in i]
    df.loc[pct, [c for c in df.columns if c[1] != "Media"]] = np.nan  # sumar porcentajes no tiene sentido
    return df


def player_summary(pl):
    cols = list(PLAYER_STATS.values()) + ["Titular"]
    g = pl.groupby(["Jugador", "Pos"])[cols].sum().reset_index()
    for c in ("Goles", "Tiros", "A puerta", "Amarillas", "Faltas"):
        g[f"{c}/PJ"] = (g[c] / g["PJ"].clip(lower=1)).round(2)
    return g.sort_values(["PJ", "Goles"], ascending=False)


def style(log):
    """Perfil de juego aproximado a partir de las medias por partido (ESPN)."""
    m = log.select_dtypes("number").mean()
    g = lambda k: m.get(k, np.nan) if m.get(k, 0) else np.nan  # ESPN da 0 cuando no tiene el dato en algunas ligas
    pos, passes = g("Posesión %"), g("Pases")
    longs = g("Balones largos") / passes * 100 if passes else np.nan
    press = g("Entradas") + g("Intercepciones")
    rows = {
        "Posesión %": pos, "Pases por partido": passes, "% balones largos": longs, "Centros por partido": g("Centros"),
        "Tiros a favor / en contra": f'{g("Tiros"):.1f} / {g("Tiros (rival)"):.1f}',
        "A puerta a favor / en contra": f'{g("Tiros a puerta"):.1f} / {g("Tiros a puerta (rival)"):.1f}',
        "Goles a favor / en contra": f'{g("Goles"):.2f} / {g("Goles (rival)"):.2f}',
        "Entradas + intercepciones": press, "Fueras de juego": g("Fueras de juego"), "Faltas": g("Faltas"),
    }
    tags = []
    # shortcut: umbrales orientativos fijos, no comparados con la media de cada liga
    if pos >= 55:
        tags.append("domina el balón")
    elif pos <= 46:
        tags.append("cede el balón" + (" y es peligroso a la contra (transiciones)" if g("Goles") >= 1.3 else ""))
    if longs >= 15:
        tags.append("juego directo (muchos balones largos)")
    elif longs <= 9:
        tags.append("juego elaborado (pase corto)")
    if g("Centros") >= 20:
        tags.append("ataca mucho por bandas (centros)")
    if press >= 28:
        tags.append("defensa activa / presión (muchas recuperaciones)")
    if g("Goles (rival)") <= 0.9:
        tags.append("muy sólido atrás")
    elif g("Goles (rival)") >= 1.7:
        tags.append("encaja mucho")
    if g("Goles") >= 2:
        tags.append("muy goleador")
    out = pd.Series({k: ("-" if pd.isna(v) else f"{v:.1f}") if isinstance(v, float) else v for k, v in rows.items()}, dtype=str)
    return out, tags


# ---------- en vivo ----------
def today(slug, ttl=20):
    try:
        return espn(f"{slug}/scoreboard", ttl).get("events", [])
    except Exception as e:
        print(f"[espn] en vivo {slug}: {e}", flush=True)
        return []


def live_board(slugs, ttl=20):
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda s: [(s, e) for e in today(s, ttl)], slugs))
    return [x for lst in res for x in lst]
