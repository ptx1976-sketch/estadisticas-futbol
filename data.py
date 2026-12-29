"""Descarga y caché de datos gratuitos: football-data.co.uk (resultados, stats, xG, cuotas) y ESPN (plantillas, lesiones, alineaciones)."""
import hashlib, io, json, os, threading, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

CACHE = Path(__file__).parent / "cache"
CACHE.mkdir(exist_ok=True)
MAX_TTL = 365 * 86400  # el TTL más largo (fichas de partidos terminados): lo más viejo ya no se reutiliza


def limpiar_cache(ahora=None):
    """Borra lo que ninguna petición va a reutilizar: copias de más de MAX_TTL (+1 mes) y temporales huérfanos."""
    ahora = ahora or time.time()
    borrados = 0
    for f in CACHE.iterdir():
        edad = ahora - f.stat().st_mtime
        if edad > MAX_TTL + 30 * 86400 or (f.suffix == ".tmp" and edad > 3600):
            f.unlink(missing_ok=True)
            borrados += 1
    return borrados


limpiar_cache()

# código football-data -> (nombre, slug ESPN)
LEAGUES = {
    "E0": ("Premier League", "eng.1"),
    "SP1": ("LaLiga", "esp.1"),
    "D1": ("Bundesliga", "ger.1"),
    "I1": ("Serie A", "ita.1"),
    "F1": ("Ligue 1", "fra.1"),
    "N1": ("Eredivisie", "ned.1"),
    "P1": ("Primeira Liga", "por.1"),
    "T1": ("Süper Lig", "tur.1"),
    "B1": ("Pro League (Bélgica)", "bel.1"),
    # segundas divisiones con todas las estadísticas, xG y cuotas
    "E1": ("Championship", "eng.2"),
    "SP2": ("LaLiga 2", "esp.2"),
    "D2": ("2. Bundesliga", "ger.2"),
    "I2": ("Serie B", "ita.2"),
    "F2": ("Ligue 2", "fra.2"),
}
# sin estadísticas en football-data: se modelan con datos de ESPN (sin cuotas)
ESPN_ONLY = {"aut.1": "Bundesliga Austria", "nor.1": "Eliteserien", "swe.1": "Allsvenskan"}
SEASONS = ("2425", "2526", "2627")  # la actual es la última
FD = "https://www.football-data.co.uk"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer"


SEED = Path(__file__).parent / "seed"  # temporadas cerradas incluidas en el repo: no cambian


def fetch(url, ttl):
    """GET con caché en disco; si la red falla, devuelve la copia vieja."""
    name = hashlib.md5(url.encode()).hexdigest()
    if (SEED / name).exists():
        return (SEED / name).read_bytes()
    f = CACHE / name
    if f.exists() and time.time() - f.stat().st_mtime < ttl:
        return f.read_bytes()
    t = time.time()
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "stats-app/1.0"})
        r.raise_for_status()
        tmp = f.with_name(f"{name}.{threading.get_ident()}.tmp")  # escritura atómica: un corte no deja la caché a medias
        tmp.write_bytes(r.content)
        try:
            os.replace(tmp, f)
        except OSError:  # Windows: otro hilo lo tiene abierto; la copia que gana vale igual
            tmp.unlink(missing_ok=True)
        return r.content
    except requests.RequestException as e:
        print(f"[fetch] ERROR {url}: {e}", flush=True)
        if f.exists():
            return f.read_bytes()
        raise
    finally:
        if time.time() - t > 3:  # aparece en los registros de Streamlit Cloud
            print(f"[fetch] lento {time.time() - t:.1f}s {url}", flush=True)


def _csv(url, ttl):
    df = pd.read_csv(io.BytesIO(fetch(url, ttl)), encoding="utf-8-sig", on_bad_lines="skip")
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.copy()


def results(div):
    """Partidos jugados de las últimas temporadas de una liga."""
    def one(s):
        try:
            return _csv(f"{FD}/mmz4281/{s}/{div}.csv", 6 * 3600 if s == SEASONS[-1] else 30 * 86400).assign(Season=s)
        except Exception as e:
            print(f"[results] {div} {s}: {e}", flush=True)
            return None
    with ThreadPoolExecutor(3) as ex:
        parts = [d for d in ex.map(one, SEASONS) if d is not None]
    df = pd.concat(parts, ignore_index=True)
    return df.dropna(subset=["FTHG", "FTAG"]).sort_values("Date").reset_index(drop=True)


def fixtures():
    """Próximos partidos (pocos días vista) con cuotas medias del mercado."""
    df = _csv(f"{FD}/fixtures.csv", 3 * 3600)
    return df[df["Div"].isin(LEAGUES)].sort_values(["Date", "Time"]).reset_index(drop=True)


def espn(path, ttl=3600):
    return json.loads(fetch(f"{ESPN}/{path}", ttl))


def _norm(x):
    return unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode().lower()


def _sim(a, b):
    a, b = _norm(a), _norm(b)
    return 1.0 if a in b or b in a else SequenceMatcher(None, a, b).ratio()


def espn_events(slug, d0, d1):
    """Eventos ESPN entre dos fechas (con margen de 1 día por zona horaria). ESPN no acepta rangos: un día por llamada."""
    ev = []
    for d in pd.date_range(d0 - pd.Timedelta(days=1), d1 + pd.Timedelta(days=1)):
        ev += espn(f"{slug}/scoreboard?dates={d:%Y%m%d}", 1800).get("events", [])
    return ev


def match_event(events, home, away, date):
    """Empareja un partido de football-data con su evento ESPN por fecha y parecido de ambos nombres."""
    best, score = None, 0.0
    for e in events:
        c = {x["homeAway"]: x["team"] for x in e["competitions"][0]["competitors"]}
        if abs((pd.Timestamp(e["date"]).tz_localize(None) - date).days) > 1:
            continue
        # media de ambos: basta con que un nombre coincida claramente (p. ej. "La Coruna" vs "Deportivo")
        s = (_sim(home, c["home"]["displayName"]) + _sim(away, c["away"]["displayName"])) / 2
        if s > score:
            best, score = e, s
    return best if score >= 0.6 else None


def _stat(p, name):
    for c in p.get("statistics", {}).get("splits", {}).get("categories", []):
        for s in c["stats"]:
            if s["name"] == name:
                return s.get("value") or 0
    return 0


def squad(slug, team_id):
    """Plantilla con estadísticas de temporada y lesiones."""
    rows = []
    for p in espn(f"{slug}/teams/{team_id}/roster", 6 * 3600).get("athletes", []):
        apps, subs = _stat(p, "appearances"), _stat(p, "subIns")
        inj = p.get("injuries") or []
        rows.append({
            "Jugador": p.get("displayName"),
            "Pos": p.get("position", {}).get("abbreviation", ""),
            "PJ": int(apps), "Titular": int(apps - subs),
            "Goles": int(_stat(p, "totalGoals")), "Asist": int(_stat(p, "goalAssists")),
            "Tiros": int(_stat(p, "totalShots")), "A puerta": int(_stat(p, "shotsOnTarget")),
            "Amarillas": int(_stat(p, "yellowCards")), "Rojas": int(_stat(p, "redCards")),
            "Faltas": int(_stat(p, "foulsCommitted")),
            "Lesión": inj[0].get("status", "Sí") if inj else "",
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Goles/PJ"] = (df["Goles"] / df["PJ"].clip(lower=1)).round(2)
    return df


def lineups(slug, event_id):
    """Alineaciones confirmadas (ESPN las publica ~1 h antes). None si aún no hay."""
    s = espn(f"{slug}/summary?event={event_id}", 600)
    out = {}
    for r in s.get("rosters", []):
        xi = [p["athlete"]["displayName"] for p in r.get("roster", []) if p.get("starter")]
        if xi:
            out[r["homeAway"]] = (r.get("formation", ""), xi)
    return out or None


def probable_xi(sq):
    """Estimación: portero y 10 de campo con más titularidades, sin lesionados."""
    ok = sq[sq["Lesión"] == ""].sort_values("Titular", ascending=False)
    gk = ok[ok["Pos"] == "G"].head(1)
    return pd.concat([gk, ok[ok["Pos"] != "G"].head(10)])


def name_map(espn_df, fd_df):
    """Nombre ESPN -> nombre football-data, votando con los partidos ya jugados (misma fecha ±1 día y mismo marcador)."""
    from collections import Counter, defaultdict
    votes = defaultdict(Counter)
    fd = fd_df[fd_df["Date"] >= espn_df["Date"].min() - pd.Timedelta(days=2)]
    for _, e in espn_df.iterrows():
        c = fd[((fd["Date"] - e["Date"].normalize()).abs() <= pd.Timedelta(days=1))
               & (fd["FTHG"] == e["FTHG"]) & (fd["FTAG"] == e["FTAG"])]
        if c.empty:
            continue
        s = c.apply(lambda r: _sim(e["HomeTeam"], r["HomeTeam"]) + _sim(e["AwayTeam"], r["AwayTeam"]), axis=1)
        if s.max() < 0.8:
            continue
        r = c.loc[s.idxmax()]
        votes[e["HomeTeam"]][r["HomeTeam"]] += 1
        votes[e["AwayTeam"]][r["AwayTeam"]] += 1
    out = {k: v.most_common(1)[0][0] for k, v in votes.items()}
    teams = set(fd_df["HomeTeam"])
    for t in set(espn_df["HomeTeam"]) | set(espn_df["AwayTeam"]):  # sin votos: el nombre más parecido
        out.setdefault(t, max(teams, key=lambda x: _sim(t, x)))
    return out
