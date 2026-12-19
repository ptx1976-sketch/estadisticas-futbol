"""Fuente paralela: pronósticos de statarea.com (su TIP, sus % y los votos de sus usuarios). robots.txt: Allow /.
Si la web no responde, devuelve vacío y la app sigue sin esta comparativa."""
import re
from urllib.parse import unquote

import pandas as pd

import data

URL = "https://www.statarea.com/predictions/date/{:%Y-%m-%d}/competition"
COEF = ["1", "X", "2", "HT1", "HTX", "HT2", "+1.5", "+2.5", "+3.5", "BTS", "OTS"]
_txt = lambda s: re.sub(r"<[^>]+>", "", s).replace("&nbsp;", " ").strip()


def parse(html):
    """HTML de una página de statarea -> un partido por fila. Horas en GMT (como las da la web)."""
    rows = []
    for comp in html.split("<div class='competition'")[1:]:
        m = re.search(r"standings/competition/([^'\"]+)", comp)
        cname = unquote(m.group(1)).replace("+", " ") if m else ""
        for blk in comp.split("<div class='match' id=")[1:]:
            fecha = re.search(r"class='marker'>&nbsp;</div>(\d{4}-\d{2}-\d{2} \d{2}:\d{2})", blk)
            host = re.search(r"class='hostteam'><div class='goals'>([^<]*)</div><div class='name'><a[^>]*>([^<]+)</a>", blk)
            guest = re.search(r"class='guestteam'><div class='goals'>([^<]*)</div><div class='name'><a[^>]*>([^<]+)</a>", blk)
            if not (fecha and host and guest):
                continue
            tip = re.search(r"class='tip'><div class='ownheader'>TIP</div><div class='value'>(.*?)</div></div>", blk)
            coefs = re.findall(r"<div class='value [a-z]+\d*'>(\d+)</div>", blk.split("class='userrow'")[0])
            votos = {k: int(v) for k, v in re.findall(r"class='vote(1|X|2)'><div class='button[^']*'><div>&nbsp;</div></div><div class='value'>(\d+)", blk)}
            g = lambda s: pd.to_numeric(s, errors="coerce")
            r = {"Competición SA": cname, "GMT": pd.Timestamp(fecha.group(1)), "Local SA": host.group(2).strip(),
                 "Visitante SA": guest.group(2).strip(), "Goles L": g(host.group(1)), "Goles V": g(guest.group(1)),
                 "TIP": _txt(tip.group(1)) if tip else "", **{f"v{k}": votos.get(k, 0) for k in "1X2"}}
            if len(coefs) == len(COEF):
                r.update({f"SA {k}": int(v) / 100 for k, v in zip(COEF, coefs)})
            rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:  # hora de Madrid (CET/CEST) para emparejar con ESPN
        df["Madrid"] = df["GMT"].dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.tz_localize(None)
    return df


def dia(fecha, ttl=3 * 3600):
    try:
        return parse(data.fetch(URL.format(pd.Timestamp(fecha)), ttl).decode("utf-8", "ignore"))
    except Exception as e:  # web caída o bloqueada desde la nube: sin comparativa
        print(f"[statarea] {pd.Timestamp(fecha):%Y-%m-%d}: {e}", flush=True)
        return pd.DataFrame()


def emparejar(sa, ko, home, away):
    """Fila de statarea del partido o None (nunca adivina): misma hora ±3 h, un nombre casi igual (≥0,9) y el otro
    parecido (≥0,5, p. ej. «FC Cologne»/«FC Koln»)."""
    if sa is None or sa.empty:
        return None
    c = sa[(sa["Madrid"] - ko).abs() <= pd.Timedelta(hours=3)]
    best, score = None, 0
    for _, r in c.iterrows():
        s = sorted((data._sim(home, r["Local SA"]), data._sim(away, r["Visitante SA"])))
        if s[0] >= 0.5 and s[1] >= 0.9 and sum(s) > score:
            best, score = r, sum(s)
    return best


def probs(r):
    """Probabilidades de statarea por mercado, con los nombres de mercado de la app."""
    if r is None or "SA 1" not in r or pd.isna(r.get("SA 1")):
        return {}
    return {"1 (gana local)": r["SA 1"], "X (empate)": r["SA X"], "2 (gana visitante)": r["SA 2"],
            "1X (doble oportunidad)": r["SA 1"] + r["SA X"], "X2 (doble oportunidad)": r["SA X"] + r["SA 2"],
            "Más de 1.5 goles": r["SA +1.5"], "Menos de 1.5 goles": 1 - r["SA +1.5"],
            "Más de 2.5 goles": r["SA +2.5"], "Menos de 2.5 goles": 1 - r["SA +2.5"],
            "Más de 3.5 goles": r["SA +3.5"], "Menos de 3.5 goles": 1 - r["SA +3.5"],
            "Ambos marcan: Sí": r["SA BTS"], "Ambos marcan: No": r["SA OTS"]}


def votos(r):
    """Reparto de votos de los usuarios (tipsters) en 1X2: {mercado: %} y total."""
    if r is None:
        return {}, 0
    n = int(r["v1"] + r["vX"] + r["v2"])
    if not n:
        return {}, 0
    return {"1 (gana local)": r["v1"] / n, "X (empate)": r["vX"] / n, "2 (gana visitante)": r["v2"] / n}, n
