"""Tips gratuitos de Tipstrr (canal público de Telegram t.me/s/tipstrrtips): partido, apuesta y cuota.
Tipstrr registra el historial de cada tipster. Si el canal no responde, devuelve vacío."""
import html as H
import re

import pandas as pd

import data

URL = "https://t.me/s/tipstrrtips"
_PARTIDO = re.compile(r"^(.+?) v (.+?) \((.+?)\)\s*(\d{1,2}(?:[.:]\d{2})?\s*[ap]m)?", re.I)
_APUESTA = re.compile(r"^(.+?):\s*(\d+(?:\.\d+)?)")


def _texto(m):
    return H.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", m))).strip()


def parse(page):
    """Página del canal -> un tip por fila (partido, apuesta, cuota, hora del mensaje). Ignora combinadas y promos."""
    rows = []
    for blk in page.split('class="tgme_widget_message_wrap')[1:]:
        t = re.search(r'<div class="tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>', blk, re.S)
        d = re.search(r'<time datetime="([^"]+)"', blk)
        if not (t and d):
            continue
        lines = [x.strip() for x in _texto(t.group(1)).splitlines() if x.strip()]
        for k, ln in enumerate(lines[:-1]):
            p, a = _PARTIDO.match(ln), _APUESTA.match(lines[k + 1])
            if p and a and " v " in ln:
                rows.append({"Publicado": pd.Timestamp(d.group(1)).tz_convert("Europe/Madrid").tz_localize(None),
                             "Local T": p.group(1).strip(), "Visitante T": p.group(2).strip(), "Competición T": p.group(3),
                             "Apuesta": a.group(1).strip(), "Cuota T": float(a.group(2)),
                             "Texto": " ".join(lines[:2])[:300]})
                break
    return pd.DataFrame(rows)


def tips(ttl=3 * 3600):
    try:
        return parse(data.fetch(URL, ttl).decode("utf-8", "ignore"))
    except Exception as e:
        print(f"[tipstrr] {e}", flush=True)
        return pd.DataFrame()


def emparejar(tp, fecha, home, away):
    """Tip del partido (publicado hasta 2 días antes, los dos nombres parecidos) o None."""
    if tp is None or tp.empty:
        return None
    c = tp[(tp["Publicado"] <= fecha + pd.Timedelta(days=1)) & (tp["Publicado"] >= fecha - pd.Timedelta(days=2))]
    for _, r in c.iterrows():
        s = sorted((data._sim(home, r["Local T"]), data._sim(away, r["Visitante T"])))
        if s[0] >= 0.5 and s[1] >= 0.85:
            return r
    return None


def mercado(r):
    """Apuesta del tip -> nombre de mercado de la app (o None si no la reconocemos)."""
    a = r["Apuesta"].lower()
    if " and " in a:  # combinada dentro del partido (gana y ambos marcan…): no es un mercado de la app
        return None
    if re.search(r"\bwin\b", a):
        eq = re.split(r"\s+(?:to\s+)?win\b", a)[0]
        local = data._sim(eq, r["Local T"]) > data._sim(eq, r["Visitante T"])
        if "or draw" in a:
            return "1X (doble oportunidad)" if local else "X2 (doble oportunidad)"
        return "1 (gana local)" if local else "2 (gana visitante)"
    if a in ("draw", "the draw") or a.startswith("draw "):
        return "X (empate)"
    for k, mk in (("over 2.5", "Más de 2.5 goles"), ("under 2.5", "Menos de 2.5 goles"), ("over 1.5", "Más de 1.5 goles"),
                  ("over 3.5", "Más de 3.5 goles"), ("both teams to score", "Ambos marcan: Sí"), ("btts", "Ambos marcan: Sí")):
        if k in a:
            return mk
    return None


def acierto(mk, gh, ga):
    """¿Salió el mercado con este marcador? None si no sabemos evaluarlo."""
    t = gh + ga
    return {"1 (gana local)": gh > ga, "X (empate)": gh == ga, "2 (gana visitante)": gh < ga, "Más de 2.5 goles": t > 2.5,
            "Menos de 2.5 goles": t < 2.5, "Más de 1.5 goles": t > 1.5, "Más de 3.5 goles": t > 3.5,
            "Ambos marcan: Sí": gh > 0 and ga > 0, "1X (doble oportunidad)": gh >= ga, "X2 (doble oportunidad)": gh <= ga}.get(mk)
