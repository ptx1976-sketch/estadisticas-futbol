"""Modelo de Poisson con fuerzas de ataque/defensa (casa/fuera), decaimiento temporal y contracción a la media."""
import math

import numpy as np
import pandas as pd

HALF_LIFE = 120  # días: un partido de hace 4 meses pesa la mitad
SHRINK = 4       # partidos "virtuales" de equipo medio (estabiliza recién ascendidos)
SHRINK_CORNERS = 25  # ajustado con backtest.py
MAXG = 11


def _pois(lam, n=MAXG):
    return np.array([math.exp(-lam) * lam**k / math.factorial(k) for k in range(n)])


def _nb(mu, r, n=40):
    """Binomial negativa (Poisson con sobredispersión): var = mu + mu²/r."""
    lp = lambda k: (math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1)
                    + r * math.log(r / (r + mu)) + k * math.log(mu / (r + mu)))
    return np.array([math.exp(lp(k)) for k in range(n)])


_GRID = np.arange(0.15, 4.01, 0.05)
_PG = np.array([_pois(l) for l in _GRID])  # (len(grid), MAXG)


def implied_lambdas(p1, px, p2, pover):
    """Goles esperados (local, visitante) que reproducen las probabilidades del mercado (1X2 y +2.5)."""
    M = _PG[:, None, :, None] * _PG[None, :, None, :]
    i, j = np.indices((MAXG, MAXG))
    f = lambda mask: (M * mask).sum(axis=(2, 3))
    err = ((f(i > j) - p1) ** 2 + (f(i == j) - px) ** 2 + (f(i < j) - p2) ** 2 + (f(i + j > 2) - pover) ** 2)
    a, b = np.unravel_index(err.argmin(), err.shape)
    return _GRID[a], _GRID[b]


def market_probs(odds):
    """Probabilidades del mercado sin margen, o None si faltan cuotas."""
    try:
        x = 1 / np.array([float(odds[c]) for c in ("AvgH", "AvgD", "AvgA")])
        o = 1 / np.array([float(odds["Avg>2.5"]), float(odds["Avg<2.5"])])
    except (KeyError, TypeError, ValueError):
        return None
    if np.isnan(x).any() or np.isnan(o).any():
        return None
    x /= x.sum()
    return (*x, o[0] / o.sum())


def _prep(df):
    df = df.copy()
    xg = df.get("HxG")
    # goles reales mezclados con xG: menos ruido que solo goles
    if xg is not None:
        df["GH"] = np.where(df["HxG"].notna(), 0.5 * df["FTHG"] + 0.5 * df["HxG"], df["FTHG"])
        df["GA"] = np.where(df["AxG"].notna(), 0.5 * df["FTAG"] + 0.5 * df["AxG"], df["FTAG"])
    else:
        df["GH"], df["GA"] = df["FTHG"], df["FTAG"]
    if "HST" in df and "AST" in df:  # paradas de cada portero ≈ tiros a puerta del rival − sus goles
        df["HSV"] = (df["AST"] - df["FTAG"]).clip(lower=0)
        df["ASV"] = (df["HST"] - df["FTHG"]).clip(lower=0)
    return df


class Strength:
    """Fuerzas relativas para un par de columnas (local, visitante): goles, córners, amarillas…"""

    def __init__(self, df, hcol, acol, ref, shrink=SHRINK):
        d = df.dropna(subset=[hcol, acol])
        w = 0.5 ** ((ref - d["Date"]).dt.days.clip(lower=0) / HALF_LIFE)
        self.mh = np.average(d[hcol], weights=w)
        self.ma = np.average(d[acol], weights=w)
        disp = lambda x: float(np.clip(x.mean() ** 2 / (x.var() - x.mean()), 5, 500)) if x.var() > x.mean() else 500.0
        self.r = disp(d[hcol] + d[acol])  # dispersión del total (binomial negativa)
        self.rh, self.ra = disp(d[hcol]), disp(d[acol])  # dispersión de cada equipo

        def rel(team, val, base):
            g = pd.DataFrame({"t": d[team], "wv": d[val] * w / base, "w": w}).groupby("t").sum()
            return ((g["wv"] + shrink) / (g["w"] + shrink)).to_dict()

        self.att_h = rel("HomeTeam", hcol, self.mh)   # lo que marca en casa
        self.def_h = rel("HomeTeam", acol, self.ma)   # lo que encaja en casa
        self.att_a = rel("AwayTeam", acol, self.ma)
        self.def_a = rel("AwayTeam", hcol, self.mh)

    def expect(self, home, away):
        g = lambda d, t: d.get(t, 1.0)
        return (self.mh * g(self.att_h, home) * g(self.def_a, away),
                self.ma * g(self.att_a, away) * g(self.def_h, home))


class LeagueModel:
    def __init__(self, df, ref=None):
        df = _prep(df)
        ref = ref if ref is not None else df["Date"].max()
        self.goals = Strength(df, "GH", "GA", ref)
        self.corners = Strength(df, "HC", "AC", ref, SHRINK_CORNERS) if "HC" in df else None
        self.cards = Strength(df, "HY", "AY", ref) if "HY" in df else None
        # para la calculadora de líneas: cualquier estadística con columnas local/visitante
        self.stats = {"Córners": self.corners, "Amarillas": self.cards}
        for name, h, a in (("Tiros", "HS", "AS"), ("Tiros a puerta", "HST", "AST"), ("Faltas", "HF", "AF"), ("Paradas", "HSV", "ASV")):
            if h in df and df[h].notna().sum() > 50:
                self.stats[name] = Strength(df, h, a, ref, SHRINK_CORNERS)
        self.stats = {k: v for k, v in self.stats.items() if v is not None}

    def predict(self, home, away, odds=None, use_market=True):
        lh, la = self.goals.expect(home, away)
        mp = market_probs(odds) if (odds is not None and use_market) else None
        src = "modelo"
        if mp is not None:
            # el backtest muestra que el mercado de cierre predice mejor que el modelo: anclamos los goles a él
            lh, la = implied_lambdas(*mp)
            src = "mercado"
        m = np.outer(_pois(lh), _pois(la))
        assert 0.995 < m.sum() <= 1.0001, m.sum()
        m /= m.sum()
        out = {"xG local": lh, "xG visitante": la, "matrix": m, "fuente goles": src,
               "modelo xG": self.goals.expect(home, away)}
        out["markets"] = goal_markets(m, odds)
        if self.corners:
            ch, ca = self.corners.expect(home, away)
            out["córners local"], out["córners visitante"] = ch, ca
            out["markets"] += line_markets("Córners", ch + ca, [7.5, 8.5, 9.5, 10.5, 11.5], self.corners.r)
        if self.cards:
            yh, ya = self.cards.expect(home, away)
            out["tarjetas local"], out["tarjetas visitante"] = yh, ya
            out["markets"] += line_markets("Amarillas", yh + ya, [2.5, 3.5, 4.5, 5.5], self.cards.r)
        for name in ("Tiros", "Tiros a puerta", "Faltas", "Paradas"):  # sin cuotas publicadas: solo cuota justa
            if name in self.stats:
                lam = sum(self.stats[name].expect(home, away))
                out[f"{name.lower()} esperados"] = lam
                out["markets"] += line_markets(name, lam, [np.floor(lam) + 0.5 + d for d in (-2, -1, 0, 1, 2) if lam + d > 1],
                                               self.stats[name].r)
        return out


def _odd(odds, col):
    if odds is None:
        return None
    v = odds.get(col)
    return float(v) if v is not None and not pd.isna(v) and float(v) > 1 else None


# la probabilidad se ancla a la cuota MEDIA; la columna Cuota muestra la MEJOR (Max) para que "valor" no sea circular
def _mk(name, p, odd=None, group=""):
    return {"Mercado": name, "Tipo": group, "Prob": p, "Cuota": odd}


def goal_markets(m, odds=None):
    i, j = np.indices(m.shape)
    tot = i + j
    ph, pd_, pa = m[i > j].sum(), m[i == j].sum(), m[i < j].sum()
    assert abs(ph + pd_ + pa - 1) < 1e-9
    r = [
        _mk("1 (gana local)", ph, _odd(odds, "MaxH"), "1X2"),
        _mk("X (empate)", pd_, _odd(odds, "MaxD"), "1X2"),
        _mk("2 (gana visitante)", pa, _odd(odds, "MaxA"), "1X2"),
        _mk("1X (doble oportunidad)", ph + pd_, None, "Doble oportunidad"),
        _mk("X2 (doble oportunidad)", pa + pd_, None, "Doble oportunidad"),
        _mk("12 (no empate)", ph + pa, None, "Doble oportunidad"),
        _mk("Ambos marcan: Sí", m[1:, 1:].sum(), None, "Ambos marcan"),
        _mk("Ambos marcan: No", 1 - m[1:, 1:].sum(), None, "Ambos marcan"),
        _mk("Local marca", 1 - m[0, :].sum(), None, "Goles equipo"),
        _mk("Visitante marca", 1 - m[:, 0].sum(), None, "Goles equipo"),
        _mk("Local +1.5 goles", m[2:, :].sum(), None, "Goles equipo"),
        _mk("Visitante +1.5 goles", m[:, 2:].sum(), None, "Goles equipo"),
    ]
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        over = m[tot > line].sum()
        oc = (_odd(odds, "Max>2.5"), _odd(odds, "Max<2.5")) if line == 2.5 else (None, None)
        r += [_mk(f"Más de {line} goles", over, oc[0], "Goles totales"),
              _mk(f"Menos de {line} goles", 1 - over, oc[1], "Goles totales")]
    h = float(odds["AHh"]) if odds is not None and not pd.isna(odds.get("AHh", np.nan)) else None
    # shortcut: solo hándicaps de medio gol (sin push); los de .0/.25/.75 se omiten
    if h is not None and abs(h * 2) % 2 == 1:
        cover = m[(i - j) + h > 0].sum()
        r += [_mk(f"Hándicap asiático local {h:+g}", cover, _odd(odds, "MaxAHH"), "Hándicap"),
              _mk(f"Hándicap asiático visitante {-h:+g}", 1 - cover, _odd(odds, "MaxAHA"), "Hándicap")]
    return r


def line_markets(label, lam, lines, r=500.0):
    # shortcut: no modela árbitro ni contexto del partido
    p = _nb(lam, r, max(40, int(lam * 4) + 20))  # cola larga: con 40 valores se perdía masa en tiros (media ~25)
    out = []
    for L in lines:
        over = p[int(L) + 1:].sum()
        out += [_mk(f"Más de {L} {label.lower()}", over, None, label),
                _mk(f"Menos de {L} {label.lower()}", 1 - over, None, label)]
    return out


def team_stats(df, team, last=None):
    """Medias del equipo (casa / fuera / total) en los partidos dados."""
    rows = {}
    for side, sel in (("Casa", df["HomeTeam"] == team), ("Fuera", df["AwayTeam"] == team)):
        d = df[sel].tail(last) if last else df[sel]
        us, them = ("H", "A") if side == "Casa" else ("A", "H")
        gf, gc = d[f"FT{us}G"], d[f"FT{them}G"]
        rows[side] = {
            "PJ": len(d),
            "Victorias %": (d["FTR"] == us).mean() * 100,
            "Empates %": (d["FTR"] == "D").mean() * 100,
            "Goles a favor": gf.mean(), "Goles en contra": gc.mean(),
            "xG a favor": d.get(f"{us}xG", pd.Series(dtype=float)).mean(),
            "xG en contra": d.get(f"{them}xG", pd.Series(dtype=float)).mean(),
            "Tiros": d[f"{us}S"].mean(), "Tiros a puerta": d[f"{us}ST"].mean(),
            "Córners a favor": d[f"{us}C"].mean(), "Córners en contra": d[f"{them}C"].mean(),
            "Amarillas": d[f"{us}Y"].mean(), "Faltas": d[f"{us}F"].mean(),
            "Más de 2.5 %": ((gf + gc) > 2.5).mean() * 100,
            "Ambos marcan %": ((gf > 0) & (gc > 0)).mean() * 100,
            "Portería a cero %": (gc == 0).mean() * 100,
        }
    return pd.DataFrame(rows).round(2)


def form(df, team, n=5):
    d = df[(df["HomeTeam"] == team) | (df["AwayTeam"] == team)].tail(n)
    res = []
    for _, r in d.iterrows():
        home = r["HomeTeam"] == team
        gf, gc = (r["FTHG"], r["FTAG"]) if home else (r["FTAG"], r["FTHG"])
        res.append("V" if gf > gc else "E" if gf == gc else "D")
    return "".join(res)


def line_probs(lam, r, lines):
    """Probabilidad de más/menos para varias líneas de una estadística de media lam (binomial negativa)."""
    p = _nb(max(lam, 1e-6), r, 200)
    cdf = np.cumsum(p)
    # Más de L = P(X > L); Menos de L = P(X < L) (con línea entera, el valor exacto no gana ninguna)
    return pd.DataFrame([{"Línea": L, "Más de": 1 - cdf[int(np.floor(L))], "Menos de": cdf[int(np.ceil(L)) - 1] if L > 0 else 0.0}
                         for L in lines])


def goal_lines(matrix, side, lines):
    """Igual que line_probs pero para goles, usando la tabla de marcadores (total, local o visitante)."""
    i, j = np.indices(matrix.shape)
    v = {"Total": i + j, "Local": i, "Visitante": j}[side]
    return pd.DataFrame([{"Línea": L, "Más de": matrix[v > L].sum(), "Menos de": matrix[v < L].sum()} for L in lines])
