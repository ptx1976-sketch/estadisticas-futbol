"""Autocomprobación: backtest walk-forward sobre la temporada 2025-26 (sin mirar el futuro).
Compara el modelo con las cuotas de cierre del mercado y mide calibración. Ejecuta: python backtest.py"""
import re

import pandas as pd

import data
from model import LeagueModel

SEASON = "2526"


def outcome(name, r):
    hg, ag = r["FTHG"], r["FTAG"]
    fixed = {
        "1 (gana local)": hg > ag, "X (empate)": hg == ag, "2 (gana visitante)": hg < ag,
        "1X (doble oportunidad)": hg >= ag, "X2 (doble oportunidad)": hg <= ag, "12 (no empate)": hg != ag,
        "Ambos marcan: Sí": hg > 0 and ag > 0, "Ambos marcan: No": not (hg > 0 and ag > 0),
        "Local marca": hg > 0, "Visitante marca": ag > 0,
        "Local +1.5 goles": hg > 1, "Visitante +1.5 goles": ag > 1,
    }
    if name in fixed:
        return fixed[name]
    m = re.match(r"(Más|Menos) de ([\d.]+) (goles|córners|amarillas|tiros a puerta|tiros|faltas|paradas)$", name)
    if not m:
        return None
    tot = {"goles": hg + ag, "córners": r["HC"] + r["AC"], "amarillas": r["HY"] + r["AY"], "tiros": r["HS"] + r["AS"],
           "tiros a puerta": r["HST"] + r["AST"], "faltas": r["HF"] + r["AF"],
           "paradas": max(r["AST"] - ag, 0) + max(r["HST"] - hg, 0)}[m[3]]
    if pd.isna(tot):
        return None
    return tot > float(m[2]) if m[1] == "Más" else tot < float(m[2])


def family(name):
    for k in ("córners", "amarillas", "goles", "tiros a puerta", "tiros", "faltas", "paradas"):
        if name.endswith(k):
            return k
    return "Ambos marcan" if "Ambos" in name else "1X2/doble/equipo"


def run():
    rows = []
    for div, (lname, _) in data.LEAGUES.items():
        df = data.results(div)
        test = df[df["Season"] == SEASON]
        for wk, games in test.groupby(test["Date"].dt.to_period("W")):
            mdl = LeagueModel(df[df["Date"] < games["Date"].min()], ref=games["Date"].min())
            for _, r in games.iterrows():
                pm = mdl.predict(r["HomeTeam"], r["AwayTeam"], use_market=False)["markets"]
                pa = mdl.predict(r["HomeTeam"], r["AwayTeam"], odds=r)["markets"]  # cuotas previas, igual que la app
                pa = {x["Mercado"]: x for x in pa}  # por nombre: con cuotas aparecen mercados extra (hándicap)
                for a in pm:
                    b = pa[a["Mercado"]]
                    res = outcome(a["Mercado"], r)
                    if res is not None:
                        rows.append({"Mercado": a["Mercado"], "Modelo": a["Prob"], "App": b["Prob"], "Cuota": b["Cuota"], "Acierto": float(res)})
    K = pd.DataFrame(rows)
    K["Familia"] = K["Mercado"].map(family)
    print(f"Predicciones evaluadas: {len(K)} ({len(K) // K['Mercado'].nunique()} partidos aprox.)")
    br = K.groupby("Familia").apply(lambda g: pd.Series({
        "Brier solo modelo": ((g.Modelo - g.Acierto) ** 2).mean(),
        "Brier app (anclado a mercado)": ((g.App - g.Acierto) ** 2).mean()}), include_groups=False)
    print(); print("Brier por familia (menor = mejor)")
    print(br.round(4).to_string())

    K["Tramo"] = pd.cut(K["App"], [0, .5, .6, .7, .8, .9, 1.0])
    cal = K.groupby("Tramo", observed=True).agg(Predicho=("App", "mean"), Real=("Acierto", "mean"), N=("Acierto", "size"))
    print(); print("Calibración de la app: probabilidad predicha vs frecuencia real (%)")
    print(cal.assign(Predicho=cal.Predicho * 100, Real=cal.Real * 100).round(1).to_string())
    top = K[K["App"] >= .7].groupby("Familia").agg(Predicho=("App", "mean"), Real=("Acierto", "mean"), N=("Acierto", "size"))
    print(); print("Picks con prob >= 70% por familia (%)")
    print(top.assign(Predicho=top.Predicho * 100, Real=top.Real * 100).round(1).to_string())
    v = K[K["Cuota"].notna() & (K["App"] * K["Cuota"] > 1)]
    print(); print(f"Apostar todo pick con Valor>0 a la mejor cuota: {len(v)} apuestas, ROI {(v.Acierto * v.Cuota - 1).mean() * 100:+.1f}%")
    big = cal[cal.N > 300]
    assert (abs(big.Predicho - big.Real) < 0.05).all(), "Modelo descalibrado: revisar"
    print(); print("OK: calibración dentro de ±5 puntos en todos los tramos con muestra suficiente")


if __name__ == "__main__":
    run()
