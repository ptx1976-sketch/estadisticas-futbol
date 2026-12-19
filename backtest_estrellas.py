"""¿Aciertan más las «cuotas estrella» con más puntos? 1X2 y ±2.5 con cuotas medias reales, solo partidos anteriores.
Sin jugadores (no hay plantillas históricas). Ejecuta: python backtest_estrellas.py"""
import pandas as pd, data, features as F

MK = {"1 (gana local)": "AvgH", "X (empate)": "AvgD", "2 (gana visitante)": "AvgA",
      "Más de 2.5 goles": "Avg>2.5", "Menos de 2.5 goles": "Avg<2.5"}
X12, OU = list(MK)[:3], list(MK)[3:]
rows = []
for div in data.LEAGUES:
    df = data.results(div)
    for s, g in df.groupby("Season"):
        g = g.sort_values("Date").reset_index(drop=True)
        for _, r in g.iterrows():
            prev = g[g.Date < r.Date]
            if min((prev.HomeTeam == t).sum() + (prev.AwayTeam == t).sum() for t in (r.HomeTeam, r.AwayTeam)) < 5:
                continue
            o = {k: float(r[c]) for k, c in MK.items() if c in r and not pd.isna(r[c]) and float(r[c]) > 1}
            if len(o) < 5:
                continue
            i1, i2 = sum(1 / o[k] for k in X12), sum(1 / o[k] for k in OU)
            mk = [{"Mercado": k, "Prob": (1 / v) / (i1 if k in X12 else i2), "Cuota": v} for k, v in o.items()]
            gol = r.FTHG + r.FTAG
            ok = {X12[0]: r.FTHG > r.FTAG, X12[1]: r.FTHG == r.FTAG, X12[2]: r.FTHG < r.FTAG, OU[0]: gol > 2.5, OU[1]: gol < 2.5}
            sel = {x["Mercado"]: x for x in F.estrellas(prev, r.HomeTeam, r.AwayTeam, mk)}
            for m in mk:  # todas las selecciones ≥1.50; las que no son estrella quedan como referencia (0 puntos)
                if m["Cuota"] >= F.CUOTA_MIN and m["Prob"] >= F.ESTRELLA_PMIN:
                    rows.append({"div": div, "Season": s, "Mercado": m["Mercado"], "Puntos": sel.get(m["Mercado"], {}).get("Puntos", 0),
                                 "Sólida": sel.get(m["Mercado"], {}).get("Sólida", False),
                                 "Prob": m["Prob"], "Cuota": m["Cuota"], "ok": bool(ok[m["Mercado"]])})
D = pd.DataFrame(rows)
D["ret"] = D.ok * D.Cuota - 1
resumen = lambda g: pd.Series({"n": len(g), "acierto": g.ok.mean(), "prob mercado": g.Prob.mean(),
                               "acierto - mercado": g.ok.mean() - g.Prob.mean(), "cuota media": g.Cuota.mean(), "ROI": g.ret.mean()})
D["tramo"] = pd.cut(D.Puntos, [-1, 0, 3, 4, 5, 7, 99], labels=["no estrella", "3", "4", "5", "6-7", "8+"])
print("Por puntos (cuota media del mercado, no la mejor):")
print(D.groupby("tramo", observed=True).apply(resumen, include_groups=False).round(3).to_string())
print("\nSólidas (sin tipsters: no hay históricos de statarea):")
print(D.groupby("Sólida").apply(resumen, include_groups=False).round(3).to_string())
print("\nEstrellas por mercado:")
print(D[D.Puntos > 0].groupby("Mercado").apply(resumen, include_groups=False).round(3).to_string())
print("\nEstrellas por temporada:")
print(D[D.Puntos > 0].groupby("Season").apply(resumen, include_groups=False).round(3).to_string())
