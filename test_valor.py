"""Test de features.estrellas (cuotas estrella). Ejecuta: python test_valor.py"""
import pandas as pd

from features import estrellas

# Local gana mucho en casa y el visitante pierde fuera: debe salir «1» con puntos de varios factores
rows = []
for i in range(5):
    rows.append({"Date": pd.Timestamp(2026, 9, 1 + i), "HomeTeam": "Casa", "AwayTeam": f"R{i}", "FTHG": 3, "FTAG": 1,
                 "HST": 8, "AST": 3, "HC": 8, "AC": 6, "HY": 2, "AY": 2, "HF": 10, "AF": 10})
    rows.append({"Date": pd.Timestamp(2026, 9, 10 + i), "HomeTeam": f"S{i}", "AwayTeam": "Fuera", "FTHG": 2, "FTAG": 0,
                 "HST": 6, "AST": 2, "HC": 4, "AC": 3, "HY": 1, "AY": 1, "HF": 10, "AF": 10})
df = pd.DataFrame(rows)
mk = [{"Mercado": "1 (gana local)", "Prob": 0.55, "Cuota": None}, {"Mercado": "2 (gana visitante)", "Prob": 0.2, "Cuota": None},
      {"Mercado": "Más de 2.5 goles", "Prob": 0.9, "Cuota": None}]
sq = pd.DataFrame([{"Jugador": "Gol", "PJ": 10, "Goles": 7, "Asist": 1, "Amarillas": 0, "Lesión": ""}])
out = {r["Mercado"]: r for r in estrellas(df, "Casa", "Fuera", mk, sq_home=sq, sq_away=sq)}
assert "1 (gana local)" in out, out
e = out["1 (gana local)"]
assert e["Puntos"] >= 6 and e["Casa/fuera"] >= 2 and e["Tendencia"] >= 1 and e["Jugadores"] >= 1, e
assert e["Estrellas"].startswith("★★★"), e
assert "Casa goleadores en forma: Gol 7 en 10" in e["Por qué puede salir"]
assert "2 (gana visitante)" not in out  # prob 0.20: por debajo del mínimo
assert "Más de 2.5 goles" not in out  # prob 0.90 → cuota justa 1.11 < 1.50
# prob 0.65 (cuota justa 1.54) entra; con cuota real 1.40 queda fuera aunque la prob esté en rango
assert "1 (gana local)" in {r["Mercado"] for r in estrellas(df, "Casa", "Fuera", [{**mk[0], "Prob": 0.65}], sq, sq)}
assert estrellas(df, "Casa", "Fuera", [{**mk[0], "Cuota": 1.40}], sq, sq) == []
# solo jugadores (sin nada del juego) no basta
flat = df.assign(FTHG=1, FTAG=1).iloc[:4]
assert all(r["Mercado"] != "Más de 2.5 goles" for r in estrellas(flat, "Casa", "Fuera", [{"Mercado": "Más de 2.5 goles", "Prob": 0.5}], sq, sq))
assert estrellas(df.iloc[:0], "Casa", "Fuera", mk) == []  # sin partidos no inventa nada
print("OK test_valor")
