"""Test de features.razones (apuestas de gran valor). Ejecuta: python test_valor.py"""
import pandas as pd

from features import razones

# Local gana mucho en casa y el visitante pierde fuera: debe salir «1» con sus argumentos
rows = []
for i in range(5):
    rows.append({"Date": pd.Timestamp(2026, 9, 1 + i), "HomeTeam": "Casa", "AwayTeam": f"R{i}", "FTHG": 3, "FTAG": 1, "HC": 8, "AC": 6, "HY": 2, "AY": 2})
    rows.append({"Date": pd.Timestamp(2026, 9, 10 + i), "HomeTeam": f"S{i}", "AwayTeam": "Fuera", "FTHG": 2, "FTAG": 0, "HC": 4, "AC": 3, "HY": 1, "AY": 1})
df = pd.DataFrame(rows)
mk = [{"Mercado": "1 (gana local)", "Prob": 0.55}, {"Mercado": "2 (gana visitante)", "Prob": 0.2},
      {"Mercado": "Más de 2.5 goles", "Prob": 0.9}]
sq = pd.DataFrame([{"Jugador": "Gol", "PJ": 10, "Goles": 7, "Lesión": ""}, {"Jugador": "B1", "PJ": 3, "Goles": 0, "Lesión": "Out"},
                   {"Jugador": "B2", "PJ": 3, "Goles": 0, "Lesión": "Out"}])
out = {r["Mercado"]: r for r in razones(df, "Casa", "Fuera", mk, sq_home=sq, sq_away=sq)}
assert "1 (gana local)" in out, out
assert out["1 (gana local)"]["Argumentos"] >= 4, out  # casa, racha, rival mal fuera/racha, goleadores, bajas rival
assert "Casa con goleadores en forma: Gol 7 en 10" in out["1 (gana local)"]["Por qué puede salir"]
# solo goleadores (sin nada del juego) no basta
sq2 = pd.concat([sq.iloc[:1], sq.iloc[:1].assign(Jugador="Gol2")])
flat = df.assign(FTHG=1, FTAG=1).iloc[:4]
assert razones(flat, "Casa", "Fuera", [{"Mercado": "Más de 2.5 goles", "Prob": 0.5}], sq2, sq2) == []
assert "2 (gana visitante)" not in out  # prob 0.20: fuera del rango de «valor»
assert "Más de 2.5 goles" not in out  # prob 0.90: es «más probable», no «gran valor»
assert razones(df.iloc[:0], "Casa", "Fuera", mk) == []  # sin partidos no inventa nada
print("OK test_valor")
