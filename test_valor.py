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

# una sola selección del grupo «resultado» por partido: gana local y gana visitante nunca juntas
mk2 = [{"Mercado": "1 (gana local)", "Prob": 0.55, "Cuota": None}, {"Mercado": "Local +1.5 goles", "Prob": 0.45, "Cuota": None},
       {"Mercado": "Visitante +1.5 goles", "Prob": 0.35, "Cuota": None}, {"Mercado": "2 (gana visitante)", "Prob": 0.35, "Cuota": None}]
res2 = [r["Mercado"] for r in estrellas(df, "Casa", "Fuera", mk2, sq, sq)]
assert res2 == ["1 (gana local)"], res2

# statarea: parseo de un fragmento con su formato, emparejado y puntos de «Tipsters»
import statarea
html = ("<div class='competition' id='1'><a class='snandinglink' href='https://www.statarea.com/standings/competition/Spain+-+Laliga+2026%2F2027'>"
        "</a><div class='match' id='9'><div class='tip'><div class='ownheader'>TIP</div><div class='value'><div class='type1'>1</div></div></div>"
        "<div class='teams'><div class='ownheader'><div class='marker'>&nbsp;</div>2026-09-20 19:00</div>"
        "<div class='hostteam'><div class='goals'>2</div><div class='name'><a href='x'>Casa CF</a></div></div>"
        "<div class='guestteam'><div class='goals'>0</div><div class='name'><a href='x'>Fuera</a></div></div></div>"
        "<div class='inforow'><div class='coefrow'>" + "".join(f"<div class='coefbox'><div class='value r{v}'>{v}</div></div>"
        for v in (70, 20, 10, 50, 30, 20, 90, 60, 30, 40, 60)) + "</div><div class='userrow'>" + "".join(
        f"<div class='vote{k}'><div class='button voted'><div>&nbsp;</div></div><div class='value'>{v}</div>" for k, v in (("1", 18), ("X", 1), ("2", 1)))
        + "</div></div></div>")
sa = statarea.parse(html)
assert len(sa) == 1 and sa.loc[0, "SA 1"] == 0.70 and sa.loc[0, "v1"] == 18 and sa.loc[0, "TIP"] == "1", sa.T
assert sa.loc[0, "Madrid"] == pd.Timestamp("2026-09-20 21:00") and sa.loc[0, "Goles L"] == 2  # GMT → hora de Madrid (verano)
fila = statarea.emparejar(sa, pd.Timestamp("2026-09-20 21:00"), "Casa", "Fuera")
assert fila is not None and statarea.emparejar(sa, pd.Timestamp("2026-09-20 21:00"), "Otro", "Fuera") is None
e2 = {r["Mercado"]: r for r in estrellas(df, "Casa", "Fuera", mk, sq, None, sa=fila)}["1 (gana local)"]
assert e2["Tipsters"] == 3 and e2["Statarea %"] == 70 and e2["Sólida"] and e2["Puntos"] > e["Puntos"], e2
assert statarea.parse("<html>cambio de formato</html>").empty  # si la web cambia, vacío (la app sigue)

# tipstrr: parseo del canal de Telegram y mapeo de la apuesta a un mercado de la app
import tipstrr
tg = ('<div class="tgme_widget_message_wrap x"><div class="tgme_widget_message_text js-message_text" dir="auto">'
      "Our free tip comes from EV Data Picks.<br/><br/>Friday&#39;s free football tip:<br/>Frosinone v Lazio (Serie A) 5.30pm<br/>"
      'Lazio to Win: 2.10 (11/10)</div><time datetime="2026-12-18T12:50:11+00:00" class="time">12:50</time></div>'
      '<div class="tgme_widget_message_wrap x"><div class="tgme_widget_message_text">Tipstrr EFL acca, follow here</div>'
      '<time datetime="2026-12-18T19:39:01+00:00"></time></div>')
tp = tipstrr.parse(tg)
assert len(tp) == 1 and tp.loc[0, "Local T"] == "Frosinone" and tp.loc[0, "Cuota T"] == 2.10, tp  # la combinada no cuenta
assert tp.loc[0, "Publicado"] == pd.Timestamp("2026-12-18 13:50:11")  # UTC → Madrid
assert tipstrr.mercado(tp.loc[0]) == "2 (gana visitante)"
mk_ = lambda a: tipstrr.mercado({"Apuesta": a, "Local T": "Hull City", "Visitante T": "Spurs"})
assert mk_("Hull City to Win or Draw") == "1X (doble oportunidad)" and mk_("Spurs to win and both teams score") is None
assert mk_("Both Teams To Score - Yes") == "Ambos marcan: Sí" and tipstrr.acierto("2 (gana visitante)", 2, 6)
assert tipstrr.emparejar(tp, pd.Timestamp("2026-12-18"), "Frosinone", "SS Lazio") is not None
assert tipstrr.emparejar(tp, pd.Timestamp("2026-12-25"), "Frosinone", "Lazio") is None  # fuera de fecha
print("OK test_valor")
