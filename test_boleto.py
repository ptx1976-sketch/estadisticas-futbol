"""Test de boleto.py (sin red). Ejecuta: python test_boleto.py"""
import json

import numpy as np
import pandas as pd

import boleto as B
from model import _pois

cand = pd.DataFrame([{"id": "1", "slug": "esp.1", "Date": pd.Timestamp(2027, 1, 2, 21), "HomeTeam": "Real Madrid", "AwayTeam": "Betis"},
                     {"id": "2", "slug": "ger.1", "Date": pd.Timestamp(2027, 7, 2, 21), "HomeTeam": "FC Cologne", "AwayTeam": "Mainz"}])
S = lambda **k: {"id": "1", "partido": "a", "texto": "t", "stat": "goles", "ambito": "total", "jugador": None, "sentido": "mas",
                 "linea": 2.5, "signo": None, "parte": False, "cuota": 2.0, **k}
txt = "```json\n" + json.dumps({"apuestas": [
    {"cuota": 5, "importe": 10, "selecciones": [S(stat="paradas", jugador="Courtois", ambito="local"), S(stat="corners", parte=True)]},
    {"cuota": "x", "importe": -1, "selecciones": [S(id=2, stat="hackear", linea="nan"), S(id="99", stat="tiros")]}]}) + "\n```"
a = B.leer(txt, set(cand["id"]))
assert a[0]["cuota"] == 5 and a[1]["cuota"] is None and a[1]["importe"] is None
raro, fuera = a[1]["selecciones"]
assert B.leer(json.dumps({"apuestas": [{"selecciones": [S(stat="otro", signo="1X")]}]}), {"1"})[0]["selecciones"][0]["stat"] == "resultado"
assert raro["id"] == "2" and raro["stat"] == "otro" and raro["linea"] is None and fuera["id"] is None

av = B.avisos(a, cand)
assert set(av) == {"1", "2"} and av["1"]["eventos"] == ["final", "parada", "corner", "descanso"] and av["2"]["eventos"] == ["final"]
assert av["1"]["hora"] == 1798920000000 and av["2"]["hora"] == 1814554800000, av  # 21:00 de Madrid: 20 UTC en invierno, 19 en verano
assert "</script><" not in B.script({"1": {"texto": "</script><b>"}})

M = np.outer(_pois(1.5), _pois(1.0)); M /= M.sum()


class Sm:
    r = rh = ra = 500.0
    expect = lambda self, h, a: (3.0, 4.0)


mdl = type("Mdl", (), {"stats": {"Paradas": Sm(), "Córners": Sm()}})()
pr = lambda sq=None, **k: B.prob(S(**k), {"matrix": M}, mdl, "h", "a", sq)
s1, sx, s2 = (pr(stat="resultado", signo=x)[0] for x in ("1", "X", "2"))
assert abs(s1 + sx + s2 - 1) < 1e-9 and s1 > s2
assert abs(pr(stat="resultado", signo="1X")[0] - s1 - sx) < 1e-9 and abs(pr(stat="resultado", signo="12")[0] - s1 - s2) < 1e-9
assert abs(pr()[0] + pr(sentido="menos")[0] - 1) < 1e-9
assert pr(ambito="visitante", stat="paradas")[0] > pr(ambito="local", stat="paradas")[0] > 0.5
sq = lambda amb: pd.DataFrame([{"Jugador": "Jan Oblak", "PJ": 9}]) if amb == "visitante" else pd.DataFrame([{"Jugador": "Kylian Mbappé", "PJ": 10, "Goles": 10, "A puerta": 20}, {"Jugador": "Nuevo", "PJ": 1, "Goles": 1, "A puerta": 1}])
v, ap = pr(sq, jugador="Mbappé", ambito="local", linea=0.5)
assert pr(sq, jugador="Mbappé", ambito="visitante", linea=0.5)[0] == v  # la IA lo puso en el equipo contrario
assert pr(sq, jugador="Oblak", stat="paradas", ambito="local") == pr(ambito="visitante", stat="paradas")
assert ap and abs(v - (1 - np.exp(-1))) < 0.01, v
assert pr(sq, jugador="Nuevo", ambito="local")[0] is None and pr(sq, jugador="Vinícius", ambito="local")[0] is None
for k in ({"parte": True}, {"stat": "otro"}, {"stat": "handicap"}, {"linea": None}, {"stat": "tiros"}, {"stat": "resultado"}, {"jugador": "Mbappé"}):
    assert pr(**k)[0] is None, k

t = B.informe(a, [(0.5, False), (0.4, True), (None, False), (None, False)], cand)
assert "20 %" in t and "50,00 €" in t and "mismo partido" in t and "no encuentro este partido" in t and "No puedo valorar" in t, t
print("OK boleto")
