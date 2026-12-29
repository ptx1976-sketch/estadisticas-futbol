"""Entre temporadas: ESPN ya anuncia la nueva (sin partidos) y season() debe dar la anterior. python test_temporada.py"""
import pandas as pd

import espn_data as E

hoy = pd.Timestamp.now(tz="UTC")
jugado = hoy - pd.DateOffset(months=2)


def ev(i, f, estado):
    eq = lambda lado, t: {"homeAway": lado, "score": "1", "team": {"id": t, "displayName": t}}
    return {"id": i, "date": f.isoformat(), "status": {"type": {"state": estado}},
            "competitions": [{"competitors": [eq("home", "A"), eq("away", "B")]}]}


def simula(inicio, eventos):
    def espn(path, ttl=0):
        if "dates=" not in path:
            return {"leagues": [{"season": {"startDate": inicio.isoformat()}}]}
        return {"events": [e for e in eventos if f"dates={pd.Timestamp(e['date']):%Y%m}" in path]}
    E.espn = espn


viejo, nuevo = ev("1", jugado, "post"), ev("2", hoy, "pre")
for inicio in (hoy + pd.Timedelta(days=7), hoy + pd.DateOffset(months=3), hoy - pd.Timedelta(days=1)):  # antes y después de empezar el año
    simula(inicio, [viejo])
    assert list(E.season("swe.1").id) == list(E.season("esp.2").id) == ["1"], inicio
simula(hoy - pd.Timedelta(days=1), [viejo, nuevo])
assert list(E.season("swe.1").id) == ["1", "2"]
assert list(E.season("esp.copa_del_rey").id) == ["2"]  # las copas no arrastran la edición anterior
simula(hoy - pd.Timedelta(days=1), [viejo, ev("3", hoy, "post")])
assert list(E.season("swe.1").id) == ["3"]  # ya empezada: solo la actual
simula(hoy, [])
v = E.season("swe.1")
assert v.empty and list(zip(v.HomeTeam, v.home_id)) == []
print("ok")
