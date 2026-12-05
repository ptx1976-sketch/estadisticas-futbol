"""Autocomprobación del vigilante con un partido inventado. Ejecuta: python test_watcher.py"""
import watcher


def ev(details, state="in", corners=(3, 2), score=(0, 0)):
    comp = lambda side, tid, name, c, s: {"homeAway": side, "score": str(s), "team": {"id": tid, "displayName": name},
                                          "statistics": [{"name": "wonCorners", "displayValue": str(c)}]}
    return {"id": "1", "status": {"type": {"state": state, "name": "STATUS_IN_PROGRESS" if state == "in" else "STATUS_FULL_TIME"}},
            "competitions": [{"competitors": [comp("home", "10", "Real Madrid", corners[0], score[0]),
                                              comp("away", "20", "Barcelona", corners[1], score[1])],
                              "details": details}]}


def goal(minute, who="Mbappé", team="10"):
    return {"type": {"text": "Goal"}, "clock": {"displayValue": minute}, "team": {"id": team},
            "athletesInvolved": [{"displayName": who}]}


cfg = {**watcher.DEFAULT, "modo": watcher.MODOS[2], "eventos": ["Gol", "Final"], "competiciones": ["esp.1"], "equipos": "",
       "umbrales": {"Córners totales": 8}}
seen = {}
run = lambda e: (setattr(watcher, "live_board", lambda slugs, ttl=15: [("esp.1", e)]), watcher.check(cfg, seen, False))[1]

assert run(ev([goal("5'")], score=(1, 0))) == [], "1ª vez que se ve el partido: no reenviar lo ya pasado"
out = run(ev([goal("5'"), goal("30'", "Lewandowski", "20")], score=(1, 1)))
assert len(out) == 1 and out[0][0].startswith("GOL 30'") and "Barcelona" in out[0][0], out
assert run(ev([goal("5'"), goal("30'", "Lewandowski", "20")], score=(1, 1))) == [], "no duplicar"
out = run(ev([goal("5'"), goal("30'", "Lewandowski", "20")], corners=(5, 3), score=(1, 1)))
assert len(out) == 1 and out[0][0].startswith("Córners totales: 8"), out
cfg["modo"], cfg["equipos"] = watcher.MODOS[1], "sevilla"
assert run(ev([goal("5'"), goal("30'", "Lewandowski", "20"), goal("80'")], score=(2, 1))) == [], "filtro de equipos"
cfg["modo"], cfg["equipos"] = watcher.MODOS[2], ""
out = run(ev([goal("5'"), goal("30'", "Lewandowski", "20"), goal("80'")], state="post", score=(2, 1)))
assert [o[0][:5] for o in out] == ["GOL 8", "Final"], out
# modo "solo los partidos que elija": otro partido no avisa; el elegido sí; córners uno a uno si se pide
seen.clear(); cfg.update(modo=watcher.MODOS[0], partidos={"999": {"slug": "esp.1", "label": "x"}}, eventos=["Gol", "Córner"], umbrales={})
run(ev([], score=(0, 0)))
assert run(ev([goal("10'")], score=(1, 0))) == [], "partido no elegido"
cfg["partidos"] = {"1": {"slug": "esp.1", "label": "x"}}
seen.clear(); run(ev([], corners=(1, 0)))
out = run(ev([goal("10'")], corners=(3, 0), score=(1, 0)))
assert [o[0][:6] for o in out] == ["GOL 10", "CÓRNER", "CÓRNER"], out
cfg["partidos"] = {}
assert run(ev([goal("10'"), goal("20'")], corners=(4, 0), score=(2, 0))) == [], "sin partidos elegidos no avisa"
print("OK: el vigilante avisa de goles, umbrales y final una sola vez, y respeta el filtro de equipos")
