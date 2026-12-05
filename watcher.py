"""Vigilante de partidos en vivo: cada 30 s mira ESPN y manda notificaciones push (ntfy) según alertas.json.
Lo arranca iniciar.bat en segundo plano. Ejecuta: python watcher.py"""
import json, secrets, time
from pathlib import Path

import requests

from espn_data import COMPS, live_board

DIR = Path(__file__).parent
CFG = DIR / "alertas.json"
STATE = DIR / "alertas_estado.json"
LOCAL = not DIR.as_posix().startswith("/mount/")  # en Streamlit Cloud el código vive en /mount/src

EVENTOS = ["Gol", "Tarjeta roja", "Tarjeta amarilla", "Córner", "Penalti fallado", "Comienza el partido", "Descanso", "Final"]
MODOS = ["Solo los partidos que elija", "Solo estos equipos", "Todos los partidos de las competiciones elegidas"]
UMBRALES = {"Goles totales": None, "Córners totales": "wonCorners", "Tiros totales": "totalShots",
            "Tiros a puerta totales": "shotsOnTarget", "Faltas totales": "foulsCommitted", "Tarjetas totales": None}
DEFAULT = {"activo": True, "topic": "", "eventos": ["Gol", "Tarjeta roja", "Final"], "modo": MODOS[0],
           "partidos": {},  # id ESPN -> {"slug", "label"}
           "competiciones": ["esp.1", "eng.1", "uefa.champions"], "equipos": "", "umbrales": {}}


def load_cfg():
    cfg = {**DEFAULT, **(json.loads(CFG.read_text("utf-8")) if CFG.exists() else {})}
    if not cfg["topic"]:
        cfg["topic"] = "apuestas-" + secrets.token_hex(8)  # tema aleatorio: nadie más lo adivina
        save_cfg(cfg)
    return cfg


def save_cfg(cfg):
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf-8")


def send(topic, title, msg, tags="soccer"):
    requests.post("https://ntfy.sh/", json={"topic": topic, "title": title, "message": msg, "tags": [tags]}, timeout=10)


def kind(txt):
    if "Own Goal" in txt or "Goal" in txt or txt == "Penalty - Scored":
        return "Gol", "soccer"
    if "Red Card" in txt:
        return "Tarjeta roja", "red_square"
    if "Yellow Card" in txt:
        return "Tarjeta amarilla", "yellow_square"
    if "Penalty" in txt:
        return "Penalti fallado", "x"
    return None, None


def totals(c):
    t = {"Goles totales": sum(int(x.get("score") or 0) for x in c["competitors"]),
         "Tarjetas totales": sum(1 for d in c.get("details", []) if "Card" in d.get("type", {}).get("text", ""))}
    for k, n in UMBRALES.items():
        if n:
            t[k] = sum(float(next((s["displayValue"] for s in x.get("statistics", []) if s["name"] == n), 0) or 0)
                       for x in c["competitors"])
    return t


def check(cfg, seen, first):
    """Devuelve las notificaciones nuevas [(título, mensaje, etiqueta)] y actualiza `seen`."""
    out = []
    want = set(cfg["eventos"])
    modo = cfg.get("modo", MODOS[0])
    picked = cfg.get("partidos", {})
    teams = [t.strip().lower() for t in cfg.get("equipos", "").split(",") if t.strip()]
    if modo == MODOS[0]:
        slugs = sorted({p["slug"] for p in picked.values()})
    else:
        slugs = cfg["competiciones"]
    if not slugs or (modo == MODOS[1] and not teams):
        return out  # nada elegido: no avisar de nada
    for slug, e in live_board(slugs, ttl=15):
        c = e["competitions"][0]
        side = {x["homeAway"]: x for x in c["competitors"]}
        h, a = side["home"]["team"]["displayName"], side["away"]["team"]["displayName"]
        if modo == MODOS[0] and e["id"] not in picked:
            continue
        if modo == MODOS[1] and not any(t in h.lower() or t in a.lower() for t in teams):
            continue
        score = f'{h} {side["home"].get("score", 0)}-{side["away"].get("score", 0)} {a}'
        comp = COMPS.get(slug, slug)
        names = {x["team"]["id"]: x["team"]["displayName"] for x in c["competitors"]}
        st = e["status"]["type"]
        quiet = first or e["id"] not in seen.get("_ids", [])  # 1ª vez que lo vemos: no avisar de lo ya pasado
        seen.setdefault("_ids", [])
        if e["id"] not in seen["_ids"]:
            seen["_ids"].append(e["id"])

        def fire(key, title, msg, tag="soccer", ev=None):
            if key in seen:
                return
            seen[key] = 1
            if not quiet and (ev is None or ev in want):
                out.append((title, msg, tag))

        for d in c.get("details", []):
            k, tag = kind(d.get("type", {}).get("text", ""))
            if not k:
                continue
            who = ", ".join(x["displayName"] for x in d.get("athletesInvolved", []))
            minute = d.get("clock", {}).get("displayValue", "")
            key = f'{e["id"]}|{k}|{minute}|{who}'
            fire(key, f"{k.upper()} {minute} · {names.get(d.get('team', {}).get('id'), '')}", f"{who}\n{score} ({comp})", tag, k)

        if st["state"] == "in":
            fire(f'{e["id"]}|inicio', f"Comienza: {h} - {a}", comp, "stopwatch", "Comienza el partido")
        if st["name"] == "STATUS_HALFTIME":
            fire(f'{e["id"]}|desc', f"Descanso: {score}", comp, "coffee", "Descanso")
        if st["state"] == "post":
            fire(f'{e["id"]}|fin', f"Final: {score}", comp, "checkered_flag", "Final")
        if st["state"] == "in":
            for x in c["competitors"]:  # cada córner nuevo (ESPN solo da el recuento por equipo)
                n = int(float(next((s["displayValue"] for s in x.get("statistics", []) if s["name"] == "wonCorners"), 0) or 0))
                for k in range(1, n + 1):
                    fire(f'{e["id"]}|corner|{x["homeAway"]}|{k}', f'CÓRNER · {x["team"]["displayName"]} ({k}º)',
                         f"{score} ({comp})", "triangular_flag_on_post", "Córner")
            tot = totals(c)
            for name, lim in cfg.get("umbrales", {}).items():
                if lim and tot.get(name, 0) >= lim:
                    fire(f'{e["id"]}|{name}|{lim}', f"{name}: {tot[name]:g} (≥ {lim})", f"{score} ({comp})", "bar_chart")
    return out


def main():
    import socket
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", 8599))  # un solo vigilante a la vez (si no, avisos duplicados)
    except OSError:
        print("Ya hay un vigilante en marcha.")
        return
    seen = json.loads(STATE.read_text("utf-8")).get("seen", {}) if STATE.exists() else {}
    first = not seen
    while True:
        cfg = load_cfg()
        try:
            if cfg["activo"]:
                for title, msg, tag in check(cfg, seen, first):
                    send(cfg["topic"], title, msg, tag)
                    print(time.strftime("%H:%M:%S"), title, "|", msg.replace("\n", " "))
            first = False
            if len(seen) > 20000:  # shortcut: se vacía la memoria de avisos cada ~semana; al hacerlo no reenvía lo ya pasado
                seen, first = {}, True
            STATE.write_text(json.dumps({"ultima_vuelta": time.time(), "seen": seen}, ensure_ascii=False), "utf-8")
        except Exception as ex:  # la red puede fallar: seguir vigilando
            print("error:", ex)
        time.sleep(30)


if __name__ == "__main__":
    main()
