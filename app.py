"""App de estadísticas y apuestas de fútbol. Ejecuta: streamlit run app.py (o iniciar.bat)"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import streamlit as st

import importlib, os, sys
# Streamlit Cloud, tras un git push, vuelve a ejecutar app.py pero deja en memoria los módulos viejos
# (ImportError con funciones nuevas). Recargamos los nuestros si su archivo cambió; orden: data antes que espn_data.
for _n in ("data", "espn_data", "model", "features", "watcher"):
    _m = sys.modules.get(_n)
    if _m and os.path.getmtime(_m.__file__) > getattr(_m, "_cargado", 0):
        _m = importlib.reload(_m)
        _m._cargado = time.time()

import data
import espn_data as E
import watcher
import features
from model import LeagueModel, form, goal_lines, line_probs

st.set_page_config(page_title="Apuestas fútbol: estadísticas", page_icon="⚽", layout="wide")

# UEFA: cada competición con su propio modelo (sus partidos de la temporada), como las ligas sin cuotas
UEFA = {s: n for s, n in E.COMPS.items() if s.startswith("uefa.")}
SOLO_ESPN = {**data.ESPN_ONLY, **UEFA}
LNAME = {**{d: v[0] for d, v in data.LEAGUES.items()}, **SOLO_ESPN}
SLUG = {**{d: v[1] for d, v in data.LEAGUES.items()}, **{s: s for s in SOLO_ESPN}}
ORDER = ["Goles", "Tiros", "Tiros a puerta", "Córners", "Faltas", "Amarillas", "Rojas", "Fueras de juego",
         "Paradas", "Posesión %", "Tiros bloqueados", "Entradas", "Intercepciones", "Pases"]


# ---------- carga de datos (cacheada) ----------
@st.cache_data(ttl=1800, show_spinner="Cargando partidos de la competición…")
def season(slug):
    return E.season(slug)


def matches(slugs):
    with ThreadPoolExecutor(4) as ex:
        dfs = [d for d in ex.map(season, slugs) if not d.empty]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


@st.cache_data(ttl=6 * 3600)
def liga_de(team_id):
    """Liga cubierta en la que juega un equipo (None si no está en ninguna de las 12)."""
    for s in SLUG.values():
        if s not in UEFA:
            m = season(s)
            if team_id in set(m.home_id) | set(m.away_id):
                return s
    return None


def liga_eq(team_id, slug):
    """En partidos UEFA, la liga del equipo (si está cubierta); si no, el propio slug."""
    return (liga_de(team_id) or slug) if slug in UEFA else slug


def comps_for(slug, team_id=None):
    """Liga + copas del mismo país + competiciones UEFA (no hace falta descargar las 23)."""
    pre = liga_eq(team_id, slug).split(".")[0] if team_id else slug.split(".")[0]
    return [s for s in E.COMPS if s.split(".")[0] == pre or s.startswith("uefa.")]


@st.cache_resource(ttl=3 * 3600, show_spinner="Descargando estadísticas…")
def load():
    with ThreadPoolExecutor(5) as ex:
        res = dict(zip(data.LEAGUES, ex.map(data.results, data.LEAGUES)))
    allm = matches(list(SLUG.values()))  # las 12 ligas + UEFA en ESPN: calendario completo
    for slug in SOLO_ESPN:
        res[slug] = allm[(allm.slug == slug) & (allm.estado == E.FINAL)].reset_index(drop=True)
    models = {d: LeagueModel(df) for d, df in res.items() if len(df) > 20}
    odds = data.fixtures()  # cuotas (solo la jornada en curso de las ligas que publica football-data)
    now = pd.Timestamp.now(tz="Europe/Madrid").tz_localize(None)  # la nube va en UTC; los partidos, en hora de Madrid
    up = allm[(allm.Date >= now.normalize()) & (allm.Date < now.normalize() + pd.Timedelta(days=9))]
    parts = []
    for div, slug in SLUG.items():
        u = up[up.slug == slug].copy()
        if u.empty:
            continue
        if div in data.LEAGUES:  # nombres de football-data (los del modelo) + cuotas si las hay
            nm = data.name_map(allm[(allm.slug == slug) & (allm.estado == E.FINAL)], res[div])
            u["HomeTeam"], u["AwayTeam"] = u.HomeTeam.map(nm), u.AwayTeam.map(nm)
            o = odds[odds.Div == div].drop(columns=["Date", "Time"]).drop_duplicates(["HomeTeam", "AwayTeam"])
            u = u.drop(columns=[c for c in o.columns if c in u and c not in ("HomeTeam", "AwayTeam")]).merge(
                o, on=["HomeTeam", "AwayTeam"], how="left")
        u["Div"] = div
        parts.append(u)
    fx = pd.concat(parts, ignore_index=True)
    fx["Time"], fx["Date"] = fx.Date.dt.strftime("%H:%M"), fx.Date.dt.normalize()
    fx = fx[fx["Div"].isin(list(models))]
    return res, models, fx.sort_values(["Date", "Time"]).reset_index(drop=True)


@st.cache_data(ttl=3 * 3600)
def all_picks():
    _, models, fx = load()
    rows, preds = [], {}
    for idx, r in fx.iterrows():
        p = models[r["Div"]].predict(r["HomeTeam"], r["AwayTeam"], odds=r if r["Div"] in data.LEAGUES else None)
        preds[idx] = p
        for m in p["markets"]:
            rows.append({"idx": idx, "Fecha y hora": f'{r["Date"]:%d/%m} {r["Time"]}',
                         "ko": r["Date"] + pd.to_timedelta(r["Time"] + ":00"), "Liga": LNAME[r["Div"]],
                         "Partido": f'{r["HomeTeam"]} - {r["AwayTeam"]}', **m})
    df = pd.DataFrame(rows)
    df["Cuota justa"] = 1 / df["Prob"]
    return df, preds


@st.cache_data(ttl=1800, show_spinner="Descargando estadísticas por partido (la 1ª vez tarda unos segundos)…")
def tlog(team_id, slug):
    return E.team_log(matches(comps_for(slug, team_id)), team_id)


@st.cache_data(ttl=6 * 3600, show_spinner="Descargando plantillas…")
def league_players(slug):
    m = season(slug)
    teams = dict(zip(m.home_id, m.HomeTeam)) | dict(zip(m.away_id, m.AwayTeam))
    out = []
    for tid, name in teams.items():
        try:
            sq = data.squad(slug, tid)
        except Exception:
            continue
        if not sq.empty:
            out.append(sq.assign(Equipo=name))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def pct(x):
    return f"{x * 100:.0f}%"


def logo(team_id):
    return f"https://a.espncdn.com/i/teamlogos/soccer/500/{team_id}.png"


# barras enfrentadas local|visitante (no hay widget nativo para esto; el usuario pidió el aspecto de Sofascore)
_CSS = """<style>
.cmp{display:grid;grid-template-columns:3.2rem 1fr 3.2rem;align-items:center;font-size:.9rem;margin:.35rem 0 .1rem}
.cmp b{text-align:center}.cmp span{text-align:center;opacity:.75;font-size:.8rem}
.bars{display:grid;grid-template-columns:1fr 1fr;gap:4px;height:6px}
.bars div{background:#2A3140;border-radius:3px;display:flex;overflow:hidden}.bars .h{justify-content:flex-end}
.bars .h i{background:#3D6BFF}.bars .a i{background:#2EC4A6}
.win{display:flex;height:28px;border-radius:6px;overflow:hidden;font-size:.8rem;font-weight:600;color:#fff}
.win div{display:flex;align-items:center;justify-content:center;min-width:2.6rem}
</style>"""


def cmp_bars(rows):
    """rows: (etiqueta, local, visitante, formato). NaN se muestra como «–»."""
    out = []
    for lab, h, a, fmt in rows:
        h0, a0 = (0 if pd.isna(v) else v for v in (h, a))
        top = max(h0, a0) or 1
        txt = lambda v: "–" if pd.isna(v) else format(v, fmt)
        out.append(f'<div class="cmp"><b>{txt(h)}</b><span>{lab}</span><b>{txt(a)}</b></div>'
                   f'<div class="bars"><div class="h"><i style="width:{h0 / top * 100:.0f}%"></i></div>'
                   f'<div class="a"><i style="width:{a0 / top * 100:.0f}%"></i></div></div>')
    st.html(_CSS + "".join(out))


def win_bar(p1, px, p2):
    st.html(_CSS + '<div class="win">' + "".join(
        f'<div style="width:{v * 100:.1f}%;background:{c}">{lab} {v * 100:.0f}%</div>'
        for lab, v, c in (("1", p1, "#3D6BFF"), ("X", px, "#5B6475"), ("2", p2, "#2EC4A6"))) + "</div>")


PROB_COL = {"Prob": st.column_config.ProgressColumn("Prob %", min_value=0, max_value=100, format="%.1f%%"),
            "Cuota": st.column_config.NumberColumn("Mejor cuota", format="%.2f"),
            "Cuota justa": st.column_config.NumberColumn(format="%.2f")}


# ---------- bloques reutilizables ----------
def render_team(team_id, name, key, slug):
    log, pl = tlog(team_id, slug)
    if log.empty:
        st.info(f"Sin partidos jugados de {name} esta temporada en las competiciones cubiertas.")
        return
    comps = sorted(log["Competición"].unique())
    sel = st.pills("Competiciones", comps, selection_mode="multi", default=comps, key=f"{key}_comps")
    L = log[log["Competición"].isin(sel or comps)]
    P = pl[pl["Competición"].isin(sel or comps)] if not pl.empty else pl
    if slug in UEFA and not liga_de(team_id):
        st.caption("Su liga no está entre las cubiertas: solo partidos europeos.")
    st.caption(f"{len(L)} partidos · forma (últ. 5): `{''.join(L['Resultado'].tail(5))}`")
    t1, t2, t3, t4 = (st.expander(lab, expanded=k == "x1", key=f"{key}_{k}", on_change="rerun", icon=ic) for lab, k, ic in (
        ("Totales y medias", "x1", ":material/functions:"), ("Por competición", "x2", ":material/emoji_events:"),
        ("Partidos", "x3", ":material/calendar_month:"), ("Jugadores", "x4", ":material/groups:")))
    if t1.open:
        with t1:
            s = E.team_summary(L)
            idx = [i for o in ORDER for i in (o, f"{o} (rival)") if i in s.index]
            st.dataframe(s.loc[idx], height=min(38 * len(idx) + 70, 1000))
            st.caption("«(rival)» = lo que hace el contrario contra este equipo: goles encajados, tiros recibidos, etc.")
    if t2.open:
        with t2:
            cols = [c for c in ["Goles", "Goles (rival)", "Tiros", "Tiros a puerta", "Córners", "Córners (rival)", "Faltas",
                                "Amarillas", "Rojas", "Fueras de juego", "Paradas", "Posesión %"] if c in L]
            g = L.groupby(["Competición", "Condición"])
            tab = g[cols].mean().round(2)
            tab.insert(0, "PJ", g.size())
            tab.insert(1, "V-E-D", g["Resultado"].agg(lambda r: f'{(r == "V").sum()}-{(r == "E").sum()}-{(r == "D").sum()}'))
            st.dataframe(tab)
            st.caption("Medias por partido según competición y si juega en casa o fuera.")
    if t3.open:
        with t3:
            st.dataframe(L.sort_values("Fecha", ascending=False), hide_index=True)
    if t4.open:
        with t4:
            if P.empty:
                st.info("Sin datos de jugadores.")
            else:
                cond = st.segmented_control("Condición", ["General", "Casa", "Fuera"], default="General", key=f"{key}_cond")
                if cond in ("Casa", "Fuera"):
                    P = P[P["Condición"] == cond]
                st.dataframe(E.player_summary(P), hide_index=True, height=460)


# ---------- página ----------
res, models, fx = load()
picks, preds = all_picks()
# load() se guarda 3 h: al cambiar de día, quitar ya los partidos del día anterior (hora de Madrid)
hoy = pd.Timestamp.now(tz="Europe/Madrid").tz_localize(None).normalize()
fx = fx[fx["Date"] >= hoy]
picks = picks[picks["idx"].isin(fx.index)]

st.sidebar.title("⚽ Filtros de apuestas")
ligas = st.sidebar.multiselect("Ligas", list(LNAME.values()), list(LNAME.values()))
tipos = st.sidebar.multiselect("Mercados", sorted(picks["Tipo"].unique()), sorted(picks["Tipo"].unique()))
pmin = st.sidebar.slider("Probabilidad mínima", 0.50, 0.95, 0.70, 0.01)
cmin = st.sidebar.slider("Cuota justa mínima", 1.01, 3.0, 1.20, 0.01,
                         help="Evita picks del tipo 'más de 0.5 goles' a cuota 1.05 que no compensan.")
st.sidebar.caption("Fuentes: football-data.co.uk (resultados, xG, cuotas) · ESPN (copas, UEFA, jugadores, fueras de juego, paradas, en vivo).")

# «Alertas» solo en el PC (vigilante + ntfy); en el móvil los avisos se eligen con el botón 🔔 del APK
tabs = st.tabs(["⚽ Partidos", "🔴 En directo", "🎯 Mejores apuestas", "👥 Equipos", "🧍 Jugadores", "🏆 Ligas"]
               + (["🔔 Alertas"] if watcher.LOCAL else []),
               key="main_tabs", on_change="rerun")
T_PART, T_LIVE, T_AP, T_EQ, T_JUG, T_LIG = tabs[:6]
T_AL = tabs[6] if watcher.LOCAL else None

# ===== Mejores apuestas =====
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def plantilla(slug, team_id):
    try:
        return data.squad(slug, team_id)
    except Exception:  # sin plantilla no hay argumentos de bajas/goleadores, pero el resto sigue
        return pd.DataFrame()


def gran_valor():
    st.warning("Selecciones con cuota más alta (probabilidad 30–62 %, cuota justa ≈1,6–3,3) que tienen al menos dos "
               "argumentos a favor: casa/fuera, racha, goles y córners/tarjetas de sus partidos, bajas del rival y "
               "goleadores en forma. La probabilidad es la del modelo: en el backtest estos factores no mejoraron lo que "
               "ya dicen las cuotas, así que son razones para decidir tú, no una ventaja garantizada sobre la casa.",
               title="Cómo leer esto")
    ndias = st.segmented_control("Partidos de", [2, 3, 5], default=2, required=True, key="gv_dias",
                                 format_func=lambda d: "hoy y mañana" if d == 2 else f"próximos {d} días")
    sub = fx[(fx["Date"] < hoy + pd.Timedelta(days=ndias)) & fx["Div"].map(LNAME).isin(ligas)]
    if sub.empty:
        st.info("No hay partidos en esos días con el filtro «Ligas» del menú lateral.")
        return
    keys = {(liga_eq(t, SLUG[r["Div"]]), t) for _, r in sub.iterrows() for t in (r["home_id"], r["away_id"])}
    with st.spinner("Revisando bajas y goleadores de cada equipo…"), ThreadPoolExecutor(8) as ex:
        sqs = dict(zip(keys, ex.map(lambda k: plantilla(*k), keys)))
    rows = []
    for i, r in sub.iterrows():
        sq = lambda t: sqs.get((liga_eq(t, SLUG[r["Div"]]), t))
        cuotas = {m["Mercado"]: m["Cuota"] for m in preds[i]["markets"]}
        for x in features.razones(res[r["Div"]], r["HomeTeam"], r["AwayTeam"], preds[i]["markets"], sq(r["home_id"]), sq(r["away_id"])):
            rows.append({"Fecha y hora": f'{r["Date"]:%d/%m} {r["Time"]}', "Liga": LNAME[r["Div"]],
                         "Partido": f'{r["HomeTeam"]} - {r["AwayTeam"]}', "Mercado": x["Mercado"],
                         "Prob": round(x["Prob"] * 100, 1), "Cuota justa": 1 / x["Prob"], "Cuota": cuotas.get(x["Mercado"]),
                         "Argumentos": x["Argumentos"], "Por qué puede salir": x["Por qué puede salir"]})
    st.subheader(f"Apuestas de gran valor ({len(rows)})")
    if not rows:
        st.info("Ninguna selección de cuota alta reúne dos argumentos a favor en esos días.")
        return
    st.dataframe(pd.DataFrame(rows).sort_values(["Argumentos", "Prob"], ascending=False), hide_index=True,
                 column_config={**PROB_COL, "Por qué puede salir": st.column_config.TextColumn(width="large")})
    st.caption("Más argumentos = más motivos a favor, no más probabilidad. 'Mejor cuota' solo en ligas con cuotas publicadas.")


if T_AP.open:
    with T_AP:
        if st.segmented_control("Ver", ["Más probables", "Gran valor"], default="Más probables", required=True,
                                key="ap_vista") == "Gran valor":
            gran_valor()
            st.stop()
        f = picks[picks["Liga"].isin(ligas) & picks["Tipo"].isin(tipos) & (picks["Prob"] >= pmin)
                  & (picks["Cuota justa"] >= cmin)]
        orden = st.segmented_control("Ordenar por", ["Próximos partidos primero", "Más probables primero"],
                                     default="Próximos partidos primero", key="orden")
        f = f.sort_values(["ko", "Prob"], ascending=[True, False]) if orden != "Más probables primero"             else f.sort_values("Prob", ascending=False)
        st.subheader(f"Apuestas más probables ({len(f)})")
        st.caption("Goles anclados a las cuotas del mercado cuando las hay; córners/tarjetas por estadísticas. "
                   "Austria, Noruega, Suecia y competiciones UEFA: solo estadísticas (sin cuotas). 'Mejor cuota' incluye Betfair y casas no españolas.")
        st.dataframe(f.drop(columns=["idx", "ko"]).assign(Prob=lambda d: (d["Prob"] * 100).round(1)), hide_index=True, column_config=PROB_COL)
        st.subheader("Combinada sugerida")
        n = st.select_slider("Número de selecciones (de partidos distintos)", [2, 3, 4, 5], 3)
        combo = f.sort_values("Prob", ascending=False).drop_duplicates("idx").head(n)
        if len(combo) == n:
            p = combo["Prob"].prod()
            st.dataframe(combo[["Partido", "Mercado", "Prob", "Cuota", "Cuota justa"]].assign(Prob=lambda d: (d.Prob * 100).round(1)),
                         hide_index=True, column_config=PROB_COL)
            c1, c2 = st.columns(2)
            c1.metric("Probabilidad combinada", pct(p))
            c2.metric("Cuota justa combinada", f"{1 / p:.2f}")
            st.caption("Supone partidos independientes. Cada selección añadida baja la probabilidad total.")
        else:
            st.info("No hay suficientes partidos distintos con estos filtros.")

# ===== Partidos: lista por día y competición → ficha del partido (manejo tipo Sofascore) =====
def abrir(mid):
    st.session_state["partido"] = mid


if T_PART.open:
    with T_PART:
        if fx.empty:
            st.info("No hay partidos próximos.")
            st.stop()
        mid = st.session_state.get("partido")
        if mid not in set(fx["id"]):  # sin selección, o el partido ya salió de la lista
            hoy_ = pd.Timestamp.now(tz="Europe/Madrid").tz_localize(None).normalize()
            dname = lambda d: ("Hoy" if d == hoy_ else "Mañana" if d == hoy_ + pd.Timedelta(days=1) else
                               f'{["lun", "mar", "mié", "jue", "vie", "sáb", "dom"][d.weekday()]} {d:%d/%m}')
            dias = [dname(pd.Timestamp(d)) for d in sorted(fx["Date"].unique())]
            dia = st.pills("Día", dias, default=dias[0], required=True, key="p_dia", label_visibility="collapsed")
            sub = fx[(fx["Date"].map(dname) == dia) & fx["Div"].map(LNAME).isin(ligas)]
            if sub.empty:
                st.info("No hay partidos ese día en las ligas elegidas (filtro «Ligas» del menú lateral).")
            for div, g in sub.groupby("Div", sort=False):
                with st.container(border=True, gap="xsmall"):
                    st.markdown(f"**{LNAME[div]}**")
                    for i, r in g.iterrows():
                        mk_ = {m["Mercado"]: m["Prob"] for m in preds[i]["markets"]}
                        # fila de dos líneas (local arriba, visitante abajo) para que los nombres quepan en el móvil
                        with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False):
                            st.caption(r["Time"], width=42)
                            with st.container(gap=None):
                                for tid, name, pk in ((r["home_id"], r["HomeTeam"], "1 (gana local)"),
                                                      (r["away_id"], r["AwayTeam"], "2 (gana visitante)")):
                                    with st.container(horizontal=True, vertical_alignment="center", gap="small", wrap=False):
                                        st.image(logo(tid), width=20, alt="")
                                        st.markdown(name, width="stretch")
                                        st.caption(f"{mk_[pk] * 100:.0f}%", width="content")  # prob. de que gane
                            st.button("", icon=":material/chevron_right:", key=f'm_{r["id"]}', type="tertiary",
                                      help=f'Abrir {r["HomeTeam"]} – {r["AwayTeam"]}', on_click=abrir, args=(r["id"],))
            st.stop()
        st.button("Partidos", icon=":material/arrow_back:", type="tertiary", key="volver", on_click=abrir, args=(None,))
        i = fx.index[fx["id"] == mid][0]
        r, p = fx.loc[i], preds[i]
        div, home, away = r["Div"], r["HomeTeam"], r["AwayTeam"]
        slug, df = SLUG[div], res[div]
        mk = {m["Mercado"]: m["Prob"] for m in p["markets"]}

        # evento ESPN (ids de equipo para estadísticas por competición, jugadores y alineaciones)
        ev = None
        try:
            ev = next((e for e in data.espn_events(slug, r["Date"], r["Date"]) if e["id"] == r["id"]), None)
        except Exception as e:
            st.warning(f"ESPN no responde ahora mismo: {e}")
        teams = {x["homeAway"]: x["team"] for x in ev["competitions"][0]["competitors"]} if ev else {}

        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center", wrap=False, gap="small"):
                c = [st.container(horizontal_alignment="center", gap="xsmall", width="stretch") for _ in range(3)]
            for col, tid, name in ((c[0], r["home_id"], home), (c[2], r["away_id"], away)):
                with col:
                    st.image(logo(tid), width=56, alt=f"Escudo de {name}")
                    st.markdown(f"**{name}**", text_alignment="center")
            with c[1]:
                st.markdown(f'### {r["Time"]}', text_alignment="center")
                st.caption(f'{r["Date"]:%d/%m} · {LNAME[div]}', text_alignment="center")
            st.caption("¿Quién gana?")
            win_bar(mk["1 (gana local)"], mk["X (empate)"], mk["2 (gana visitante)"])
            cmp_bars([("Goles esperados", p["xG local"], p["xG visitante"], ".2f"),
                      ("Córners esperados", p.get("córners local", np.nan), p.get("córners visitante", np.nan), ".1f"),
                      ("Amarillas esperadas", p.get("tarjetas local", np.nan), p.get("tarjetas visitante", np.nan), ".1f")])
            st.caption(f'Goles: {p["fuente goles"]}. Solo estadísticas: {p["modelo xG"][0]:.2f} - {p["modelo xG"][1]:.2f}')

        s1, s6, s2, s3, s4, s5 = (st.expander(lab, expanded=k == "merc", key=f"fx_{k}", on_change="rerun", icon=ic) for lab, k, ic in (
            ("Mercados", "merc", ":material/query_stats:"), ("Contexto y estilo", "ctx", ":material/insights:"),
            (f"Estadísticas de {home} (todas las competiciones)", "home", ":material/home:"),
            (f"Estadísticas de {away} (todas las competiciones)", "away", ":material/flight:"),
            ("Alineaciones y bajas", "ali", ":material/personal_injury:"), ("Cara a cara", "h2h", ":material/swap_horiz:")))
        if s6.open:
            with s6:
                st.markdown("**Clasificación, forma y rendimiento contra rivales de nivel parecido** (liga, temporada actual)")
                st.table(features.context(df, home, away))  # st.table se ajusta al ancho del móvil (el dataframe cortaba columnas)
                st.caption("«Nivel del rival hoy»: en qué tercio de la tabla está el rival. Debajo, cómo le ha ido a cada equipo "
                           "jugando en su condición de hoy (casa/fuera) contra rivales de ese tercio.")
                if teams:
                    st.markdown("**Forma de jugar** (medias por partido, todas las competiciones de la temporada)")
                    profs = {}
                    for side in ("home", "away"):
                        lg_, _ = tlog(teams[side]["id"], slug)
                        nm = teams[side]["displayName"]
                        if lg_.empty:
                            st.caption(f"{nm}: sin datos.")
                            continue
                        profs[nm], tags = E.style(lg_)
                        if tags:
                            st.info(" · ".join(tags), title=nm)
                    if profs:
                        st.table(pd.concat(profs, axis=1))
                    st.caption("Etiquetas orientativas por umbrales fijos. Las transiciones se aproximan con poca posesión + muchos goles: "
                               "no hay datos públicos gratuitos de contraataques.")
                st.warning("Estos factores se muestran pero no cambian la probabilidad: en el backtest (7.000 partidos) no mejoraron "
                           "de forma fiable lo que ya dicen las cuotas (las casas ya los tienen en cuenta). Ver backtest_contexto.py.",
                           title="Por qué no entran en el cálculo")
        if s1.open:
            with s1:
                a, b = st.columns([2, 1])
                m = pd.DataFrame(p["markets"]).sort_values("Prob", ascending=False)
                m["Cuota justa"] = 1 / m["Prob"]
                m["Prob"] = (m["Prob"] * 100).round(1)
                a.dataframe(m, hide_index=True, height=460, column_config=PROB_COL)
                mat = p["matrix"]
                top = sorted(((mat[x, y], f"{x}-{y}") for x in range(6) for y in range(6)), reverse=True)[:8]
                b.markdown("**Resultados más probables**")
                b.dataframe(pd.DataFrame([(s, pct(v)) for v, s in top], columns=["Marcador", "Prob"]), hide_index=True)
                b.markdown(f"**Forma liga (últ. 5):** {home} `{form(df, home)}` · {away} `{form(df, away)}`")

                st.markdown("#### 🧮 Calculadora: cualquier estadística y cualquier línea")
                mdl = models[div]
                k1, k2, k3, k4 = st.columns(4)
                stat = k1.selectbox("Estadística", ["Goles"] + list(mdl.stats), key="calc_stat")
                amb = k2.selectbox("De quién", ["Total", "Local", "Visitante"], key="calc_amb")
                if stat == "Goles":
                    lh, la = p["xG local"], p["xG visitante"]
                else:
                    sm = mdl.stats[stat]
                    lh, la = sm.expect(home, away)
                lam = {"Total": lh + la, "Local": lh, "Visitante": la}[amb]
                line = k3.number_input("Línea (ej. 6.5)", 0.5, 150.5, float(np.floor(lam)) + 0.5, 1.0,
                                       key=f"calc_line_{stat}_{amb}_{i}")
                casa = k4.number_input("Cuota de tu casa (opcional)", 0.0, 100.0, 0.0, 0.05, key="calc_casa")
                near = sorted({max(0.5, float(np.floor(lam)) + 0.5 + d) for d in range(-3, 4)} | {line})
                if stat == "Goles":
                    tbl = goal_lines(p["matrix"], amb, near)
                else:
                    tbl = line_probs(lam, {"Total": sm.r, "Local": sm.rh, "Visitante": sm.ra}[amb], near)
                sel_ = tbl[tbl["Línea"] == line].iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric(f"{stat} esperados ({amb.lower()})", f"{lam:.2f}")
                c2.metric(f"Más de {line:g}", pct(sel_["Más de"]), f'cuota justa {1 / max(sel_["Más de"], 1e-9):.2f}',
                          delta_color="off")
                c3.metric(f"Menos de {line:g}", pct(sel_["Menos de"]), f'cuota justa {1 / max(sel_["Menos de"], 1e-9):.2f}',
                          delta_color="off")
                if casa > 1:
                    ev_mas, ev_menos = sel_["Más de"] * casa - 1, sel_["Menos de"] * casa - 1
                    st.info(f"Con cuota {casa:.2f}: apostar a **Más de {line:g}** rinde {ev_mas:+.1%} a la larga; "
                            f"a **Menos de {line:g}** {ev_menos:+.1%}. Positivo = la casa paga más de lo justo según el modelo.")
                st.dataframe(tbl.assign(**{"Cuota justa más": 1 / tbl["Más de"].clip(lower=1e-9),
                                           "Cuota justa menos": 1 / tbl["Menos de"].clip(lower=1e-9),
                                           "Más de": (tbl["Más de"] * 100).round(1), "Menos de": (tbl["Menos de"] * 100).round(1)}),
                             hide_index=True, column_config={"Más de": st.column_config.NumberColumn("Más de %", format="%.1f%%"),
                                                             "Menos de": st.column_config.NumberColumn("Menos de %", format="%.1f%%"),
                                                             "Cuota justa más": st.column_config.NumberColumn(format="%.2f"),
                                                             "Cuota justa menos": st.column_config.NumberColumn(format="%.2f")})
                st.caption("Cuota justa = 1 ÷ probabilidad: es lo mínimo que debería pagar la casa para no perder a la larga. "
                           "Goles: anclados a las cuotas del mercado. Resto: estadísticas de liga (local en casa, visitante fuera), "
                           "comprobado en backtest: cuando dice 75 % sale ≈75 %.")
        for tab, side, name in ((s2, "home", home), (s3, "away", away)):
            if tab.open:
                with tab:
                    if side in teams:
                        render_team(teams[side]["id"], name, f"m_{side}", slug)
                    else:
                        st.info("No se encontró el equipo en ESPN.")
        if s4.open:
            with s4:
                if not ev:
                    st.caption("No se encontró este partido en ESPN.")
                else:
                    lu = data.lineups(slug, ev["id"])
                    cols = st.columns(2)
                    for col, side in zip(cols, ("home", "away")):
                        with col:
                            t = teams[side]
                            st.markdown(f"### {t['displayName']}")
                            sq = data.squad(liga_eq(t["id"], slug), t["id"])
                            if lu and side in lu:
                                st.success(", ".join(lu[side][1]), title=f"Alineación confirmada ({lu[side][0]})")
                            elif not sq.empty:
                                st.info(", ".join(data.probable_xi(sq)["Jugador"]), title="Alineación probable (titularidades, sin lesionados)")
                            if not sq.empty:
                                inj = sq[sq["Lesión"] != ""]
                                if not inj.empty:
                                    st.error(", ".join(f"{x.Jugador} ({x.Lesión})" for x in inj.itertuples()), title="Bajas / dudas")
        if s5.open:
            with s5:
                h2h = df[((df.HomeTeam == home) & (df.AwayTeam == away)) | ((df.HomeTeam == away) & (df.AwayTeam == home))].tail(8)
                if h2h.empty:
                    st.caption("Sin enfrentamientos en las últimas temporadas de esta liga.")
                else:
                    st.dataframe(h2h[["Date", "HomeTeam", "FTHG", "FTAG", "AwayTeam", "HC", "AC", "HY", "AY"]]
                                 .rename(columns={"Date": "Fecha", "HomeTeam": "Local", "FTHG": "GL", "FTAG": "GV", "AwayTeam": "Visitante",
                                                  "HC": "CórnL", "AC": "CórnV", "HY": "AmL", "AY": "AmV"}), hide_index=True)
                    hw = ((h2h.HomeTeam == home) & (h2h.FTR == "H")) | ((h2h.AwayTeam == home) & (h2h.FTR == "A"))
                    aw = ((h2h.HomeTeam == away) & (h2h.FTR == "H")) | ((h2h.AwayTeam == away) & (h2h.FTR == "A"))
                    st.markdown(f"**{home}** {hw.sum()} · empates {(h2h.FTR == 'D').sum()} · **{away}** {aw.sum()} — "
                                f"media goles {(h2h.FTHG + h2h.FTAG).mean():.2f}, córners {(h2h.HC + h2h.AC).mean():.1f}")

# ===== Equipos =====
if T_EQ.open:
    with T_EQ:
        lg = st.selectbox("Liga", [s for s in E.COMPS if s in SLUG.values() and s not in UEFA], format_func=E.COMPS.get, key="eq_liga")
        m = season(lg)
        teams = dict(zip(m.HomeTeam, m.home_id)) | dict(zip(m.AwayTeam, m.away_id))
        name = st.selectbox("Equipo", sorted(teams), key="eq_team")
        st.header(name)
        render_team(teams[name], name, "eq", lg)

# ===== Jugadores =====
if T_JUG.open:
    with T_JUG:
        lg = st.selectbox("Liga", [s for s in E.COMPS if s in SLUG.values() and s not in UEFA], format_func=E.COMPS.get, key="jug_liga")
        P = league_players(lg)
        if P.empty:
            st.info("Sin datos de jugadores.")
        else:
            for c in ("Tiros", "A puerta", "Amarillas", "Faltas", "Asist"):
                P[f"{c}/PJ"] = (P[c] / P["PJ"].clip(lower=1)).round(2)
            c1, c2, c3 = st.columns(3)
            by = c1.selectbox("Ordenar por", ["Goles", "Asist", "Tiros", "A puerta", "Amarillas", "Rojas", "Faltas",
                                              "Goles/PJ", "Tiros/PJ", "A puerta/PJ", "Amarillas/PJ", "Faltas/PJ"])
            pos = c2.multiselect("Posición", sorted(P["Pos"].unique()))
            pjmin = c3.number_input("Mínimo de partidos", 0, 50, 3)
            Q = P[(P["PJ"] >= pjmin) & (P["Pos"].isin(pos) if pos else True)].sort_values(by, ascending=False)
            st.dataframe(Q[["Jugador", "Equipo", "Pos", "PJ", "Titular", by] + [c for c in Q.columns if c not in
                            ("Jugador", "Equipo", "Pos", "PJ", "Titular", by)]].head(100), hide_index=True, height=600)
            st.caption("Estadísticas de liga (ESPN). Para estadísticas por competición y casa/fuera de un equipo: pestaña Equipos → Jugadores.")

# ===== Ligas =====
if T_LIG.open:
    with T_LIG:
        lg = st.selectbox("Liga", list(LNAME), format_func=LNAME.get, key="lig_liga")
        df = res[lg]
        cur = df[df["Season"] == data.SEASONS[-1]] if "Season" in df else df
        cond = st.segmented_control("Condición", ["General", "Casa", "Fuera"], default="General", key="lig_cond")
        rows = []
        for t in sorted(set(cur.HomeTeam) | set(cur.AwayTeam)):
            h = cur[cur.HomeTeam == t] if cond != "Fuera" else cur.iloc[0:0]
            a = cur[cur.AwayTeam == t] if cond != "Casa" else cur.iloc[0:0]
            n = len(h) + len(a)
            if not n:
                continue
            gf, gc = h.FTHG.sum() + a.FTAG.sum(), h.FTAG.sum() + a.FTHG.sum()
            tot = pd.concat([h.FTHG + h.FTAG, a.FTHG + a.FTAG])
            row = {"Equipo": t, "PJ": n, "Pts": 3 * ((h.FTR == "H").sum() + (a.FTR == "A").sum()) + (h.FTR == "D").sum() + (a.FTR == "D").sum(),
                   "GF": gf, "GC": gc, "DG": gf - gc, "Goles/p": gf / n, "Encajados/p": gc / n,
                   "Tiros/p": (h.HS.sum() + a.AS.sum()) / n, "A puerta/p": (h.HST.sum() + a.AST.sum()) / n,
                   "Córners/p": (h.HC.sum() + a.AC.sum()) / n, "Amarillas/p": (h.HY.sum() + a.AY.sum()) / n,
                   "Faltas/p": (h.HF.sum() + a.AF.sum()) / n,
                   "+2.5 %": (tot > 2.5).mean() * 100,
                   "Ambos marcan %": pd.concat([(h.FTHG > 0) & (h.FTAG > 0), (a.FTHG > 0) & (a.FTAG > 0)]).mean() * 100,
                   "Forma": form(cur, t)}
            if "HxG" in cur:
                row["xG/p"] = (h.HxG.sum() + a.AxG.sum()) / n
                row["xGC/p"] = (h.AxG.sum() + a.HxG.sum()) / n
            rows.append(row)
        tab = pd.DataFrame(rows).sort_values(["Pts", "DG", "GF"], ascending=False).round(2)
        tab.insert(0, "#", range(1, len(tab) + 1))
        st.dataframe(tab, hide_index=True, height=740)


# ===== En vivo =====
@st.fragment(run_every="30s")
def live(slugs):
    board = E.live_board(slugs, ttl=20)
    st.caption(f"Actualizado {time.strftime('%H:%M:%S')} · se refresca solo cada 30 s mientras esta pestaña está abierta")
    groups = {"in": [], "pre": [], "post": []}
    for slug, e in board:
        groups.setdefault(e["status"]["type"]["state"], []).append((slug, e))
    for state, title in (("in", "En juego"), ("pre", "Hoy, próximos"), ("post", "Finalizados hoy")):
        evs = groups.get(state, [])
        st.subheader(f"{title} ({len(evs)})")
        for slug, e in sorted(evs, key=lambda x: x[1]["date"]):
            c = e["competitions"][0]
            side = {x["homeAway"]: x for x in c["competitors"]}
            names = {x["team"]["id"]: x["team"]["displayName"] for x in c["competitors"]}
            with st.container(border=True):
                hdr = (f'**{side["home"]["team"]["displayName"]} {side["home"].get("score", "")} - '
                       f'{side["away"].get("score", "")} {side["away"]["team"]["displayName"]}**')
                when = e["status"]["type"].get("shortDetail", "") if state != "pre" else \
                    pd.Timestamp(e["date"]).tz_convert("Europe/Madrid").strftime("%H:%M")
                st.markdown(f"{hdr} · `{when}` · {E.COMPS.get(slug, slug)}")
                if state == "pre":
                    continue
                stats = {}
                for k, lab in (("totalShots", "Tiros"), ("shotsOnTarget", "A puerta"), ("wonCorners", "Córners"),
                               ("possessionPct", "Posesión %"), ("foulsCommitted", "Faltas")):
                    stats[lab] = [E._stat(side["home"], k), E._stat(side["away"], k)]
                cards = {"Amarillas": [0, 0], "Rojas": [0, 0]}
                evlist = []
                for d in c.get("details", []):
                    txt = d.get("type", {}).get("text", "")
                    i = 0 if d.get("team", {}).get("id") == side["home"]["team"]["id"] else 1
                    if "Yellow" in txt:
                        cards["Amarillas"][i] += 1
                    if "Red" in txt:
                        cards["Rojas"][i] += 1
                    icon = "⚽" if "Goal" in txt or "Scored" in txt else "🟥" if "Red" in txt else "🟨" if "Yellow" in txt else "•"
                    who = ", ".join(x["displayName"] for x in d.get("athletesInvolved", []))
                    evlist.append(f'{d.get("clock", {}).get("displayValue", "")} {icon} {who} ({names.get(d.get("team", {}).get("id"), "")})')
                stats.update(cards)
                a, b = st.columns([1, 1])
                with a:
                    cmp_bars([(k, h, v, ".0f") for k, (h, v) in stats.items()])
                b.markdown("\n".join(f"- {x}" for x in evlist) or "_Sin incidencias_")


if T_LIVE.open:
    with T_LIVE:
        default = [s for s in E.COMPS if s in SLUG.values()]  # ya incluye UEFA
        chosen = st.multiselect("Competiciones", list(E.COMPS), default, format_func=E.COMPS.get, key="live_comps")
        live(chosen)

# ===== Alertas =====
if watcher.LOCAL and T_AL.open:
    with T_AL:
        cfg = watcher.load_cfg()
        state = json.loads(watcher.STATE.read_text("utf-8")) if watcher.STATE.exists() else {}
        ago = time.time() - state.get("ultima_vuelta", 0)
        if ago < 120:
            st.success(f"Vigilante activo (última comprobación hace {ago:.0f} s).")
        else:
            st.error("El vigilante no está en marcha. Ciérralo todo y abre iniciar.bat, que lo arranca junto a la app.")
        st.markdown(f"""**Cómo recibir los avisos en el móvil:**
1. Instala la app **ntfy** (Google Play / F-Droid).
2. Pulsa ➕ y suscríbete al tema: `{cfg['topic']}`
3. En el PC también puedes verlos en el navegador: https://ntfy.sh/{cfg['topic']}""")
        if st.button("Enviar notificación de prueba", icon=":material/notifications:"):
            try:
                watcher.send(cfg["topic"], "Prueba ⚽", "Si ves esto, las alertas funcionan.")
                st.toast("Enviada")
            except Exception as e:
                st.error(f"No se pudo enviar: {e}")
        # partidos elegibles: los próximos de las 12 ligas + los ya elegidos (aunque estén en juego)
        cand = {str(r["id"]): {"slug": r["slug"], "label": f'{r["Date"]:%d/%m} {r["Time"]} · {LNAME[r["Div"]]} · {r["HomeTeam"]} - {r["AwayTeam"]}'}
                for _, r in fx.iterrows()}
        cand = {**cfg.get("partidos", {}), **cand}
        with st.form("alertas"):
            activo = st.toggle("Alertas activadas", cfg["activo"])
            modo = st.radio("¿De qué partidos quieres avisos?", watcher.MODOS, watcher.MODOS.index(cfg.get("modo", watcher.MODOS[0])))
            elegidos = st.multiselect("1) Partidos que quiero seguir", list(cand), [k for k in cfg.get("partidos", {}) if k in cand],
                                      format_func=lambda k: cand[k]["label"], placeholder="Elige uno o varios partidos")
            eq = st.text_input("2) Equipos (separados por comas, p. ej.: real madrid, betis)", cfg.get("equipos", ""))
            comps = st.multiselect("3) Competiciones", list(E.COMPS), [c for c in cfg["competiciones"] if c in E.COMPS],
                                   format_func=E.COMPS.get, help="Se usan en las opciones 2 y 3.")
            st.markdown("**Qué avisos quieres** (solo llegan los que marques)")
            ev = st.pills("Avisarme de", watcher.EVENTOS, selection_mode="multi", default=cfg["eventos"])
            st.markdown("**Umbrales de estadísticas** (0 = desactivado): un aviso cuando el total del partido llega a ese número, "
                        "p. ej. Córners totales 9")
            cols = st.columns(3)
            um = {}
            for j, name in enumerate(watcher.UMBRALES):
                um[name] = cols[j % 3].number_input(name, 0, 60, int(cfg.get("umbrales", {}).get(name, 0)), key=f"um_{name}")
            if st.form_submit_button("Guardar", type="primary"):
                watcher.save_cfg({**cfg, "activo": activo, "modo": modo, "partidos": {k: cand[k] for k in elegidos},
                                  "eventos": ev, "competiciones": comps, "equipos": eq,
                                  "umbrales": {k: v for k, v in um.items() if v}})
                st.toast("Alertas guardadas: el vigilante las aplica en la siguiente vuelta (≤30 s)")

st.caption("⚠️ Las probabilidades son estimaciones estadísticas, no garantías. Apuesta solo lo que puedas permitirte perder. +18.")
