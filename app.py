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

LNAME = {**{d: v[0] for d, v in data.LEAGUES.items()}, **data.ESPN_ONLY}
SLUG = {**{d: v[1] for d, v in data.LEAGUES.items()}, **{s: s for s in data.ESPN_ONLY}}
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


def comps_for(slug):
    """Liga + copas del mismo país + competiciones UEFA (no hace falta descargar las 23)."""
    pre = slug.split(".")[0]
    return [s for s in E.COMPS if s.split(".")[0] == pre or s.startswith("uefa.")]


@st.cache_resource(ttl=3 * 3600, show_spinner="Descargando estadísticas…")
def load():
    with ThreadPoolExecutor(5) as ex:
        res = dict(zip(data.LEAGUES, ex.map(data.results, data.LEAGUES)))
    allm = matches(list(SLUG.values()))  # las 12 ligas en ESPN: calendario completo
    for slug in data.ESPN_ONLY:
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
    return E.team_log(matches(comps_for(slug)), team_id)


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
    st.caption(f"{len(L)} partidos · forma (últ. 5): `{''.join(L['Resultado'].tail(5))}`")
    t1, t2, t3, t4 = st.tabs(["Totales y medias", "Por competición", "Partidos", "Jugadores"])
    with t1:
        s = E.team_summary(L)
        idx = [i for o in ORDER for i in (o, f"{o} (rival)") if i in s.index]
        st.dataframe(s.loc[idx], height=min(38 * len(idx) + 70, 1000))
        st.caption("«(rival)» = lo que hace el contrario contra este equipo: goles encajados, tiros recibidos, etc.")
    with t2:
        cols = [c for c in ["Goles", "Goles (rival)", "Tiros", "Tiros a puerta", "Córners", "Córners (rival)", "Faltas",
                            "Amarillas", "Rojas", "Fueras de juego", "Paradas", "Posesión %"] if c in L]
        g = L.groupby(["Competición", "Condición"])
        tab = g[cols].mean().round(2)
        tab.insert(0, "PJ", g.size())
        tab.insert(1, "V-E-D", g["Resultado"].agg(lambda r: f'{(r == "V").sum()}-{(r == "E").sum()}-{(r == "D").sum()}'))
        st.dataframe(tab)
        st.caption("Medias por partido según competición y si juega en casa o fuera.")
    with t3:
        st.dataframe(L.sort_values("Fecha", ascending=False), hide_index=True)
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

tabs = st.tabs(["🎯 Mejores apuestas", "📊 Partido", "👥 Equipos", "🧍 Jugadores", "🏆 Ligas", "🔴 En vivo", "🔔 Alertas"],
               key="main_tabs", on_change="rerun")

# ===== Mejores apuestas =====
if tabs[0].open:
    with tabs[0]:
        f = picks[picks["Liga"].isin(ligas) & picks["Tipo"].isin(tipos) & (picks["Prob"] >= pmin)
                  & (picks["Cuota justa"] >= cmin)]
        orden = st.segmented_control("Ordenar por", ["Próximos partidos primero", "Más probables primero"],
                                     default="Próximos partidos primero", key="orden")
        f = f.sort_values(["ko", "Prob"], ascending=[True, False]) if orden != "Más probables primero"             else f.sort_values("Prob", ascending=False)
        st.subheader(f"Apuestas más probables ({len(f)})")
        st.caption("Goles anclados a las cuotas del mercado cuando las hay; córners/tarjetas por estadísticas. "
                   "Austria, Noruega y Suecia: solo estadísticas (sin cuotas). 'Mejor cuota' incluye Betfair y casas no españolas.")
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

# ===== Partido =====
if tabs[1].open:
    with tabs[1]:
        if fx.empty:
            st.info("No hay partidos próximos.")
            st.stop()
        dname = lambda d: f'{["lun", "mar", "mié", "jue", "vie", "sáb", "dom"][d.weekday()]} {d:%d/%m}'
        dias = ["Todos"] + [dname(pd.Timestamp(d)) for d in sorted(fx["Date"].unique())]
        f1, f2 = st.columns(2)
        dia = f1.selectbox("Día", dias, key="p_dia")
        liga = f2.selectbox("Liga", ["Todas"] + sorted({LNAME[d] for d in fx["Div"]}), key="p_liga")
        sub = fx[((fx["Date"].map(dname) == dia) | (dia == "Todos")) & ((fx["Div"].map(LNAME) == liga) | (liga == "Todas"))]
        if sub.empty:
            st.info("No hay partidos con ese filtro.")
            st.stop()
        labels = {i: f'{r["Date"]:%d/%m} {r["Time"]} · {LNAME[r["Div"]]} · {r["HomeTeam"]} - {r["AwayTeam"]}' for i, r in sub.iterrows()}
        sel = st.selectbox(f"Partido ({len(labels)})", list(labels.values()), key="p_sel")
        i = next(k for k, v in labels.items() if v == sel)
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

        st.header(f"{home} vs {away}")
        c = st.columns(6)
        c[0].metric(f"Gana {home}", pct(mk["1 (gana local)"]))
        c[1].metric("Empate", pct(mk["X (empate)"]))
        c[2].metric(f"Gana {away}", pct(mk["2 (gana visitante)"]))
        c[3].metric("Goles esperados", f'{p["xG local"]:.2f} - {p["xG visitante"]:.2f}',
                    help=f'Fuente: {p["fuente goles"]}. Solo estadísticas: {p["modelo xG"][0]:.2f} - {p["modelo xG"][1]:.2f}')
        c[4].metric("Córners esperados", f'{p.get("córners local", 0):.1f} - {p.get("córners visitante", 0):.1f}')
        c[5].metric("Amarillas esperadas", f'{p.get("tarjetas local", 0):.1f} - {p.get("tarjetas visitante", 0):.1f}')

        s1, s6, s2, s3, s4, s5 = st.tabs(["Mercados", "Contexto y estilo", f"🏠 {home}", f"✈️ {away}", "Alineaciones y bajas", "Cara a cara"])
        with s6:
            st.markdown("**Clasificación, forma y rendimiento contra rivales de nivel parecido** (liga, temporada actual)")
            st.dataframe(features.context(df, home, away))
            st.caption("«Nivel del rival hoy»: en qué tercio de la tabla está el rival. Debajo, cómo le ha ido a cada equipo "
                       "jugando en su condición de hoy (casa/fuera) contra rivales de ese tercio.")
            if teams:
                st.markdown("**Forma de jugar** (medias por partido, todas las competiciones de la temporada)")
                cols = st.columns(2)
                for col, side in zip(cols, ("home", "away")):
                    lg_, _ = tlog(teams[side]["id"], slug)
                    with col:
                        st.markdown(f"**{teams[side]['displayName']}**")
                        if lg_.empty:
                            st.caption("Sin datos.")
                            continue
                        prof, tags = E.style(lg_)
                        if tags:
                            st.info(" · ".join(tags))
                        st.dataframe(prof.rename("Valor"))
                st.caption("Etiquetas orientativas por umbrales fijos. Las transiciones se aproximan con poca posesión + muchos goles: "
                           "no hay datos públicos gratuitos de contraataques.")
            st.warning("Estos factores se muestran pero no cambian la probabilidad: en el backtest (7.000 partidos) no mejoraron "
                       "de forma fiable lo que ya dicen las cuotas (las casas ya los tienen en cuenta). Ver backtest_contexto.py.",
                       title="Por qué no entran en el cálculo")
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
            with tab:
                if side in teams:
                    render_team(teams[side]["id"], name, f"m_{side}", slug)
                else:
                    st.info("No se encontró el equipo en ESPN.")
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
                        sq = data.squad(slug, t["id"])
                        if lu and side in lu:
                            st.success(", ".join(lu[side][1]), title=f"Alineación confirmada ({lu[side][0]})")
                        elif not sq.empty:
                            st.info(", ".join(data.probable_xi(sq)["Jugador"]), title="Alineación probable (titularidades, sin lesionados)")
                        if not sq.empty:
                            inj = sq[sq["Lesión"] != ""]
                            if not inj.empty:
                                st.error(", ".join(f"{x.Jugador} ({x.Lesión})" for x in inj.itertuples()), title="Bajas / dudas")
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
if tabs[2].open:
    with tabs[2]:
        lg = st.selectbox("Liga", [s for s in E.COMPS if s in SLUG.values()], format_func=E.COMPS.get, key="eq_liga")
        m = season(lg)
        teams = dict(zip(m.HomeTeam, m.home_id)) | dict(zip(m.AwayTeam, m.away_id))
        name = st.selectbox("Equipo", sorted(teams), key="eq_team")
        st.header(name)
        render_team(teams[name], name, "eq", lg)

# ===== Jugadores =====
if tabs[3].open:
    with tabs[3]:
        lg = st.selectbox("Liga", [s for s in E.COMPS if s in SLUG.values()], format_func=E.COMPS.get, key="jug_liga")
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
if tabs[4].open:
    with tabs[4]:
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
                a.dataframe(pd.DataFrame(stats, index=["Local", "Visitante"]).T, height=290)
                b.markdown("\n".join(f"- {x}" for x in evlist) or "_Sin incidencias_")


if tabs[5].open:
    with tabs[5]:
        default = [s for s in E.COMPS if s in SLUG.values()] + ["uefa.champions", "uefa.europa", "uefa.europa.conf"]
        chosen = st.multiselect("Competiciones", list(E.COMPS), default, format_func=E.COMPS.get, key="live_comps")
        live(chosen)

# ===== Alertas =====
if tabs[6].open:
    with tabs[6]:
        if not watcher.LOCAL:
            st.info("Las alertas push las envía el vigilante del PC (iniciar.bat): se configuran desde la app del ordenador "
                    "(http://localhost:8501). Para recibirlas, suscríbete en la app ntfy al tema que aparece allí.",
                    title="Alertas")
            st.stop()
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
