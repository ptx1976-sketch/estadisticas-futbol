"""App de estadísticas y apuestas de fútbol. Ejecuta: streamlit run app.py (o iniciar.bat)"""
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

import importlib, os, sys
# Streamlit Cloud, tras un git push, vuelve a ejecutar app.py pero deja en memoria los módulos viejos
# (ImportError con funciones nuevas). Recargamos los nuestros si su archivo cambió; orden: data antes que espn_data.
for _n in ("data", "espn_data", "model", "features"):
    _m = sys.modules.get(_n)
    if _m and os.path.getmtime(_m.__file__) > getattr(_m, "_cargado", 0):
        _m = importlib.reload(_m)
        _m._cargado = time.time()

import data
import espn_data as E
import features
from model import LeagueModel, form, goal_lines, line_probs

st.set_page_config(page_title="Apuestas fútbol: estadísticas", page_icon="⚽", layout="wide", initial_sidebar_state="collapsed")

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
            out.append(sq.assign(Equipo=name, team_id=tid))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def pct(x):
    return f"{x * 100:.0f}%"


def logo(team_id):
    return f"https://a.espncdn.com/i/teamlogos/soccer/500/{team_id}.png"


# ---------- estilo: menús y listas de una app de resultados (barra superior, pestañas, filas tocables) ----------
_CSS = """<style>
.cmp{display:grid;grid-template-columns:3.2rem 1fr 3.2rem;align-items:center;font-size:.9rem;margin:.35rem 0 .1rem}
.cmp b{text-align:center}.cmp span{text-align:center;opacity:.75;font-size:.8rem}
.bars{display:grid;grid-template-columns:1fr 1fr;gap:4px;height:6px}
.bars div{background:#2A3140;border-radius:3px;display:flex;overflow:hidden}.bars .h{justify-content:flex-end}
.bars .h i{background:#3D6BFF}.bars .a i{background:#2EC4A6}
.win{display:flex;height:28px;border-radius:6px;overflow:hidden;font-size:.8rem;font-weight:600;color:#fff}
.win div{display:flex;align-items:center;justify-content:center;min-width:2.6rem}
</style>"""

GLOBAL_CSS = """<style>
.block-container{padding-top:3.4rem;max-width:1100px}
[class*="st-key-fila_mh"],[class*="st-key-fila_lg_"]{border-top:none!important}
/* barra superior */
.topbar{display:flex;align-items:center;gap:.55rem;background:linear-gradient(90deg,#16213F,#2B4BD1);
  color:#fff;padding:.6rem .9rem;border-radius:12px}
.topbar b{font-size:1.08rem;letter-spacing:.2px}.topbar span{margin-left:auto;opacity:.8;font-size:.78rem}
/* menú principal: pestañas con subrayado, desplazables en el móvil */
.st-key-topnav [data-testid="stButtonGroup"]>div{flex-wrap:nowrap;overflow-x:auto;gap:0;width:100%;
  border-bottom:1px solid #2A3140;scrollbar-width:none}
.st-key-topnav button{border:none!important;border-radius:0!important;background:transparent!important;
  box-shadow:none!important;border-bottom:3px solid transparent!important;padding:.45rem .8rem!important;
  white-space:nowrap;color:#AAB2C2!important;font-weight:600;flex:0 0 auto!important;min-width:max-content!important;width:auto!important}
.st-key-topnav [data-testid="stButtonGroup"],.st-key-topnav [data-testid="stButtonGroup"] *{max-width:none}
.st-key-topnav{overflow-x:auto;scrollbar-width:none}
@media (max-width:640px){.forma i{width:16px;height:16px;font-size:.6rem}.mh-eq{font-size:.85rem}.mh-eq img{width:44px;height:44px}}
.st-key-topnav button[kind="segmented_controlActive"],.st-key-topnav button[data-testid="stBaseButton-segmented_controlActive"]{
  border-bottom-color:#3D6BFF!important;color:#fff!important}
/* sub-pestañas (partido, equipo, liga) */
.stTabs [data-baseweb="tab-list"]{overflow-x:auto;scrollbar-width:none;gap:.2rem}
.stTabs [data-baseweb="tab"]{font-weight:600;white-space:nowrap;padding:0 .55rem}
/* tarjetas de competición y filas tocables */
.cab{display:flex;align-items:center;gap:.5rem;font-weight:700;font-size:.86rem;padding:.25rem .3rem}
.cab small{opacity:.55;font-weight:500}.cab .fl{font-size:1.05rem}.cab i{margin-left:auto;opacity:.5;font-style:normal}
.fila{display:grid;grid-template-columns:3.1rem 1fr auto;align-items:center;gap:.6rem;padding:.4rem .3rem}
.fila .hora{text-align:center;font-size:.76rem;opacity:.75;border-right:1px solid #2A3140;line-height:1.35;padding-right:.4rem}
.fila .hora.vivo{color:#FF4D5E;opacity:1;font-weight:700}
.fila .eq div{display:flex;align-items:center;gap:.45rem;font-size:.9rem;line-height:1.6;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fila img,.cab img{width:18px;height:18px;object-fit:contain}
.fila .pr{display:flex;flex-direction:column;text-align:right;font-size:.82rem;font-weight:700;line-height:1.6;min-width:2.2rem}
.fila .pr span{opacity:.55;font-weight:500}.fila .pr b.v{color:#2EC4A6}
.fila .tag{font-size:.68rem;background:#1F3A8A;color:#CFE0FF;border-radius:4px;padding:0 .3rem;margin-left:.2rem}
[class*="st-key-fila_"]{position:relative;border-radius:8px;border-top:1px solid #222938}
[class*="st-key-fila_"]:hover{background:#212839}
[class*="st-key-ir_"]{position:absolute!important;inset:0;z-index:3;margin:0!important;width:100%!important}
[class*="st-key-ir_"] button{width:100%;height:100%;opacity:0;cursor:pointer;min-height:0}
/* cabecera de partido / equipo */
.mh-liga{text-align:center;font-size:.8rem;opacity:.7;margin-bottom:.2rem}
.mh-eq{display:flex;flex-direction:column;align-items:center;gap:.35rem;padding:.4rem 0;text-align:center;font-weight:700;font-size:.92rem}
.mh-eq img{width:56px;height:56px;object-fit:contain}
.mh-c{text-align:center;padding-top:.8rem}.mh-c .h{font-size:1.6rem;font-weight:800}.mh-c small{opacity:.65}
.th{display:flex;align-items:center;gap:.9rem;padding:.3rem 0}.th img{width:64px;height:64px;object-fit:contain}
.th b{font-size:1.35rem}.th small{display:block;opacity:.65}
.forma{display:inline-flex;gap:3px;flex-wrap:wrap;justify-content:center;max-width:100%}.forma i{font-style:normal;width:20px;height:20px;border-radius:4px;display:inline-flex;
  align-items:center;justify-content:center;font-size:.7rem;font-weight:700;color:#fff}
.forma .V{background:#1FA45B}.forma .E{background:#7A8292}.forma .D{background:#D9364A}
.st-key-lado [data-testid="stButtonGroup"]>div{width:100%}.st-key-lado button{flex:1}
/* armonía y visibilidad: el mismo «activo» azul en pastillas y segmentos (el menú superior conserva su subrayado) */
.st-key-topnav button{font-size:.95rem!important;color:#C9D1E0!important}
[data-testid="stBaseButton-pillsActive"],[data-testid="stBaseButton-segmented_controlActive"]{
  background:#3D6BFF!important;border-color:#3D6BFF!important;color:#fff!important}
[data-testid="stBaseButton-pills"],[data-testid="stBaseButton-segmented_control"]{color:#C9D1E0!important;font-weight:600}
.stTabs [data-baseweb="tab"]{color:#AAB2C2;font-size:.95rem}.stTabs [aria-selected="true"]{color:#fff!important}
[data-testid="stCaptionContainer"]{color:#B3BBCB!important}
h3{font-size:1.15rem!important;margin-top:.6rem!important}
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




# ---------- navegación: secciones del menú + pila «atrás» (partido → equipo → liga → …) ----------
SECC = ["Partidos", "En directo", "Apuestas", "Equipos", "Jugadores", "Ligas"]
ICON = {"Partidos": "⚽", "En directo": "🔴", "Apuestas": "🎯", "Equipos": "👥", "Jugadores": "🧍", "Ligas": "🏆"}
VISTA = ("nav", "partido", "equipo", "liga")
FLAG = {"eng": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "esp": "🇪🇸", "ger": "🇩🇪", "ita": "🇮🇹", "fra": "🇫🇷", "ned": "🇳🇱", "por": "🇵🇹", "tur": "🇹🇷",
        "bel": "🇧🇪", "aut": "🇦🇹", "nor": "🇳🇴", "swe": "🇸🇪", "uefa": "🇪🇺"}
DIV = {v: k for k, v in SLUG.items()}  # slug ESPN -> clave de liga
ss = st.session_state
for _k, _v in (("nav", "Partidos"), ("partido", None), ("equipo", None), ("liga", None), ("hist", []), ("selgen", 0)):
    ss.setdefault(_k, _v)


def flag(slug):
    return FLAG.get(str(slug).split(".")[0], "⚽")


def esc(x):
    import html
    return html.escape(str(x))


def ir(seccion, **kw):
    """Abre una vista y guarda la actual para poder volver atrás."""
    ss["hist"] = (ss["hist"] + [{k: ss[k] for k in VISTA}])[-30:]
    ss["nav"] = seccion
    ss.update(kw)


def atras():
    if ss["hist"]:
        ss.update(ss["hist"].pop())
    else:
        ss.update({"partido": None, "equipo": None})


def cambio_nav():  # pulsar una sección del menú también se puede deshacer con «atrás»
    ss["hist"] = (ss["hist"] + [{**{k: ss[k] for k in VISTA}, "nav": ss.get("_nav", "Partidos")}])[-30:]


def boton_atras(key):
    st.button("Atrás", icon=":material/arrow_back:", type="tertiary", key=key, on_click=atras)


def fila(key, html_, on_click=None, args=(), kwargs=None, label="Abrir"):
    """Fila de lista entera tocable: el HTML se ve y un botón transparente la cubre (CSS st-key-ir_*)."""
    with st.container(key=f"fila_{key}", gap=None):
        st.html(html_)
        if on_click:
            st.button(label, key=f"ir_{key}", on_click=on_click, args=args, kwargs=kwargs or {})


def forma_html(s):
    return '<span class="forma">' + "".join(f'<i class="{c}">{c}</i>' for c in s) + "</span>" if s else ""


def dname(d):
    d = pd.Timestamp(d)
    return ("Hoy" if d == hoy else "Mañana" if d == hoy + pd.Timedelta(days=1) else
            f'{["lun", "mar", "mié", "jue", "vie", "sáb", "dom"][d.weekday()]} {d:%d/%m}')


def fila_partido(i, r, ctx, fecha=False):
    mk = {m["Mercado"]: m["Prob"] for m in preds[i]["markets"]}
    p1, px, p2 = mk["1 (gana local)"], mk["X (empate)"], mk["2 (gana visitante)"]
    cls = lambda p: "v" if p == max(p1, px, p2) else ""
    hora = f'{r["Time"]}<br><small>{dname(r["Date"])}</small>' if fecha else r["Time"]
    fila(f'p{r["id"]}_{ctx}',
         f'<div class="fila"><div class="hora">{hora}</div><div class="eq">'
         f'<div><img src="{logo(r["home_id"])}" alt="">{esc(r["HomeTeam"])}</div>'
         f'<div><img src="{logo(r["away_id"])}" alt="">{esc(r["AwayTeam"])}</div></div>'
         f'<div class="pr"><b class="{cls(p1)}">{p1 * 100:.0f}%</b><b class="{cls(p2)}">{p2 * 100:.0f}%</b></div></div>',
         ir, ("Partidos",), {"partido": r["id"]}, f'{r["HomeTeam"]} - {r["AwayTeam"]}')


def cab_liga(div, ctx, extra=""):
    fila(f"lg_{div}_{ctx}", f'<div class="cab"><span class="fl">{flag(SLUG[div])}</span>{esc(LNAME[div])}'
                            f'<small>{extra}</small><i>›</i></div>', ir, ("Ligas",), {"liga": div}, f"Abrir {LNAME[div]}")


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def team_ids(div):
    """Nombre del equipo en la tabla de la liga -> id ESPN (para abrir su ficha desde la clasificación)."""
    m = season(SLUG[div])
    ids = dict(zip(m.HomeTeam, m.home_id)) | dict(zip(m.AwayTeam, m.away_id))
    if div in data.LEAGUES:
        nm = data.name_map(m[m.estado == E.FINAL], load()[0][div])
        ids = {nm.get(k, k): v for k, v in ids.items()}
    return ids


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def all_teams():
    """id -> (nombre, slug) de todos los equipos (ligas primero; los de UEFA sin liga cubierta, al final)."""
    out = {}
    for s in sorted(SLUG.values(), key=lambda x: x in UEFA):
        m = season(s)
        for n, t in list(zip(m.HomeTeam, m.home_id)) + list(zip(m.AwayTeam, m.away_id)):
            out.setdefault(t, (n, s))
    return out


def pills_liga(opciones, key, fmt, **kw):
    """Selector de competición igual en todas las secciones (pastillas con bandera)."""
    return st.pills("Competición", opciones, required=True, key=key, format_func=fmt, label_visibility="collapsed", **kw)


def abrir_equipo(tid, name, slug, **kw):
    ir("Equipos", equipo=(tid, name, slug), **kw)


def sel_fila(key, fn):
    """Callback de st.dataframe(on_select): abre lo que indique la fila y deja la tabla sin selección."""
    rows = ss[key].selection.rows
    if rows:
        ss["selgen"] += 1
        fn(rows[0])


# ---------- bloques reutilizables ----------
def render_team(team_id, name, key, slug):
    log, pl = tlog(team_id, slug)
    if log.empty:
        st.info(f"Sin partidos jugados de {name} esta temporada en las competiciones cubiertas.")
        return
    comps = sorted(log["Competición"].unique())
    sel = st.pills("Competiciones", comps, selection_mode="multi", default=comps, key=f"{key}_comps_{team_id}",
                   label_visibility="collapsed")
    L = log[log["Competición"].isin(sel or comps)]
    P = pl[pl["Competición"].isin(sel or comps)] if not pl.empty else pl
    if slug in UEFA and not liga_de(team_id):
        st.caption("Su liga no está entre las cubiertas: solo partidos europeos.")
    st.html(f'<div style="font-size:.85rem;opacity:.85">{len(L)} partidos · forma {forma_html("".join(L["Resultado"].tail(5)))}</div>')
    t1, t2, t3, t4 = st.tabs(["Totales y medias", "Por competición", "Partidos", "Jugadores"],
                             key=f"{key}_tabs_{team_id}", on_change="rerun")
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
                cond = st.segmented_control("Condición", ["General", "Casa", "Fuera"], default="General", key=f"{key}_cond",
                                            label_visibility="collapsed")
                if cond in ("Casa", "Fuera"):
                    P = P[P["Condición"] == cond]
                st.dataframe(E.player_summary(P), hide_index=True, height=460)


def tabla_liga(div, key, resaltar=()):
    df = res[div]
    cur = df[df["Season"] == data.SEASONS[-1]] if "Season" in df else df
    cond = st.segmented_control("Condición", ["General", "Casa", "Fuera"], default="General", key=f"{key}_cond",
                                label_visibility="collapsed")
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
               "GF": gf, "GC": gc, "DG": gf - gc, "Forma": form(cur, t), "Goles/p": gf / n, "Encajados/p": gc / n,
               "Tiros/p": (h.HS.sum() + a.AS.sum()) / n, "A puerta/p": (h.HST.sum() + a.AST.sum()) / n,
               "Córners/p": (h.HC.sum() + a.AC.sum()) / n, "Amarillas/p": (h.HY.sum() + a.AY.sum()) / n,
               "Faltas/p": (h.HF.sum() + a.AF.sum()) / n,
               "+2.5 %": (tot > 2.5).mean() * 100,
               "Ambos marcan %": pd.concat([(h.FTHG > 0) & (h.FTAG > 0), (a.FTHG > 0) & (a.FTAG > 0)]).mean() * 100}
        if "HxG" in cur:
            row["xG/p"] = (h.HxG.sum() + a.AxG.sum()) / n
            row["xGC/p"] = (h.AxG.sum() + a.HxG.sum()) / n
        rows.append(row)
    if not rows:
        st.info("Aún no hay partidos jugados.")
        return
    tab = pd.DataFrame(rows).sort_values(["Pts", "DG", "GF"], ascending=False).round(2).reset_index(drop=True)
    tab.insert(0, "#", range(1, len(tab) + 1))
    names = list(tab["Equipo"])
    sty = tab.style.apply(lambda r: ["background-color:#22356E" if r["Equipo"] in resaltar else ""] * len(r), axis=1) \
        .format(precision=2)
    k = f'{key}_tab_{ss["selgen"]}'

    def abrir_fila(i):
        tid = team_ids(div).get(names[i])
        if tid:
            abrir_equipo(tid, names[i], SLUG[div])
    st.dataframe(sty, hide_index=True, height=min(36 * len(tab) + 40, 760), key=k, on_select=partial(sel_fila, k, abrir_fila),
                 selection_mode="single-row", column_config={"#": st.column_config.NumberColumn(width=30)})
    st.caption("Toca un equipo para abrir su ficha.")


# ---------- página ----------
res, models, fx = load()
picks, preds = all_picks()
# load() se guarda 3 h: al cambiar de día, quitar ya los partidos del día anterior (hora de Madrid)
hoy = pd.Timestamp.now(tz="Europe/Madrid").tz_localize(None).normalize()
fx = fx[fx["Date"] >= hoy]
picks = picks[picks["idx"].isin(fx.index)]

if "_goto" in ss:  # navegación pedida desde «En directo» (fragmento: no puede cambiar el menú en su propia ejecución)
    ir(**ss.pop("_goto"))

st.html(GLOBAL_CSS + _CSS)

# --- menú lateral: competiciones (como la lista de torneos de una app de resultados) ---
st.sidebar.markdown("**Competiciones**")
for _d in LNAME:
    st.sidebar.button(f"{flag(SLUG[_d])}  {LNAME[_d]}", key=f"sb_{_d}", type="tertiary", on_click=ir, args=("Ligas",),
                      kwargs={"liga": _d})
st.sidebar.caption("Fuentes: football-data.co.uk (resultados, xG, cuotas) · ESPN (copas, UEFA, jugadores, fueras de juego, "
                   "paradas, en vivo).")

# --- barra superior + buscador + menú principal ---
st.html(f'<div class="topbar">⚽ <b>Apuestas Fútbol</b><span>{dname(hoy)} · '
        f'{["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"][hoy.weekday()]} {hoy:%d/%m}</span></div>')
_eqs = all_teams()


def _buscar():
    t = ss.get("buscar")
    if t:
        abrir_equipo(t, *_eqs[t])
    ss["buscar"] = None


st.selectbox("Buscar equipo", list(_eqs), index=None, key="buscar", on_change=_buscar, label_visibility="collapsed",
             placeholder="🔍  Buscar equipo", format_func=lambda t: f"{_eqs[t][0]}  ·  {E.COMPS.get(_eqs[t][1], '')}")
with st.container(key="topnav"):
    st.segmented_control("Menú", SECC, key="nav", required=True, label_visibility="collapsed", on_change=cambio_nav,
                         format_func=lambda x: f"{ICON[x]} {x}")
NAV = ss["nav"]
ss["_nav"] = NAV


# ===== Partidos: lista por día y competición → ficha del partido =====
def lista_partidos():
    if fx.empty:
        st.info("No hay partidos próximos.")
        return
    dias = sorted(fx["Date"].unique())
    dia = st.pills("Día", dias, default=dias[0], required=True, key="p_dia", label_visibility="collapsed",
                   format_func=dname)
    sub = fx[fx["Date"] == dia]
    orden = {d: i for i, d in enumerate(LNAME)}
    for div, g in sorted(sub.groupby("Div", sort=False), key=lambda x: orden.get(x[0], 99)):
        with st.container(border=True, gap=None):
            cab_liga(div, f"d{pd.Timestamp(dia):%m%d}", f"{len(g)} partidos")
            for i, r in g.iterrows():
                fila_partido(i, r, "lst")
    st.caption("% = probabilidad de que gane cada equipo (en verde, el resultado más probable).")


def pagina_partido(mid):
    boton_atras("atras_p")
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

    with st.container(border=True, gap="xsmall"):
        cab_liga(div, "mh", f'{dname(r["Date"])} {r["Date"]:%d/%m}')
        with st.container(horizontal=True, vertical_alignment="top", wrap=False, gap="small"):
            for side, tid, name in (("home", r["home_id"], home), ("away", r["away_id"], away)):
                if side == "away":
                    with st.container(width="stretch"):
                        st.html(f'<div class="mh-c"><div class="h">{r["Time"]}</div><small>{dname(r["Date"])}</small></div>')
                with st.container(width="stretch"):
                    fila(f"mh{side}", f'<div class="mh-eq"><img src="{logo(tid)}" alt="">{esc(name)}'
                                      f'{forma_html(form(df, name))}</div>',
                         abrir_equipo, (teams[side]["id"] if side in teams else tid, name, slug), label=f"Ver {name}")
        st.caption("¿Quién gana?")
        win_bar(mk["1 (gana local)"], mk["X (empate)"], mk["2 (gana visitante)"])
        cmp_bars([("Goles esperados", p["xG local"], p["xG visitante"], ".2f"),
                  ("Córners esperados", p.get("córners local", np.nan), p.get("córners visitante", np.nan), ".1f"),
                  ("Amarillas esperadas", p.get("tarjetas local", np.nan), p.get("tarjetas visitante", np.nan), ".1f")])
        st.caption(f'Goles: {p["fuente goles"]}. Solo estadísticas: {p["modelo xG"][0]:.2f} - {p["modelo xG"][1]:.2f}')

    tR, tA, tE, tL, tH, tC = st.tabs(["Resumen", "Apuestas", "Estadísticas", "Alineaciones", "Cara a cara", "Clasificación"],
                                     key=f"pt_{mid}", on_change="rerun")
    if tR.open:
        with tR:
            a, b = st.columns([1, 2])
            mat = p["matrix"]
            top = sorted(((mat[x, y], f"{x}-{y}") for x in range(6) for y in range(6)), reverse=True)[:6]
            a.markdown("**Resultados más probables**")
            a.dataframe(pd.DataFrame([(s, pct(v)) for v, s in top], columns=["Marcador", "Prob"]), hide_index=True)
            b.markdown("**Mejores selecciones del partido**")
            m = pd.DataFrame(p["markets"]).sort_values("Prob", ascending=False).head(6)
            m["Cuota justa"] = 1 / m["Prob"]
            m["Prob"] = (m["Prob"] * 100).round(1)
            b.dataframe(m[[c for c in ("Mercado", "Prob", "Cuota", "Cuota justa") if c in m]], hide_index=True,
                        column_config=PROB_COL)
            st.markdown("**Clasificación, forma y rendimiento contra rivales de nivel parecido** (liga, temporada actual)")
            st.table(features.context(df, home, away))  # st.table se ajusta al ancho del móvil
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
    if tA.open:
        with tA:
            ce = filas_estrella(fx.loc[[i]])
            st.markdown(f"**⭐ Cuotas estrella del partido ({len(ce)})**")
            if ce.empty:
                st.caption(f"Ninguna selección de cuota ≥ {features.CUOTA_MIN:.2f} suma {features.ESTRELLA_MIN_PTS} puntos netos.")
            else:
                st.dataframe(ce.drop(columns=["idx", "Fecha y hora", "Liga", "Partido"]).assign(Prob=lambda d: (d.Prob * 100).round(1)),
                             hide_index=True, column_config={**PROB_COL, **ESTRELLA_COLS})
            st.markdown("**Todos los mercados**")
            m = pd.DataFrame(p["markets"]).sort_values("Prob", ascending=False)
            m["Cuota justa"] = 1 / m["Prob"]
            m["Prob"] = (m["Prob"] * 100).round(1)
            grupos = ["Todos"] + [g for g in m["Tipo"].unique()] if "Tipo" in m else ["Todos"]
            gsel = st.pills("Mercado", grupos, default="Todos", required=True, key=f"mg_{mid}", label_visibility="collapsed")
            st.dataframe(m if gsel == "Todos" else m[m["Tipo"] == gsel], hide_index=True, height=420, column_config=PROB_COL)

            with st.expander("Calculadora: cualquier estadística y cualquier línea", icon=":material/calculate:", expanded=True):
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
    if tE.open:
        with tE:
            with st.container(key="lado"):
                side = st.segmented_control("Equipo", ["home", "away"], default="home", required=True, key=f"lado_{mid}",
                                            format_func={"home": home, "away": away}.get, label_visibility="collapsed")
            st.caption("Estadísticas de la temporada en todas las competiciones.")
            if side in teams:
                render_team(teams[side]["id"], {"home": home, "away": away}[side], f"m_{side}", slug)
            else:
                st.info("No se encontró el equipo en ESPN.")
    if tL.open:
        with tL:
            if not ev:
                st.caption("No se encontró este partido en ESPN.")
            else:
                lu = data.lineups(slug, ev["id"])
                cols = st.columns(2)
                for col, side in zip(cols, ("home", "away")):
                    with col:
                        t = teams[side]
                        st.markdown(f"#### {t['displayName']}")
                        sq = data.squad(liga_eq(t["id"], slug), t["id"])
                        if lu and side in lu:
                            st.success(", ".join(lu[side][1]), title=f"Alineación confirmada ({lu[side][0]})")
                        elif not sq.empty:
                            st.info(", ".join(data.probable_xi(sq)["Jugador"]), title="Alineación probable (titularidades, sin lesionados)")
                        if not sq.empty:
                            inj = sq[sq["Lesión"] != ""]
                            if not inj.empty:
                                st.error(", ".join(f"{x.Jugador} ({x.Lesión})" for x in inj.itertuples()), title="Bajas / dudas")
    if tH.open:
        with tH:
            h2h = df[((df.HomeTeam == home) & (df.AwayTeam == away)) | ((df.HomeTeam == away) & (df.AwayTeam == home))].tail(8)
            if h2h.empty:
                st.caption("Sin enfrentamientos en las últimas temporadas de esta liga.")
            else:
                hw = ((h2h.HomeTeam == home) & (h2h.FTR == "H")) | ((h2h.AwayTeam == home) & (h2h.FTR == "A"))
                aw = ((h2h.HomeTeam == away) & (h2h.FTR == "H")) | ((h2h.AwayTeam == away) & (h2h.FTR == "A"))
                n = len(h2h)
                win_bar(hw.sum() / n, (h2h.FTR == "D").sum() / n, aw.sum() / n)
                st.caption(f"Últimos {n}: {home} {hw.sum()} · empates {(h2h.FTR == 'D').sum()} · {away} {aw.sum()} — "
                           f"media goles {(h2h.FTHG + h2h.FTAG).mean():.2f}, córners {(h2h.HC + h2h.AC).mean():.1f}")
                with st.container(border=True, gap=None):
                    for k_, x in h2h.iloc[::-1].iterrows():
                        st.html(f'<div class="fila"><div class="hora">{x["Date"]:%d/%m}<br><small>{x["Date"]:%Y}</small></div>'
                                f'<div class="eq"><div>{esc(x["HomeTeam"])}</div><div>{esc(x["AwayTeam"])}</div></div>'
                                f'<div class="pr"><b>{x["FTHG"]:.0f}</b><b>{x["FTAG"]:.0f}</b></div></div>')
    if tC.open:
        with tC:
            tabla_liga(div, f"pc_{mid}", resaltar=(home, away))


# ===== Equipos =====
def pagina_equipo():
    tid, name, slug = ss["equipo"]
    boton_atras("atras_e")
    lg = liga_de(tid)
    with st.container(border=True, gap="xsmall"):
        st.html(f'<div class="th"><img src="{logo(tid)}" alt=""><div><b>{esc(name)}</b>'
                f'<small>{flag(lg or slug)} {esc(E.COMPS.get(lg or slug, ""))}</small></div></div>')
        if (lg or slug) in DIV:
            st.button(f"Ver clasificación de {E.COMPS.get(lg or slug)}", icon=":material/leaderboard:", type="tertiary",
                      key="eq_liga_btn", on_click=ir, args=("Ligas",), kwargs={"liga": DIV[lg or slug]})
    prox = fx[(fx["home_id"] == tid) | (fx["away_id"] == tid)].head(4)
    if not prox.empty:
        st.markdown("**Próximos partidos**")
        with st.container(border=True, gap=None):
            for i, r in prox.iterrows():
                fila_partido(i, r, "eq", fecha=True)
    render_team(tid, name, "eq", slug)


def lista_equipos():
    ligas_ = [s for s in E.COMPS if s in SLUG.values() and s not in UEFA]
    lg = pills_liga(ligas_, "eq_liga", lambda s: f"{flag(s)} {E.COMPS[s]}", default=ligas_[0])
    ids = team_ids(DIV[lg])
    tab = {n: t for n, t in ids.items()}
    with st.container(border=True, gap=None):
        cab_liga(DIV[lg], "eqs", f"{len(tab)} equipos")
        for n in sorted(tab):
            fila(f"eq{tab[n]}", f'<div class="fila"><div class="hora">›</div><div class="eq"><div><img src="{logo(tab[n])}" alt="">'
                                f'{esc(n)}</div></div><div></div></div>', abrir_equipo, (tab[n], n, lg), label=f"Ver {n}")


# ===== Ligas =====
def pagina_liga():
    if ss["liga"] not in LNAME:
        ss["liga"] = next(iter(LNAME))
    div = ss["liga"]
    if ss["hist"] and ss["hist"][-1].get("nav") != "Ligas":
        boton_atras("atras_l")
    pills_liga(list(LNAME), f"lsel_{div}", lambda d: f"{flag(SLUG[d])} {LNAME[d]}", default=div,
               on_change=lambda k: ss.update(liga=ss[k]), args=(f"lsel_{div}",))
    st.html(f'<div class="th"><div style="font-size:2.6rem">{flag(SLUG[div])}</div><div><b>{esc(LNAME[div])}</b>'
            f'<small>Temporada actual</small></div></div>')
    tC, tP, tA, tJ = st.tabs(["Clasificación", "Partidos", "Apuestas", "Jugadores"], key=f"lt_{div}", on_change="rerun")
    if tC.open:
        with tC:
            tabla_liga(div, f"lg_{div}")
    if tP.open:
        with tP:
            g = fx[fx["Div"] == div]
            if g.empty:
                st.info("No hay partidos de esta competición en los próximos días.")
            with st.container(border=True, gap=None):
                for i, r in g.iterrows():
                    fila_partido(i, r, "lg", fecha=True)
    if tA.open:
        with tA:
            v = st.segmented_control("Ver", ["Más probables", "⭐ Cuotas estrella"], default="Más probables", required=True,
                                     key=f"lgv_{div}", label_visibility="collapsed")
            if v == "Más probables":
                f = picks[(picks["Liga"] == LNAME[div]) & (picks["Prob"] >= 0.7) & (picks["Cuota justa"] >= 1.2)]
                tabla_picks(f.sort_values("Prob", ascending=False).head(40), f"lga_{div}")
            else:
                g = fx[(fx["Div"] == div) & (fx["Date"] < hoy + pd.Timedelta(days=5))]
                f = filas_estrella(g) if not g.empty else pd.DataFrame()
                tabla_picks(f.sort_values(["Puntos", "Prob"], ascending=False) if not f.empty else f, f"lge_{div}", ESTRELLA_COLS)
    if tJ.open:
        with tJ:
            if SLUG[div] in UEFA:
                st.info("Estadísticas de jugadores solo para ligas (ESPN no las da por competición UEFA).")
            else:
                tabla_jugadores(SLUG[div], f"lj_{div}")


# ===== Jugadores =====
def tabla_jugadores(lg, key):
    P = league_players(lg)
    if P.empty:
        st.info("Sin datos de jugadores.")
        return
    for c in ("Tiros", "A puerta", "Amarillas", "Faltas", "Asist"):
        P[f"{c}/PJ"] = (P[c] / P["PJ"].clip(lower=1)).round(2)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        c1 = st.container(width=260)
        c2 = st.popover("Filtros", icon=":material/tune:")
    c3 = c2
    by = c1.selectbox("Ordenar por", ["Goles", "Asist", "Tiros", "A puerta", "Amarillas", "Rojas", "Faltas",
                                      "Goles/PJ", "Tiros/PJ", "A puerta/PJ", "Amarillas/PJ", "Faltas/PJ"], key=f"{key}_by")
    pos = c2.multiselect("Posición", sorted(P["Pos"].unique()), key=f"{key}_pos")
    pjmin = c3.number_input("Mínimo de partidos", 0, 50, 3, key=f"{key}_pj")
    Q = P[(P["PJ"] >= pjmin) & (P["Pos"].isin(pos) if pos else True)].sort_values(by, ascending=False).head(100)
    Q = Q[["Jugador", "Equipo", "Pos", "PJ", "Titular", by] + [c for c in Q.columns if c not in
                                                              ("Jugador", "Equipo", "Pos", "PJ", "Titular", by, "team_id")]]
    ids = list(P.loc[Q.index, "team_id"]) if "team_id" in P else []
    eqs = list(Q["Equipo"])
    k = f'{key}_df_{ss["selgen"]}'
    st.dataframe(Q, hide_index=True, height=600, key=k, on_select=partial(sel_fila, k, lambda i: ids and abrir_equipo(ids[i], eqs[i], lg)),
                 selection_mode="single-row")
    st.caption("Estadísticas de liga (ESPN). Toca un jugador para abrir la ficha de su equipo (ahí, «Jugadores» por competición y casa/fuera).")


# ===== Apuestas =====
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def plantilla(slug, team_id):
    try:
        return data.squad(slug, team_id)
    except Exception:  # sin plantilla no hay argumentos de bajas/goleadores, pero el resto sigue
        return pd.DataFrame()


def tabla_picks(f, key, extra_cfg=None):
    """Tabla de selecciones; tocar una fila abre la ficha del partido."""
    if f.empty:
        st.info("No hay selecciones con estos filtros.")
        return
    mids = [fx.loc[i, "id"] for i in f["idx"]]
    k = f'{key}_{ss["selgen"]}'
    st.dataframe(f.drop(columns=["idx", "ko"], errors="ignore").assign(Prob=lambda d: (d["Prob"] * 100).round(1)),
                 hide_index=True, column_config={**PROB_COL, **(extra_cfg or {})}, key=k, on_select=partial(sel_fila, k, lambda i: ir("Partidos", partido=mids[i])),
                 selection_mode="single-row")
    st.caption("Toca una fila para abrir el partido.")


ESTRELLA_COLS = {"Puntos": st.column_config.NumberColumn("Puntos", help="A favor − en contra"),
                 "Cuota": st.column_config.NumberColumn("Cuota", format="%.2f", help="Mejor cuota publicada; si no hay, la justa"),
                 "Por qué puede salir": st.column_config.TextColumn(width="large"),
                 **{c: st.column_config.NumberColumn(c, width="small") for c in features.CATS}}


def filas_estrella(sub):
    """Cuotas estrella de los partidos de sub (índices de fx)."""
    keys = {(liga_eq(t, SLUG[r["Div"]]), t) for _, r in sub.iterrows() for t in (r["home_id"], r["away_id"])}
    with st.spinner("Revisando goleadores y plantillas de cada equipo…"), ThreadPoolExecutor(8) as ex:
        sqs = dict(zip(keys, ex.map(lambda k: plantilla(*k), keys)))
    rows = []
    for i, r in sub.iterrows():
        sq = lambda t: sqs.get((liga_eq(t, SLUG[r["Div"]]), t))
        for x in features.estrellas(res[r["Div"]], r["HomeTeam"], r["AwayTeam"], preds[i]["markets"], sq(r["home_id"]), sq(r["away_id"])):
            rows.append({"idx": i, "Fecha y hora": f'{r["Date"]:%d/%m} {r["Time"]}', "Liga": LNAME[r["Div"]],
                         "Partido": f'{r["HomeTeam"]} - {r["AwayTeam"]}', **x})
    cols = ["idx", "Fecha y hora", "Liga", "Partido", "Mercado", "Estrellas", "Puntos", "Prob", "Cuota", *features.CATS,
            "En contra", "Por qué puede salir"]
    return pd.DataFrame(rows, columns=cols)


AVISO_ESTRELLA = (f"Selecciones con cuota de **{features.CUOTA_MIN:.2f} o más** (la mejor publicada; si no hay, la justa) que "
                  "suman puntos por **tendencia** (últimos 5), **clasificación** (puesto y resultados contra rivales de ese nivel), "
                  "**casa/fuera**, **goles a favor y en contra**, **enfrentamiento de estilos** (tiros a puerta generados y "
                  "concedidos, córners, faltas/tarjetas, xG) y **jugadores** (goleadores, asistentes, tarjeteros). Puntos = a "
                  "favor − en contra; ★ = cada 2 puntos. La probabilidad es la del modelo: los puntos son motivos para decidir, "
                  "no una ventaja sobre la casa: en el backtest (3 temporadas, 3.300 estrellas de 1X2 y ±2,5) acertaron "
                  "lo mismo que ya decía la cuota y el ROI fue negativo (−2 % a −18 %). Ver backtest_estrellas.py.")


def cuotas_estrella(ligas):
    st.info(AVISO_ESTRELLA, icon=":material/star:")
    with st.container(horizontal=True, vertical_alignment="center"):
        ndias = st.segmented_control("Partidos de", [2, 3, 5], default=2, required=True, key="ce_dias", label_visibility="collapsed",
                                     format_func=lambda d: "Hoy y mañana" if d == 2 else f"Próximos {d} días")
        pmin = st.select_slider("Puntos mínimos", list(range(features.ESTRELLA_MIN_PTS, 11)), features.ESTRELLA_MIN_PTS + 1,
                                key="ce_pts", label_visibility="collapsed", format_func=lambda v: f"≥ {v} puntos")
    sub = fx[(fx["Date"] < hoy + pd.Timedelta(days=ndias)) & fx["Div"].map(LNAME).isin(ligas)]
    if sub.empty:
        st.info("No hay partidos en esos días con el filtro de ligas.")
        return
    f = filas_estrella(sub)
    f = f[f["Puntos"] >= pmin]
    st.subheader(f"⭐ Cuotas estrella ({len(f)})")
    tabla_picks(f.sort_values(["Puntos", "Prob"], ascending=False), "ce", ESTRELLA_COLS)
    st.caption("Columnas por factor = puntos a favor (máx. 3 cada uno). «Estilos» se calcula con estadísticas de juego: "
               "no hay datos públicos gratuitos de la formación táctica.")


def pagina_apuestas():
    with st.container(horizontal=True, vertical_alignment="center"):
        vista = st.segmented_control("Ver", ["Más probables", "⭐ Cuotas estrella"], default="Más probables", required=True,
                                     key="ap_vista2", label_visibility="collapsed")
        with st.popover("Filtros", icon=":material/tune:"):
            ligas = st.multiselect("Ligas", list(LNAME.values()), list(LNAME.values()), key="f_ligas")
            tipos = st.multiselect("Mercados", sorted(picks["Tipo"].unique()), sorted(picks["Tipo"].unique()), key="f_tipos")
            st.caption("Probabilidad y cuota justa: solo en «Más probables».")
            pmin = st.slider("Probabilidad mínima", 0.50, 0.95, 0.70, 0.01, key="f_pmin")
            cmin = st.slider("Cuota justa mínima", 1.01, 3.0, 1.20, 0.01, key="f_cmin",
                             help="Evita picks del tipo 'más de 0.5 goles' a cuota 1.05 que no compensan.")
    if vista != "Más probables":
        cuotas_estrella(ligas)
        return
    f = picks[picks["Liga"].isin(ligas) & picks["Tipo"].isin(tipos) & (picks["Prob"] >= pmin) & (picks["Cuota justa"] >= cmin)]
    orden = st.segmented_control("Ordenar por", ["Próximos partidos primero", "Más probables primero"],
                                 default="Próximos partidos primero", key="orden", label_visibility="collapsed")
    f = f.sort_values(["ko", "Prob"], ascending=[True, False]) if orden != "Más probables primero" \
        else f.sort_values("Prob", ascending=False)
    st.subheader(f"Apuestas más probables ({len(f)})")
    st.caption("Goles anclados a las cuotas del mercado cuando las hay; córners/tarjetas por estadísticas. "
               "Austria, Noruega, Suecia y competiciones UEFA: solo estadísticas (sin cuotas). 'Mejor cuota' incluye Betfair y casas no españolas.")
    tabla_picks(f, "ap")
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


# ===== En directo =====
@st.fragment(run_every="30s")
def live(slugs):
    board = E.live_board(slugs, ttl=20)
    groups = {"in": [], "pre": [], "post": []}
    for slug, e in board:
        groups.setdefault(e["status"]["type"]["state"], []).append((slug, e))
    filtro = st.segmented_control("Estado", ["Todos", "En juego"], default="Todos", required=True, key="vivo_f",
                                  label_visibility="collapsed")
    st.caption(f"Actualizado {time.strftime('%H:%M:%S')} · se refresca solo cada 30 s · toca un partido para ver sus estadísticas")
    ids_fx = set(fx["id"])
    for state, title in (("in", "En juego"), ("pre", "Hoy, próximos"), ("post", "Finalizados hoy")):
        evs = groups.get(state, [])
        if filtro == "En juego" and state != "in":
            continue
        if not evs:
            continue
        st.markdown(f"**{title}** ({len(evs)})")
        porliga = {}
        for slug, e in sorted(evs, key=lambda x: x[1]["date"]):
            porliga.setdefault(slug, []).append(e)
        for slug, lst in porliga.items():
            with st.container(border=True, gap=None):
                st.html(f'<div class="cab"><span class="fl">{flag(slug)}</span>{esc(E.COMPS.get(slug, slug))}</div>')
                for e in lst:
                    c = e["competitions"][0]
                    side = {x["homeAway"]: x for x in c["competitors"]}
                    names = {x["team"]["id"]: x["team"]["displayName"] for x in c["competitors"]}
                    when = e["status"]["type"].get("shortDetail", "") if state != "pre" else \
                        pd.Timestamp(e["date"]).tz_convert("Europe/Madrid").strftime("%H:%M")
                    sc = lambda s: side[s].get("score", "") if state != "pre" else ""
                    abierto = ss.get("vivo_sel") == e["id"]
                    fila(f'v{e["id"]}', f'<div class="fila"><div class="hora {"vivo" if state == "in" else ""}">{esc(when)}</div>'
                                        f'<div class="eq"><div><img src="{logo(side["home"]["team"]["id"])}" alt="">'
                                        f'{esc(side["home"]["team"]["displayName"])}</div><div><img src="{logo(side["away"]["team"]["id"])}" alt="">'
                                        f'{esc(side["away"]["team"]["displayName"])}</div></div>'
                                        f'<div class="pr"><b>{sc("home")}</b><b>{sc("away")}</b></div></div>',
                         lambda i: ss.update(vivo_sel=None if ss.get("vivo_sel") == i else i), (e["id"],),
                         label="Ver estadísticas")
                    if not abierto:
                        continue
                    if e["id"] in ids_fx and st.button("Ficha del partido (apuestas y estadísticas)", key=f'vf_{e["id"]}',
                                                       icon=":material/open_in_new:", type="tertiary"):
                        ss["_goto"] = {"seccion": "Partidos", "partido": e["id"]}
                        st.rerun(scope="app")
                    if state == "pre":
                        continue
                    stats = {}
                    for k, lab in (("totalShots", "Remates"), ("shotsOnTarget", "Remates a puerta"), ("wonCorners", "Córners"),
                                   ("possessionPct", "Posesión %"), ("foulsCommitted", "Faltas")):
                        stats[lab] = [E._stat(side["home"], k), E._stat(side["away"], k)]
                    try:  # paradas y fueras de juego solo vienen en la ficha del partido (una petición, solo del partido abierto)
                        box = {t["team"]["id"]: t for t in data.espn(f'{slug}/summary?event={e["id"]}', 20)["boxscore"]["teams"]}
                        for k, lab in (("saves", "Paradas"), ("offsides", "Fueras de juego")):
                            stats[lab] = [E._stat(box.get(side[x]["team"]["id"], {}), k) for x in ("home", "away")]
                    except Exception:
                        st.caption("ESPN aún no da paradas ni fueras de juego de este partido.")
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


# ===== página según el menú (los avisos en directo son notificaciones del APK) =====
if NAV == "Partidos":
    if ss["partido"] in set(fx["id"]):
        pagina_partido(ss["partido"])
    else:  # sin selección, o el partido ya salió de la lista
        lista_partidos()
elif NAV == "En directo":
    with st.popover("Filtros", icon=":material/tune:"):
        chosen = st.multiselect("Competiciones", list(E.COMPS), [s for s in E.COMPS if s in SLUG.values()],
                                format_func=E.COMPS.get, key="live_comps", label_visibility="collapsed")
    live(chosen)
elif NAV == "Apuestas":
    pagina_apuestas()
elif NAV == "Equipos":
    pagina_equipo() if ss["equipo"] else lista_equipos()
elif NAV == "Jugadores":
    _lj = [s for s in E.COMPS if s in SLUG.values() and s not in UEFA]
    _l = pills_liga(_lj, "jug_liga", lambda s: f"{flag(s)} {E.COMPS[s]}", default=_lj[0])
    tabla_jugadores(_l, "jug")
elif NAV == "Ligas":
    pagina_liga()

st.caption("⚠️ Las probabilidades son estimaciones estadísticas, no garantías. Apuesta solo lo que puedas permitirte perder. +18.")
