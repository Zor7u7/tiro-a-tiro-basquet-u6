"""Gráficas interactivas (Plotly) del tablero "Tiro a tiro".

Tema oscuro tipo duela nocturna. Paleta categórica validada para daltonismo sobre
el fondo #101418 (azul, aqua y naranja pasan la separación en todos los pares);
el cuarto segmento va en gris cálido y cada segmento lleva además su propio
símbolo, así que el color nunca es la única pista.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from analisis import ETIQUETAS, POSICIONES, Tukey

# --- Tokens del tema ---------------------------------------------------------
FONDO, PANEL = "#101418", "#1a2027"
TEXTO, TEXTO_2, REJILLA, LINEA = "#ede6da", "#a39d93", "#262d36", "#3a424d"
AZUL, AQUA, NARANJA, GRIS = "#338ced", "#00a888", "#e76624", "#9c958a"
CRITICO = "#dc3c3d"

COLOR_SEG = {"francotirador": AZUL, "pintura": AQUA, "plano": NARANJA, "recreativo": GRIS}
SIMBOLO_SEG = {"francotirador": "circle", "pintura": "square", "plano": "diamond", "recreativo": "triangle-up"}
EXTRA = ["#9887ef", "#e24d8b", "#d28e05", "#0aac23"]
COLOR_TALLER = {"Sí": AZUL, "No": GRIS}
COLOR_POS = dict(zip(POSICIONES, [AZUL, AQUA, NARANJA, GRIS]))
SECUENCIAL = [[0, "#2a1c14"], [0.25, "#6b3315"], [0.5, "#b24f1c"], [0.75, "#e76624"], [1, "#ffc59c"]]
DIVERGENTE = [[0, "#1757ac"], [0.25, "#338ced"], [0.5, "#383838"], [0.75, "#e76624"], [1, "#ffb27a"]]

FUENTE = "Barlow, sans-serif"
FUENTE_TIT = "Barlow Condensed, Barlow, sans-serif"


def color_seg(clave: str) -> str:
    return COLOR_SEG.get(clave, EXTRA[int(clave[-1]) % len(EXTRA)] if clave[-1].isdigit() else GRIS)


def _estilo(fig: go.Figure, titulo: str = "", alto: int = 380, xt: str = "", yt: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=19, color=TEXTO, family=FUENTE_TIT), x=0, xanchor="left"),
        height=alto, margin=dict(l=10, r=10, t=56 if titulo else 16, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTO_2, size=13, family=FUENTE),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINEA, font=dict(color=TEXTO, size=13, family=FUENTE)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None,
                    font=dict(color=TEXTO)),
        bargap=0.08,
    )
    fig.update_xaxes(title=xt, showgrid=False, linecolor=LINEA, zeroline=False, tickcolor=LINEA)
    fig.update_yaxes(title=yt, gridcolor=REJILLA, linecolor=LINEA, zeroline=False)
    return fig


# --- U2 ------------------------------------------------------------------------
def histograma(s: pd.Series, col: str, t: Tukey | None = None, titulo: str = "") -> go.Figure:
    s = s.dropna()
    fig = go.Figure(go.Histogram(x=s, nbinsx=32, marker=dict(color=NARANJA, line=dict(color=FONDO, width=2)),
                                 hovertemplate="%{x}<br>%{y} jugadores<extra></extra>"))
    for val, nombre, dash, pos, y in [(s.mean(), "media", "dash", "top right", 1.0),
                                      (s.median(), "mediana", "solid", "top left", 0.9)]:
        fig.add_vline(x=val, line=dict(color=TEXTO, width=2, dash=dash),
                      annotation=dict(text=f"{nombre} {val:,.1f}", y=y, yref="paper", showarrow=False,
                                      font=dict(color=TEXTO), bgcolor=FONDO),
                      annotation_position=pos)
    if t is not None:
        for v in (t.inferior, t.superior):
            if s.min() <= v <= s.max():
                fig.add_vline(x=v, line=dict(color=CRITICO, width=1.5, dash="dot"),
                              annotation_text="cerca de Tukey", annotation_position="bottom right",
                              annotation_font_color=TEXTO_2)
    fig.update_layout(showlegend=False)
    return _estilo(fig, titulo, xt=ETIQUETAS[col], yt="Jugadores")


def caja_por_grupo(df: pd.DataFrame, col: str, grupo: str, t: Tukey | None = None, titulo: str = "") -> go.Figure:
    orden = POSICIONES if grupo == "posicion" else ["Sí", "No"]
    colores = COLOR_POS if grupo == "posicion" else COLOR_TALLER
    fig = go.Figure()
    for g in orden:
        s = df.loc[df[grupo] == g, col].dropna()
        if s.empty:
            continue
        nombre = g if grupo == "posicion" else ("Con taller" if g == "Sí" else "Sin taller")
        fig.add_trace(go.Box(y=s, name=nombre, marker=dict(color=colores[g], size=8, line=dict(color=FONDO, width=1)),
                             line=dict(width=2), fillcolor="rgba(0,0,0,0)", boxpoints="outliers",
                             hovertemplate=f"{nombre}<br>%{{y}}<extra></extra>"))
    if t is not None:
        fig.add_hline(y=t.superior, line=dict(color=CRITICO, width=1.5, dash="dot"),
                      annotation_text=f"cerca superior {t.superior:,.1f}", annotation_font_color=TEXTO_2,
                      annotation_position="top left")
    fig.update_layout(showlegend=False)
    return _estilo(fig, titulo, yt=ETIQUETAS[col])


# --- U3 ------------------------------------------------------------------------
def antes_despues_hist(crudo: pd.Series, limpio: pd.Series, col: str, titulo: str = "") -> go.Figure:
    crudo, limpio = crudo.dropna(), limpio.dropna()
    lo, hi = min(crudo.min(), limpio.min()), max(crudo.max(), limpio.max())
    bins = dict(start=lo, end=hi, size=(hi - lo) / 40)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=crudo, xbins=bins, name="Crudos", marker=dict(color=GRIS, line=dict(color=FONDO, width=1)),
                               opacity=0.6, hovertemplate="%{x}<br>%{y} jugadores<extra>Crudos</extra>"))
    fig.add_trace(go.Histogram(x=limpio, xbins=bins, name="Limpios", marker=dict(color=NARANJA, line=dict(color=FONDO, width=1)),
                               opacity=0.8, hovertemplate="%{x}<br>%{y} jugadores<extra>Limpios</extra>"))
    fig.update_layout(barmode="overlay")
    return _estilo(fig, titulo, xt=ETIQUETAS[col], yt="Jugadores (escala log)").update_yaxes(type="log")


def dispersion_antes_despues(crudos: pd.DataFrame, limpios: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06)
    for j, (d, nombre, color) in enumerate([(crudos, "Crudos", GRIS), (limpios, "Limpios", NARANJA)], start=1):
        d = d.dropna(subset=[x, y])
        r = stats.pearsonr(d[x], d[y])[0]
        fig.add_trace(go.Scatter(x=d[x], y=d[y], mode="markers", name=nombre,
                                 marker=dict(color=color, size=8, opacity=0.7, line=dict(color=FONDO, width=1)),
                                 hovertemplate=f"{ETIQUETAS[x]}: %{{x}}<br>{ETIQUETAS[y]}: %{{y}}<extra>{nombre}</extra>"),
                      row=1, col=j)
        fig.add_annotation(text=f"<b>{nombre}</b>  r = {r:.3f}", xref=f"x{'' if j == 1 else j} domain",
                           yref="y domain", x=0.02, y=1.08, showarrow=False, font=dict(color=TEXTO, size=14))
        fig.update_xaxes(title=ETIQUETAS[x], row=1, col=j)
    fig.update_yaxes(title=ETIQUETAS[y], row=1, col=1)
    fig.update_layout(showlegend=False)
    return _estilo(fig, "", alto=360)


# --- U4 ------------------------------------------------------------------------
def medias_ic(df: pd.DataFrame, variable: str, grupo: str = "taller_tiro") -> go.Figure:
    fig = go.Figure()
    for g, nombre in [("Sí", "Con taller"), ("No", "Sin taller")]:
        s = df.loc[df[grupo] == g, variable].dropna()
        if len(s) < 2:
            continue
        m, e = s.mean(), stats.t.ppf(0.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s))
        fig.add_trace(go.Scatter(
            x=[m], y=[nombre], mode="markers", marker=dict(color=COLOR_TALLER[g], size=16, line=dict(color=FONDO, width=2)),
            error_x=dict(type="data", array=[e], color=COLOR_TALLER[g], thickness=3, width=10),
            hovertemplate=f"{nombre}<br>media %{{x:.1f}}<br>IC 95 %: {m - e:.1f} a {m + e:.1f}<br>n = {len(s)}<extra></extra>"))
        fig.add_annotation(x=m, y=nombre, text=f"{m:.1f}", yshift=22, showarrow=False, font=dict(color=TEXTO, size=14))
    fig.update_layout(showlegend=False)
    return _estilo(fig, "", alto=230, xt=f"{ETIQUETAS[variable]} · media con IC 95 %")


def bosque_segmentos(tabla: pd.DataFrame, global_dif: tuple[float, float, float], claves: dict) -> go.Figure:
    """Diferencia taller Sí - No por segmento (forest plot) contra la diferencia global."""
    fig = go.Figure()
    filas = [("Toda la liga", *global_dif, NARANJA, "diamond")]
    for _, r in tabla.iterrows():
        c = claves.get(r.segmento, "")
        filas.append((r.segmento, r.diferencia, r["IC inf"], r["IC sup"], color_seg(c), SIMBOLO_SEG.get(c, "circle")))
    for nombre, d, lo, hi, color, simb in filas[::-1]:
        fig.add_trace(go.Scatter(
            x=[d], y=[nombre], mode="markers", marker=dict(color=color, size=14, symbol=simb, line=dict(color=FONDO, width=2)),
            error_x=dict(type="data", symmetric=False, array=[hi - d], arrayminus=[d - lo], color=color, thickness=2.5, width=8),
            hovertemplate=f"{nombre}<br>diferencia %{{x:.1f}} puntos<br>IC 95 %: {lo:.1f} a {hi:.1f}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=TEXTO_2, width=1.5))
    fig.update_layout(showlegend=False)
    return _estilo(fig, "", alto=300, xt="Puntos de % de libres a favor de quien va al taller (IC 95 %)")


def dispersion_regresion(df: pd.DataFrame, reg, x: str, y: str) -> go.Figure:
    fig = go.Figure()
    for g, nombre in [("No", "Sin taller"), ("Sí", "Con taller")]:
        d = df[df.taller_tiro == g]
        fig.add_trace(go.Scatter(
            x=d[x], y=d[y], mode="markers", name=nombre,
            marker=dict(color=COLOR_TALLER[g], size=8, opacity=0.75, line=dict(color=FONDO, width=1),
                        symbol="circle" if g == "Sí" else "triangle-up"),
            customdata=d[["jugador_id", "posicion"]],
            hovertemplate="Jugador %{customdata[0]} · %{customdata[1]}<br>"
                          + f"{ETIQUETAS[x]}: %{{x}}<br>{ETIQUETAS[y]}: %{{y}}<extra>{nombre}</extra>"))
    xs = np.linspace(df[x].min(), df[x].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=reg.intercepto + reg.pendiente * xs, mode="lines", name="Recta de regresión",
                             line=dict(color=NARANJA, width=3), hoverinfo="skip"))
    return _estilo(fig, "", alto=420, xt=ETIQUETAS[x], yt=ETIQUETAS[y])


def residuos(reg) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Residuos contra ajustados", "Q-Q normal de los residuos"),
                        horizontal_spacing=0.1)
    fig.add_trace(go.Scatter(x=reg.ajustados, y=reg.residuos, mode="markers",
                             marker=dict(color=AZUL, size=7, opacity=0.6),
                             hovertemplate="ajustado %{x:.1f}<br>residuo %{y:.1f}<extra></extra>"), row=1, col=1)
    fig.add_hline(y=0, line=dict(color=TEXTO_2, width=1.5), row=1, col=1)
    (osm, osr), (m, b, _) = stats.probplot(reg.residuos)
    fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", marker=dict(color=AZUL, size=7, opacity=0.6),
                             hovertemplate="teórico %{x:.2f}<br>observado %{y:.1f}<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Scatter(x=osm, y=m * osm + b, mode="lines", line=dict(color=NARANJA, width=2.5),
                             hoverinfo="skip"), row=1, col=2)
    fig.update_annotations(font=dict(color=TEXTO, size=14, family=FUENTE_TIT))
    fig.update_layout(showlegend=False)
    return _estilo(fig, "", alto=320)


# --- U5 ------------------------------------------------------------------------
def siluetas(sil: pd.DataFrame, k_sel: int) -> go.Figure:
    fig = go.Figure(go.Scatter(x=sil.k, y=sil.silueta, mode="lines+markers", line=dict(color=AZUL, width=2.5),
                               marker=dict(size=10, color=AZUL, line=dict(color=FONDO, width=2)),
                               hovertemplate="k = %{x}<br>silueta %{y:.3f}<extra></extra>"))
    best = sil.loc[sil.silueta.idxmax()]
    fig.add_trace(go.Scatter(x=[best.k], y=[best.silueta], mode="markers+text", text=[f"k = {int(best.k)}"],
                             textposition="top center", textfont=dict(color=TEXTO, size=14),
                             marker=dict(size=18, color=NARANJA, symbol="star", line=dict(color=FONDO, width=2)),
                             hoverinfo="skip"))
    if k_sel != best.k:
        fig.add_vline(x=k_sel, line=dict(color=TEXTO_2, dash="dot"), annotation_text=f"k elegido en el control: {k_sel}",
                      annotation_font_color=TEXTO_2)
    fig.update_layout(showlegend=False)
    return _estilo(fig, "", alto=300, xt="Número de grupos (k)", yt="Coeficiente de silueta")


def dispersion_segmentos(seg: pd.DataFrame, x: str = "distancia_media_m", y: str = "arco_grados") -> go.Figure:
    fig = go.Figure()
    for clave, d in seg.groupby("clave", sort=False):
        nombre = d.segmento.iloc[0]
        fig.add_trace(go.Scatter(
            x=d[x], y=d[y], mode="markers", name=f"{nombre} ({len(d)})",
            marker=dict(color=color_seg(clave), symbol=SIMBOLO_SEG.get(clave, "circle"), size=9, opacity=0.85,
                        line=dict(color=FONDO, width=1)),
            customdata=d[["jugador_id", "tiros_practica_semana", "pct_libre"]],
            hovertemplate=f"<b>{nombre}</b><br>Jugador %{{customdata[0]}}<br>{ETIQUETAS[x]}: %{{x}}<br>"
                          f"{ETIQUETAS[y]}: %{{y}}<br>Práctica: %{{customdata[1]:.0f}} tiros/sem<br>"
                          "Libres: %{customdata[2]}%<extra></extra>"))
    return _estilo(fig, "", alto=430, xt=ETIQUETAS[x], yt=ETIQUETAS[y])


CORTAS = {"distancia_media_m": "Distancia (m)", "arco_grados": "Arco (°)",
          "tiros_practica_semana": "Práctica/sem", "pct_libre": "Libres (%)"}


def huella_segmentos(cent: pd.DataFrame, variables: list[str]) -> go.Figure:
    """Centroides como desviación de la media de la liga (en desviaciones estándar)."""
    z = cent[[f"zc_{v}" for v in variables]].to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=[CORTAS.get(v, ETIQUETAS[v]) for v in variables], y=cent.segmento, colorscale=DIVERGENTE, zmid=0, zmin=-2, zmax=2,
        text=cent[variables].round(1).astype(str).to_numpy(), texttemplate="%{text}",
        textfont=dict(color=TEXTO, size=14), xgap=3, ygap=3,
        colorbar=dict(title=dict(text="desv. est.<br>vs liga", font=dict(color=TEXTO_2)), tickfont=dict(color=TEXTO_2)),
        hovertemplate="%{y}<br>%{x}: %{text}<br>%{z:+.2f} desv. est. vs la liga<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", tickangle=0, tickfont=dict(color=TEXTO))
    return _estilo(fig, "", alto=320)


# --- U6: mapa de tiros ---------------------------------------------------------
def _cancha(fig: go.Figure) -> None:
    """Media cancha FIBA (m). Aro en (0, 0); línea de fondo en y = -1.575."""
    c = dict(color="#5b5148", width=2)
    yb = -1.575
    fig.add_shape(type="rect", x0=-7.5, x1=7.5, y0=yb, y1=9.5, line=c, fillcolor="rgba(0,0,0,0)", layer="below")
    fig.add_shape(type="rect", x0=-2.45, x1=2.45, y0=yb, y1=4.225, line=c, layer="below")
    fig.add_shape(type="circle", x0=-1.8, x1=1.8, y0=4.225 - 1.8, y1=4.225 + 1.8, line=c, layer="below")
    fig.add_shape(type="line", x0=-0.9, x1=0.9, y0=-0.375, y1=-0.375, line=dict(color=TEXTO_2, width=3))
    fig.add_shape(type="circle", x0=-0.225, x1=0.225, y0=-0.225, y1=0.225, line=dict(color=NARANJA, width=2.5))
    th = np.linspace(0, np.pi, 60)
    fig.add_trace(go.Scatter(x=1.25 * np.cos(th), y=1.25 * np.sin(th), mode="lines", line=c, hoverinfo="skip", showlegend=False))
    a0 = np.arctan2(1.415, 6.6)           # la línea recta de la esquina se une al arco de 6.75 m
    th3 = np.linspace(a0, np.pi - a0, 120)
    xs = np.concatenate([[6.6], 6.75 * np.cos(th3), [-6.6]])
    ys = np.concatenate([[yb], 6.75 * np.sin(th3), [yb]])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=c, hoverinfo="skip", showlegend=False))


def mapa_tiros(tiros: pd.DataFrame, metrica: str = "acierto", celda: float = 1.0) -> go.Figure:
    """Tiros agrupados en celdas de la cancha: color = acierto o puntos por tiro, tamaño = intentos."""
    t = tiros.copy()
    t["cx"] = (np.floor(t.x_m / celda) + 0.5) * celda
    t["cy"] = (np.floor(t.y_m / celda) + 0.5) * celda
    t["pts"] = np.where(t.zona == "Triple", 3, 2) * t.anotado
    g = t.groupby(["cx", "cy"]).agg(intentos=("anotado", "size"), acierto=("anotado", "mean"),
                                    ppt=("pts", "mean")).reset_index()
    g = g[g.intentos >= 3]
    fig = go.Figure()
    _cancha(fig)
    valor = 100 * g.acierto if metrica == "acierto" else g.ppt
    rango = (20, 70) if metrica == "acierto" else (0.5, 1.5)
    titulo_barra = "Acierto (%)" if metrica == "acierto" else "Puntos<br>por tiro"
    tam = 8 + 30 * np.sqrt(g.intentos / g.intentos.max())
    fig.add_trace(go.Scatter(
        x=g.cx, y=g.cy, mode="markers",
        marker=dict(symbol="square", size=tam, color=valor, colorscale=SECUENCIAL if metrica == "acierto" else DIVERGENTE,
                    cmin=rango[0], cmax=rango[1], cmid=None if metrica == "acierto" else 1.0,
                    line=dict(color=FONDO, width=1),
                    colorbar=dict(title=dict(text=titulo_barra, font=dict(color=TEXTO_2)), tickfont=dict(color=TEXTO_2))),
        customdata=np.c_[g.intentos, 100 * g.acierto, g.ppt],
        hovertemplate="%{customdata[0]:.0f} tiros<br>acierto %{customdata[1]:.1f} %<br>"
                      "%{customdata[2]:.2f} puntos por tiro<extra></extra>", showlegend=False))
    fig.update_xaxes(range=[-7.7, 7.7], visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-1.8, 9.6], visible=False)
    return _estilo(fig, "", alto=560).update_layout(plot_bgcolor="#17130f")


def zonas_barras(z: pd.DataFrame, col: str = "puntos_por_tiro") -> go.Figure:
    colores = {"Pintura": AQUA, "Media distancia": GRIS, "Triple": AZUL}
    fig = go.Figure(go.Bar(
        x=z[col], y=z.zona, orientation="h", marker=dict(color=[colores[v] for v in z.zona], line=dict(color=FONDO, width=2),
                                                         cornerradius=4),
        text=[f"{v:.2f}" if col == "puntos_por_tiro" else f"{v:.1f} %" for v in z[col]], textposition="outside",
        textfont=dict(color=TEXTO, size=14), customdata=z[["intentos", "acierto"]],
        hovertemplate="%{y}<br>%{customdata[0]} intentos · acierto %{customdata[1]} %<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showticklabels=False, range=[0, z[col].max() * 1.25])
    return _estilo(fig, "", alto=220)
