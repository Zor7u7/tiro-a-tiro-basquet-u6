"""
Tablero "Tiro a tiro" - Práctica final INC-2505 (Unidad 6).
Liga intramuros de basquetbol del IT Cuautla: ¿el taller de tiro mete más canastas?

    streamlit run app.py

Navegación superior con una página por etapa del análisis (st.navigation).
"""
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

import analisis as an
import graficas as gr

st.set_page_config(page_title="Tiro a tiro | Liga intramuros ITC", page_icon=":material/sports_basketball:",
                   layout="wide")

# ---------------------------------------------------------------------------
# Estilos propios: marcador, cejas de sección y línea de jugada
# ---------------------------------------------------------------------------
st.html("""
<style>
.ceja {font-family: 'Barlow Condensed', sans-serif; letter-spacing: .18em; text-transform: uppercase;
       color: #e76624; font-weight: 600; font-size: .95rem; margin-bottom: -.4rem;}
.marcador {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: .4rem 0 1rem;}
@media (max-width: 900px) {.marcador {grid-template-columns: repeat(2, minmax(0, 1fr));}}
.tablero {background: #1a2027; border: 1px solid #2b333d; border-top: 3px solid #e76624;
          border-radius: 6px; padding: 14px 16px 12px;}
.tablero .eti {font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase; letter-spacing: .12em;
               font-size: .85rem; color: #a39d93;}
.tablero .num {font-family: 'JetBrains Mono', monospace; font-size: 2.3rem; font-weight: 700; color: #ede6da;
               line-height: 1.15; font-variant-numeric: tabular-nums;}
.tablero .sub {font-size: .88rem; color: #a39d93;}
.jugada {border-left: 3px solid #3a424d; margin-left: 8px; padding: 2px 0 2px 22px; position: relative;}
.jugada:before {content: ''; position: absolute; left: -9px; top: 6px; width: 15px; height: 15px;
                border-radius: 50%; background: #101418; border: 3px solid #e76624;}
.jugada h4 {font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase; letter-spacing: .1em;
            color: #e76624; margin: 0; font-size: 1.05rem;}
.jugada p {margin: .15rem 0 1.1rem; color: #ede6da;}
.tarjeta-seg {background: #1a2027; border-radius: 6px; padding: 12px 16px; border-left: 5px solid var(--c);
              height: 100%;}
.tarjeta-seg h4 {margin: 0 0 .2rem; font-family: 'Barlow Condensed', sans-serif; font-size: 1.35rem;}
.tarjeta-seg .dato {color: #a39d93; font-size: .9rem;}
.tarjeta-seg .accion {margin-top: .5rem;}
</style>
""")


def ceja(txt: str) -> None:
    st.html(f'<div class="ceja">{txt}</div>')


def marcador(items: list[tuple[str, str, str]]) -> None:
    celdas = "".join(f'<div class="tablero"><div class="eti">{e}</div><div class="num">{n}</div>'
                     f'<div class="sub">{s}</div></div>' for e, n, s in items)
    st.html(f'<div class="marcador">{celdas}</div>')


def f1(x: float) -> str:
    return f"{x:,.1f}"


def fp(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# Datos y análisis (en caché)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Leyendo la temporada con DuckDB...")
def preparar():
    crudos = an.cargar_crudos()
    tiros = an.cargar_tiros()
    lim = an.limpiar(crudos)
    sil = an.siluetas(lim.datos)
    return crudos, tiros, lim, sil


@st.cache_data
def segmentar(_datos: pd.DataFrame, k: int):
    return an.kmeans(_datos, k)


crudos, tiros, lim, sil = preparar()
limpios = lim.datos
K_MEJOR = int(sil.loc[sil.silueta.idxmax(), "k"])
seg_base, cent_base = segmentar(limpios, K_MEJOR)
CLAVE_DE = dict(zip(cent_base.segmento, cent_base.clave))
T_GLOBAL = an.prueba_t(limpios)
T_SEG = an.prueba_t_por_segmento(seg_base)
REG = an.regresion(limpios)
MIN_GRUPO = 10   # protocolo ético: no se muestran grupos con menos de 10 jugadores


# ---------------------------------------------------------------------------
# Filtros compartidos (persisten entre páginas)
# ---------------------------------------------------------------------------
EXP_MAX = float(np.ceil(limpios.anios_experiencia.max()))
DEF_FILTROS = {"f_pos": an.POSICIONES, "f_taller": "Todos", "f_exp": (0.0, EXP_MAX)}
for k_, v_ in DEF_FILTROS.items():
    st.session_state.setdefault(k_, v_)


def _guardar(clave: str) -> None:
    st.session_state[clave] = st.session_state[f"_{clave}"]


def barra_filtros() -> pd.DataFrame:
    """Fila de filtros arriba de las gráficas; devuelve los jugadores limpios filtrados."""
    with st.container(border=True):
        c1, c2, c3 = st.columns([2.2, 1.3, 1.6], vertical_alignment="center")
        with c1:
            st.pills("Posición", an.POSICIONES, selection_mode="multi", key="_f_pos",
                     default=st.session_state.f_pos, on_change=_guardar, args=("f_pos",))
        with c2:
            st.segmented_control("Taller de tiro", ["Todos", "Sí", "No"], key="_f_taller",
                                 default=st.session_state.f_taller, on_change=_guardar, args=("f_taller",))
        with c3:
            st.slider("Años de experiencia", 0.0, EXP_MAX, key="_f_exp", value=st.session_state.f_exp, step=0.5,
                      on_change=_guardar, args=("f_exp",))
    pos = st.session_state.f_pos or an.POSICIONES
    m = limpios.posicion.isin(pos) & limpios.anios_experiencia.between(*st.session_state.f_exp)
    if st.session_state.f_taller in ("Sí", "No"):
        m &= limpios.taller_tiro == st.session_state.f_taller
    return limpios[m]


def suficiente(d: pd.DataFrame) -> bool:
    if len(d) < MIN_GRUPO:
        st.warning(f"Con estos filtros quedan {len(d)} jugadores. Por privacidad no se muestran grupos de menos "
                   f"de {MIN_GRUPO}.", icon=":material/lock:")
        return False
    return True


# ===========================================================================
# PÁGINAS
# ===========================================================================
def pagina_marcador():
    ceja("Liga intramuros IT Cuautla · temporada otoño 2026")
    st.title("Tiro a tiro: ¿el taller de los sábados mete más canastas?")
    st.markdown(
        f"La Coordinación de Deportes tiene **{len(limpios)} jugadores** en la liga y solo **30 lugares** por "
        "semestre en el taller de tiro. Antes de volverlo obligatorio, la mesa directiva quiere saber si de verdad "
        "funciona y a quién le sirve más. Este tablero sigue la temporada **tiro a tiro**: "
        f"{len(tiros):,} tiros de campo registrados con la app de cámara.")
    pct_plano = 100 * (seg_base.clave == "plano").mean()
    efectos = T_SEG.diferencia
    marcador([
        ("Jugadores", f"{len(limpios)}", f"{(limpios.taller_tiro == 'Sí').sum()} fueron al taller"),
        ("Libres de la liga", f"{limpios.pct_libre.mean():.1f}%", f"campo {limpios.pct_campo.mean():.1f} %"),
        ("Brecha del taller", f"+{T_GLOBAL.diferencia:.1f}",
         f"puntos en libres; +{efectos.min():.1f} a +{efectos.max():.1f} dentro de cada perfil"),
        ("Tiro plano", f"{pct_plano:.0f}%",
         f"arco de {seg_base.loc[seg_base.clave == 'plano', 'arco_grados'].mean():.0f}° contra 45° ideal"),
    ])

    st.subheader("Mapa de tiros de la temporada")
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    with c1:
        segs = st.pills("Perfil de tirador (K-means)", list(cent_base.segmento), selection_mode="multi",
                        default=list(cent_base.segmento), key="mapa_seg")
    with c2:
        metrica = st.segmented_control("Color", ["Acierto", "Puntos por tiro"], default="Acierto", key="mapa_met")
    ids = seg_base.loc[seg_base.segmento.isin(segs or list(cent_base.segmento)), "jugador_id"]
    t_sel = tiros[tiros.jugador_id.isin(ids)]
    izq, der = st.columns([3, 2])
    with izq:
        st.plotly_chart(gr.mapa_tiros(t_sel, "acierto" if metrica != "Puntos por tiro" else "ppt"),
                        width="stretch", config={"displaylogo": False})
        st.caption("Cada cuadro es 1 m² de la media cancha (FIBA). El tamaño indica cuántos tiros salieron de ahí; "
                   "solo se dibujan celdas con 3 tiros o más. El aro está en el centro de la línea naranja.")
    with der:
        z = an.acierto_por_zona(tiros, ids)
        st.markdown("**Puntos por tiro según la zona**")
        st.plotly_chart(gr.zonas_barras(z), width="stretch", config={"displayModeBar": False})
        st.dataframe(z.rename(columns={"zona": "Zona", "intentos": "Intentos", "anotados": "Anotados",
                                       "acierto": "Acierto %", "distancia_media": "Distancia (m)",
                                       "puntos_por_tiro": "Puntos/tiro"}), hide_index=True, width="stretch")
        st.markdown(
            "La pintura rinde más de 1.1 puntos por tiro y el triple cerca de 1.0; la **media distancia es el "
            "tiro menos rentable**. Justo ahí tira más el perfil de *tiro plano*.")
    with st.container(border=True):
        st.markdown(
            "**Veredicto rápido.** El taller sí ayuda, pero menos de lo que parece: la brecha de "
            f"{T_GLOBAL.diferencia:.1f} puntos se reduce a unos {efectos.mean():.0f} cuando se compara a jugadores del "
            "mismo perfil, porque al taller ya llegan los mejores tiradores. Conviene **no hacerlo obligatorio** y "
            "dar sus lugares primero a quienes tiran plano.")
        st.page_link(PAGINAS["decision"], label="Ver la recomendación completa", icon=":material/arrow_forward:")


def pagina_situacion():
    ceja("U1 · Situación y datos")
    st.title("La duela y los datos")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.subheader("Situación")
        st.markdown(
            "Cada sábado el entrenador de la selección del Tec da un **taller de tiro** abierto a la liga intramuros "
            "(mecánica, arco y rutina de libres). Tiene 30 lugares y los jugadores se inscriben por su cuenta. "
            "Para la próxima temporada la Coordinación de Deportes evalúa volverlo **obligatorio** para todos los "
            "equipos, lo que exigiría contratar a otro entrenador.")
        st.subheader("Pregunta de decisión")
        st.info("¿El taller de tiro y la práctica semanal se reflejan en el acierto de los jugadores? Si es así, "
                "¿conviene volverlo obligatorio o dirigir sus lugares a ciertos perfiles de tirador?",
                icon=":material/sports_basketball:")
        st.subheader("De dónde salen los datos")
        st.markdown(
            "- **App de cámara** (teléfono en un tripié detrás de cada canasta): registra cada tiro de campo con su "
            "posición en la cancha, distancia, arco y si entró. Se resume por jugador.\n"
            "- **Planilla oficial** del juego: tiros libres intentados y anotados.\n"
            "- **Encuesta de cierre** (voluntaria): años de experiencia y tiros de práctica por semana.\n"
            "- **Lista de asistencia** del taller de tiro.\n\n"
            f"Resultado: **{len(crudos)} registros crudos** de jugadores (11 columnas) y **{len(tiros):,} tiros** de "
            "campo. Los datos son **simulados con intención** (semilla fija en `generar_datos.py`) a partir de "
            "cuatro perfiles de tirador y con los problemas de calidad que tienen este tipo de registros.")
    with c2:
        st.subheader("Protocolo ético")
        st.markdown(
            "- **Seudonimización:** el número de control se reemplaza por un hash SHA-256 con sal.\n"
            "- **Minimización:** no se guardan nombre, carrera, sexo, estatura ni video; la app solo exporta "
            "coordenadas del balón, no imágenes.\n"
            "- **Consentimiento:** la encuesta es voluntaria y explica el uso de los datos.\n"
            "- **Sin exhibir a nadie:** los resultados se muestran agregados; no hay ranking de jugadores.\n"
            f"- **Riesgo identificado:** cruzar posición, taller y experiencia puede señalar a alguien en un equipo "
            f"pequeño; los filtros no muestran grupos de menos de {MIN_GRUPO} jugadores.")
        st.subheader("¿Por qué sirve este dataset?")
        st.markdown(
            "Tiene la **exposición** (taller, práctica, arco), los **resultados** (acierto de campo, triples y "
            "libres) y un **posible confusor** medido (años de experiencia) para separar el efecto de la práctica "
            "del de la experiencia.")

    st.subheader("Diccionario de datos")
    dicc = pd.DataFrame([
        ("jugador_id", "Texto (hash)", "Identificador seudonimizado", "App"),
        ("posicion", "Categórica nominal", "Base, Escolta, Alero, Poste", "Planilla"),
        ("taller_tiro", "Categórica binaria", "Asistió al taller de tiro (Sí/No)", "Asistencia"),
        ("anios_experiencia", "Numérica continua", "Años jugando basquetbol", "Encuesta"),
        ("tiros_practica_semana", "Numérica discreta", "Tiros de práctica por semana", "Encuesta"),
        ("tiros_intentados", "Numérica discreta", "Tiros de campo en la temporada (10 partidos)", "App"),
        ("pct_campo", "Numérica continua (%)", "Tiros de campo anotados", "App"),
        ("pct_triple", "Numérica continua (%)", "Triples anotados (vacío si no intentó)", "App"),
        ("pct_libre", "Numérica continua (%)", "Tiros libres anotados", "Planilla"),
        ("distancia_media_m", "Numérica continua (m)", "Distancia media de sus tiros al aro", "App"),
        ("arco_grados", "Numérica continua (°)", "Ángulo medio de salida del balón", "App"),
    ], columns=["Columna", "Tipo", "Descripción", "Fuente"])
    st.dataframe(dicc, hide_index=True, width="stretch")

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.subheader("Perfil de calidad (SQL con DuckDB)")
        st.dataframe(an.perfil_calidad(crudos), hide_index=True, width="stretch")
    with c2:
        st.subheader("Problemas encontrados")
        st.markdown(
            f"- **{lim.duplicados} filas duplicadas**: la app exportó dos veces al sincronizar.\n"
            f"- **{int(crudos.arco_grados.isna().sum())} arcos vacíos**: la cámara perdió el balón.\n"
            f"- **Arcos de 70 a 88°**: imposibles en un tiro; la app siguió un rebote o un bloqueo.\n"
            f"- **{int(crudos.tiros_practica_semana.isna().sum())} encuestas sin práctica** y algunas que "
            "contestaron tiros **por mes**.\n"
            "- **Tiros intentados inflados**: la app contó el calentamiento.\n"
            "- `pct_triple` vacío en quien **no intentó triples**: es un faltante estructural, no un error.")
        with st.expander("Consulta SQL usada para el perfil"):
            st.code('SELECT count(*) - count("columna") AS nulos,\n       count(DISTINCT "columna") AS distintos\n'
                    "FROM crudos;", language="sql")


def pagina_exploracion():
    ceja("U2 · Estadística descriptiva y exploratoria")
    st.title("Cómo tiran los jugadores")
    d_lim = barra_filtros()
    c1, c2, c3 = st.columns([1.2, 2, 1.4])
    fuente = c1.segmented_control("Datos", ["Crudos", "Limpios"], default="Crudos", key="u2_fuente") or "Crudos"
    var = c2.selectbox("Variable", an.NUMERICAS, format_func=an.ETIQUETAS.get, index=7, key="u2_var")
    grupo = c3.segmented_control("Comparar por", ["Posición", "Taller"], default="Posición", key="u2_grupo") or "Posición"
    if fuente == "Crudos":
        d = crudos[crudos.jugador_id.isin(d_lim.jugador_id)]
    else:
        d = d_lim
    if not suficiente(d):
        return
    s = d[var].dropna()
    t = an.tukey(s)
    marcador([
        ("Media", f1(s.mean()), f"n = {len(s)}"),
        ("Mediana", f1(s.median()), "la mitad tira por debajo"),
        ("Desv. estándar", f1(s.std()), "dispersión típica"),
        ("Rango", f1(s.max() - s.min()), f"de {f1(s.min())} a {f1(s.max())}"),
    ])
    c1, c2 = st.columns(2)
    c1.plotly_chart(gr.histograma(s, var, t, f"Distribución · {fuente.lower()}"), width="stretch")
    gcol = "posicion" if grupo == "Posición" else "taller_tiro"
    c2.plotly_chart(gr.caja_por_grupo(d, var, gcol, t, f"Diagrama de caja por {grupo.lower()}"), width="stretch")
    st.markdown(
        f"**Regla de Tukey:** Q1 = {f1(t.q1)}, Q3 = {f1(t.q3)}, IQR = {f1(t.iqr)}. Cercas: "
        f"[{f1(t.inferior)}, {f1(t.superior)}]. **{t.n_atipicos} atípicos** en esta selección.")

    st.subheader("Las anomalías tienen una historia")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            ta = an.tukey(crudos.arco_grados)
            st.markdown(
                f"**Arco de tiro.** {ta.n_atipicos} valores fuera de [{f1(ta.inferior)}, {f1(ta.superior)}]°. Un tiro "
                "real sale entre 35 y 52°. Los de 70 a 88° aparecen en todas las posiciones y no tienen mejor ni "
                "peor acierto: no son jugadores raros, son **errores de seguimiento** de la cámara (rebotes y "
                "bloqueos). Hay que tratarlos antes de cualquier análisis.")
    with c2:
        with st.container(border=True):
            tp = an.tukey(crudos.tiros_practica_semana)
            ti = an.tukey(crudos.tiros_intentados)
            st.markdown(
                f"**Práctica e intentos.** {tp.n_atipicos} jugadores reportan más de {tp.superior:.0f} tiros por "
                "semana (hasta {crudos.tiros_practica_semana.max():.0f}, más de {crudos.tiros_practica_semana.max() / 7:.0f} diarios), compatible con quien contestó **por mes**. "
                f"{ti.n_atipicos} cuentas superan {ti.superior:.0f} intentos en 10 partidos: la app contó el "
                "calentamiento. En cambio, los atípicos de % de libres son **reales**: son los mejores tiradores.")

    st.subheader("Comparación entre subgrupos (datos limpios)")
    tab = an.descriptiva_por_grupo(d_lim, gcol).rename(columns={
        "grupo": grupo, "jugadores": "Jugadores", "campo": "Campo %", "triple": "Triple %", "libre": "Libres %",
        "arco_mediano": "Arco mediano (°)", "practica_mediana": "Práctica mediana"})
    tab = tab[tab.Jugadores >= MIN_GRUPO]
    st.dataframe(tab, hide_index=True, width="stretch")
    st.markdown(
        "Los **postes** son los que más anotan de campo (tiran cerca) y los que **peor tiran libres**: la misma "
        "habilidad no se traslada a la línea. Quienes van al taller tiran con un arco ~3° más alto y "
        "aciertan más libres. **Acción:** la rutina de libres debe dirigirse a los postes, no a toda la liga.")
    with st.expander("Tabla descriptiva y de Tukey completa"):
        base = crudos if fuente == "Crudos" else limpios
        st.dataframe(an.descriptiva(base), hide_index=True, width="stretch")
        st.dataframe(an.tabla_tukey(base), hide_index=True, width="stretch")


def pagina_limpieza():
    ceja("U3 · Preparación y limpieza")
    st.title("Limpiar antes de tirar conclusiones")
    marcador([
        ("Duplicados", f"{lim.duplicados}", f"{len(crudos)} → {len(limpios)} jugadores"),
        ("Arcos imposibles", f"{lim.picos_arco}", f"más {lim.imputados_arco - lim.picos_arco} vacíos: imputados"),
        ("Práctica", f"{lim.imputados_practica}+{lim.topados_practica}", "imputados + winsorizados al P97.5"),
        ("Intentos topados", f"{lim.topados_intentos}", f"capping en {lim.limites_intentos[1]:.1f} (Tukey)"),
    ])
    st.subheader("Qué se hizo y por qué esa técnica y no otra")
    st.table(pd.DataFrame([
        ("Filas exportadas dos veces", "Eliminar duplicados exactos (SELECT DISTINCT)",
         "Contarían doble a un jugador."),
        ("Arco vacío o fuera de las cercas de Tukey",
         f"Imputación por la mediana de su posición ({', '.join(f'{k} {v}°' for k, v in lim.medianas_arco.items())})",
         f"Topar un arco de 85° dejaría {lim.limites_arco[1]:.1f}°, un valor igual de falso. La mediana no se mueve "
         "con los errores, y la de su posición respeta que un poste no tira como un base."),
        ("Práctica sin responder", f"Imputación por la mediana global ({lim.mediana_practica:.0f} tiros)",
         "La práctica tiene sesgo a la derecha; la media inflaría el valor imputado."),
        ("Práctica reportada por mes", f"Winsorización al percentil 97.5 ({lim.limites_practica[1]:.0f} tiros)",
         f"No se sabe con certeza quién contestó por mes. La cerca de Tukey "
         f"({an.tukey(crudos.drop_duplicates().tiros_practica_semana).superior:.0f}) los dejaría en un valor que "
         "nadie reporta y K-means los aísla en un grupo artificial de 5 jugadores; el P97.5 los deja en el "
         "extremo real."),
        ("Tiros intentados inflados", f"Capping en la cerca superior de Tukey ({lim.limites_intentos[1]:.1f})",
         "El jugador sí tiró mucho, pero contar el calentamiento distorsiona la media y el índice de volumen."),
        ("Escalas distintas (m, °, tiros, %)", "Estandarización z-score para K-means",
         "Sin escalar, la práctica (cientos) dominaría la distancia. Se prefirió a min-max porque min-max depende "
         "de un solo máximo."),
        ("Volumen de tiro", "Escalado min-max de tiros intentados (0 a 1)",
         "Índice fácil de leer para la mesa directiva: 1 = quien más tiró."),
    ], columns=["Problema", "Técnica", "Justificación"]).set_index("Problema"))

    st.subheader("Antes y después")
    var = st.segmented_control("Variable", ["arco_grados", "tiros_practica_semana", "tiros_intentados"],
                               format_func=an.ETIQUETAS.get, default="arco_grados", key="u3_var") or "arco_grados"
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(gr.antes_despues_hist(crudos[var], limpios[var], var), width="stretch")
    ad = an.antes_despues(crudos, limpios)
    c2.dataframe(ad, hide_index=True, width="stretch", height=390)

    r_c, r_l = ad.iloc[-2, 1], ad.iloc[-2, 2]
    st.subheader(f"La limpieza cambia la conclusión: r pasa de {r_c:.2f} a {r_l:.2f}")
    st.plotly_chart(gr.dispersion_antes_despues(crudos, limpios, "arco_grados", "pct_libre"), width="stretch")
    st.markdown(
        f"Con los datos crudos, el arco parece tener poca relación con los libres (r = {r_c:.3f}) porque los "
        f"arcos imposibles de 70-88° tienen aciertos normales. Al tratarlos, la relación aparece (r = {r_l:.3f}). "
        "Sin limpieza, la mesa directiva habría concluido que corregir la mecánica del tiro no importa.")
    with st.expander("Vista previa de las columnas escaladas (z-score y min-max)"):
        cols = ["jugador_id"] + [f"z_{c}" for c in an.VARS_KMEANS] + ["indice_volumen"]
        st.dataframe(limpios[cols].head(15).round(3), hide_index=True, width="stretch")


def pagina_inferencia():
    ceja("U4 · Análisis inferencial")
    st.title("¿El taller y la práctica explican el acierto?")
    d = barra_filtros()
    if not suficiente(d):
        return

    st.subheader("Prueba t: con taller contra sin taller")
    var = st.selectbox("Variable de resultado", ["pct_libre", "pct_campo", "pct_triple", "arco_grados"],
                       format_func=an.ETIQUETAS.get, key="u4_var")
    st.latex(r"H_0:\ \mu_{\text{taller}} = \mu_{\text{sin taller}} \qquad H_1:\ \mu_{\text{taller}} \neq "
             r"\mu_{\text{sin taller}} \qquad \alpha = 0.05")
    na, nb = (d.taller_tiro == "Sí").sum(), (d.taller_tiro == "No").sum()
    if min(na, nb) < MIN_GRUPO:
        st.warning("El filtro deja un solo grupo de taller (o uno muy pequeño). Quita el filtro de taller para "
                   "comparar.", icon=":material/info:")
    else:
        t = an.prueba_t(d, var)
        marcador([
            ("Diferencia", f"{t.diferencia:+.1f}", f"{t.media_a:.1f} contra {t.media_b:.1f}"),
            ("IC 95 %", f"{t.ic_inf:.1f} a {t.ic_sup:.1f}", "de la diferencia de medias"),
            ("t de Welch", f"{t.t:.2f}", f"gl = {t.gl:.0f} · p {fp(t.p)}"),
            ("d de Cohen", f"{t.d_cohen:.2f}", "≥ 0.8 es un efecto grande"),
        ])
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(gr.medias_ic(d, var), width="stretch")
        with c2:
            dec = "se rechaza" if t.p < 0.05 else "no se rechaza"
            st.markdown(
                f"Como p {fp(t.p)}, **{dec} H₀**. "
                + (f"Quien va al taller tiene en promedio {abs(t.diferencia):.1f} puntos "
                   f"{'más' if t.diferencia > 0 else 'menos'}; con 95 % de confianza la diferencia real está entre "
                   f"{t.ic_inf:.1f} y {t.ic_sup:.1f}." if t.p < 0.05 else
                   "La diferencia observada puede deberse al azar.")
                + f"\n\n**Supuestos:** independencia (cada jugador una vez). Levene p = {t.levene_p:.3f}, "
                  "por eso se usa Welch, que no supone varianzas iguales. Shapiro-Wilk p = "
                  f"{t.shapiro_a:.3f} / {t.shapiro_b:.3f}; con más de 100 jugadores por grupo el teorema central del "
                  "límite hace robusta la prueba.")

    st.subheader("Ojo con el sesgo de selección")
    tg = T_GLOBAL
    st.plotly_chart(gr.bosque_segmentos(T_SEG, (tg.diferencia, tg.ic_inf, tg.ic_sup), CLAVE_DE), width="stretch")
    st.markdown(
        f"Al taller se inscriben más francotiradores ({cent_base.set_index('clave').loc['francotirador', '% en taller']:.0f} % "
        f"de ellos) que recreativos ({cent_base.set_index('clave').loc['recreativo', '% en taller']:.0f} %). "
        f"Por eso la brecha de toda la liga (+{tg.diferencia:.1f}) es mayor que la de cada perfil "
        f"(+{T_SEG.diferencia.min():.1f} a +{T_SEG.diferencia.max():.1f}). El taller **sí** suma, pero alrededor de "
        "la mitad de la brecha es de quién llega, no de lo que se enseña. (Calculado con los 420 jugadores; los "
        "perfiles vienen del K-means de la página *Perfiles*.)")

    st.divider()
    st.subheader("Regresión lineal simple y correlación de Pearson")
    c1, c2 = st.columns(2)
    xs = ["tiros_practica_semana", "arco_grados", "anios_experiencia", "distancia_media_m"]
    ys = ["pct_libre", "pct_campo", "pct_triple"]
    x = c1.selectbox("X (explicativa)", xs, format_func=an.ETIQUETAS.get, key="u4_x")
    y = c2.selectbox("Y (respuesta)", ys, format_func=an.ETIQUETAS.get, key="u4_y")
    rg = an.regresion(d, x, y)
    st.latex(rf"\widehat{{y}} = {rg.intercepto:.3f} {'+' if rg.pendiente >= 0 else '-'} "
             rf"{abs(rg.pendiente):.4f}\,x \qquad r = {rg.r:.3f} \qquad R^2 = {rg.r2:.3f}")
    marcador([
        ("r de Pearson", f"{rg.r:.3f}", "fuerza y dirección"),
        ("R²", f"{100 * rg.r2:.1f}%", "de la variación de Y"),
        ("Pendiente", f"{rg.pendiente:.3f}", f"IC 95 %: {rg.ic_pend[0]:.3f} a {rg.ic_pend[1]:.3f}"),
        ("r parcial", "n/a" if np.isnan(rg.r_parcial) else f"{rg.r_parcial:.3f}", "controlando la experiencia"),
    ])
    st.plotly_chart(gr.dispersion_regresion(d, rg, x, y), width="stretch")
    st.plotly_chart(gr.residuos(rg), width="stretch")
    extra = ""
    if x == "tiros_practica_semana" and y == "pct_libre":
        extra = (f" Cada **100 tiros de práctica a la semana** se asocian con **{100 * rg.pendiente:.1f} puntos** "
                 "más de acierto en libres.")
    texto = (f"p de la pendiente {fp(rg.p)}, n = {rg.n}.{extra}\n\n"
             f"**Supuestos y limitaciones.** Los residuos no forman embudo; Shapiro-Wilk p = {rg.shapiro_res:.3f} "
             "(con más de 100 datos una desviación leve en las colas no invalida la inferencia sobre la pendiente). "
             "**Correlación no implica causalidad.**")
    if not np.isnan(rg.r_parcial):
        texto += (f" Quien practica más suele llevar más años jugando: controlando la experiencia, la correlación "
                  f"parcial es {rg.r_parcial:.3f}. Parte de la relación es de la experiencia, pero X conserva una "
                  "relación propia. Siguen fuera otros confusores (calidad de la práctica, condición física) y los "
                  "datos son observacionales.")
    st.markdown(texto)


def pagina_perfiles():
    ceja("U5 · K-means con coeficiente de silueta")
    st.title("Cuatro maneras de tirar")
    st.markdown("Se agrupó a los jugadores con cuatro variables estandarizadas (z-score): **distancia media, arco, "
                "práctica semanal y % de libres**. K-means con 20 inicios y semilla 42; k de 2 a 8.")
    c1, c2 = st.columns([3, 2])
    k = c2.slider("Explorar otro k", 2, 8, K_MEJOR, key="u5_k")
    c1.plotly_chart(gr.siluetas(sil, k), width="stretch")
    with c2:
        st.dataframe(sil.round(3).rename(columns={"silueta": "Silueta", "inercia": "Inercia"}), hide_index=True,
                     width="stretch")
        s4, s5 = sil.set_index("k").silueta.loc[K_MEJOR], sil.set_index("k").silueta.loc[K_MEJOR + 1]
        st.markdown(f"**k = {K_MEJOR}** tiene la silueta más alta ({s4:.3f}): cada jugador está claramente más cerca "
                    f"de su grupo que del vecino. Con k = {K_MEJOR + 1} baja a {s5:.3f}: un grupo más partiría un "
                    "perfil existente en lugar de descubrir uno nuevo.")
    seg, cent = segmentar(limpios, k)
    st.subheader(f"Los {k} perfiles en la cancha")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(gr.dispersion_segmentos(seg), width="stretch")
    with c2:
        st.markdown("**Huella de cada perfil** (centroide; el color indica qué tan arriba o abajo de la liga está)")
        cz = cent.copy()
        for v in an.VARS_KMEANS:
            cz[f"zc_{v}"] = (cz[v] - limpios[v].mean()) / limpios[v].std()
        st.plotly_chart(gr.huella_segmentos(cz, an.VARS_KMEANS), width="stretch")
    filas = [cent.iloc[i:i + 2] for i in range(0, len(cent), 2)]
    for par in filas:
        cols = st.columns(2)
        for col, (_, r) in zip(cols, par.iterrows()):
            col.html(
                f'<div class="tarjeta-seg" style="--c:{gr.color_seg(r.clave)}"><h4>{r.segmento}</h4>'
                f'<div class="dato">{int(r.jugadores)} jugadores · {r.distancia_media_m:.1f} m · arco '
                f'{r.arco_grados:.1f}° · {r.tiros_practica_semana:.0f} tiros/sem · libres {r.pct_libre:.1f} % · '
                f'campo {r.pct_campo:.1f} % · {r["% en taller"]:.0f} % en taller</div>'
                f'<div>{r["descripción"]}</div><div class="accion"><b>Acción:</b> {r["acción propuesta"]}</div></div>')
    with st.expander("Tabla de centroides"):
        st.dataframe(cent.drop(columns=["cluster", "clave"]).round(2), hide_index=True, width="stretch")


def pagina_decision():
    ceja("U6 · Historia y recomendación")
    st.title("No obligatorio: dirigido")
    plano = cent_base.set_index("clave").loc["plano"]
    pint = cent_base.set_index("clave").loc["pintura"]
    pasos = [
        ("Contexto", f"{len(limpios)} jugadores, 30 lugares en el taller y la propuesta de volverlo obligatorio."),
        ("Detonante", f"Quien va al taller acierta {T_GLOBAL.diferencia:.1f} puntos más en libres "
                      f"({T_GLOBAL.media_a:.1f} % contra {T_GLOBAL.media_b:.1f} %). Parece contundente."),
        ("Evidencia", f"La práctica explica el {100 * REG.r2:.0f} % de la variación de los libres y el arco también "
                      "pesa, pero solo se vio al limpiar los arcos imposibles."),
        ("Punto crítico", f"Dentro de cada perfil el taller suma solo {T_SEG.diferencia.min():.1f} a "
                          f"{T_SEG.diferencia.max():.1f} puntos: al taller ya llegan los mejores tiradores."),
        ("Resolución", f"Dar los lugares a quien más puede mejorar: {int(plano.jugadores)} jugadores con tiro plano "
                       f"(arco {plano.arco_grados:.0f}°, campo {plano.pct_campo:.0f} %) y una rutina de libres para "
                       f"los {int(pint.jugadores)} dueños de la pintura ({pint.pct_libre:.0f} % en libres)."),
    ]
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        st.subheader("La jugada completa")
        st.html("".join(f'<div class="jugada"><h4>{h}</h4><p>{p}</p></div>' for h, p in pasos))
    with c2:
        st.subheader("Recomendación a la Coordinación de Deportes")
        st.markdown(
            f"1. **Resultado:** el taller se asocia con más acierto en libres, pero el efecto propio es de unos "
            f"{T_SEG.diferencia.mean():.0f} puntos, no de {T_GLOBAL.diferencia:.0f}.\n"
            f"2. **Comparación:** +{T_GLOBAL.diferencia:.1f} puntos en toda la liga (IC 95 %: {T_GLOBAL.ic_inf:.1f} a "
            f"{T_GLOBAL.ic_sup:.1f}) contra +{T_SEG.diferencia.min():.1f} a +{T_SEG.diferencia.max():.1f} dentro de "
            "cada perfil.\n"
            f"3. **Interpretación:** lo que sabemos es que practicar y tirar con más arco van con más acierto, aun "
            f"controlando la experiencia (r parcial {REG.r_parcial:.2f}). Lo que aún no sabemos es cuánto se debe "
            "al taller en sí, porque cada quien decidió si iba.\n"
            "4. **Propuesta:** **no** volverlo obligatorio. Mantener los 30 lugares y asignarlos por perfil: "
            "prioridad a *tiro plano*, francotiradores como monitores y rutina de libres para la pintura.\n"
            "5. **Decisión solicitada:** aprobar un piloto de 8 semanas con asignación **por sorteo** entre los "
            "jugadores de tiro plano (mitad al taller, mitad en espera) para medir el efecto real del taller en "
            "arco y acierto. Meta: arco ≥ 42° y +5 puntos en libres.")
    st.subheader("Una acción por perfil")
    cols = st.columns(len(cent_base))
    for col, (_, r) in zip(cols, cent_base.iterrows()):
        col.html(f'<div class="tarjeta-seg" style="--c:{gr.color_seg(r.clave)}"><h4>{r.segmento}</h4>'
                 f'<div class="dato">{int(r.jugadores)} jugadores</div>'
                 f'<div class="accion">{r["acción propuesta"]}</div></div>')

    st.subheader("Cómo funciona este tablero")
    st.markdown(
        "- `generar_datos.py` simula la temporada con semilla fija y guarda dos CSV en `datos/`.\n"
        "- `analisis.py` es el motor: carga con **DuckDB**, limpia, calcula descriptivas, prueba t (SciPy), "
        "regresión y K-means (scikit-learn). Se puede correr solo: `python analisis.py`.\n"
        "- `graficas.py` dibuja con **Plotly** (incluida la media cancha FIBA del mapa de tiros).\n"
        "- `app.py` arma las páginas con `st.navigation`; los cálculos se guardan con `st.cache_data` y los filtros "
        "se conservan al cambiar de página.")
    st.caption(f"DuckDB {duckdb.__version__} · Streamlit {st.__version__} · Datos simulados con intención para la "
               "práctica final de INC-2505, TecNM Instituto Tecnológico de Cuautla.")


# ---------------------------------------------------------------------------
# Navegación superior
# ---------------------------------------------------------------------------
PAGINAS = {
    "marcador": st.Page(pagina_marcador, title="Marcador", icon=":material/scoreboard:", default=True,
                        url_path="marcador"),
    "situacion": st.Page(pagina_situacion, title="La duela", icon=":material/dataset:", url_path="situacion"),
    "exploracion": st.Page(pagina_exploracion, title="Exploración", icon=":material/bar_chart:", url_path="exploracion"),
    "limpieza": st.Page(pagina_limpieza, title="Limpieza", icon=":material/cleaning_services:", url_path="limpieza"),
    "inferencia": st.Page(pagina_inferencia, title="Inferencia", icon=":material/functions:", url_path="inferencia"),
    "perfiles": st.Page(pagina_perfiles, title="Perfiles", icon=":material/scatter_plot:", url_path="perfiles"),
    "decision": st.Page(pagina_decision, title="Decisión", icon=":material/flag:", url_path="decision"),
}
pg = st.navigation(list(PAGINAS.values()), position="top")
pg.run()
