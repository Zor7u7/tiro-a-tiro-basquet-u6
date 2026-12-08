"""
Práctica final INC-2505 - Motor analítico del tablero "Tiro a tiro".

Situación: liga intramuros de basquetbol del IT Cuautla, temporada otoño 2026.
Pregunta de decisión: ¿el taller de tiro de los sábados y la práctica semanal se
reflejan en el acierto de los jugadores? ¿Conviene volver obligatorio el taller o
dirigir sus pocos lugares a perfiles concretos de tirador?

Se puede ejecutar desde terminal para ver todos los resultados:

    python analisis.py

U1 carga con DuckDB · U2 descriptiva y Tukey · U3 limpieza · U4 prueba t y
regresión · U5 K-means con silueta.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

CARPETA = Path(__file__).parent / "datos"
RUTA_JUGADORES = CARPETA / "jugadores_temporada.csv"
RUTA_TIROS = CARPETA / "tiros_campo.csv"
SEMILLA_KMEANS = 42
PERCENTIL_CAP = 0.975        # winsorización de la práctica semanal

NUMERICAS = ["anios_experiencia", "tiros_practica_semana", "tiros_intentados", "pct_campo",
             "pct_triple", "pct_libre", "distancia_media_m", "arco_grados"]
ETIQUETAS = {
    "anios_experiencia": "Años de experiencia",
    "tiros_practica_semana": "Tiros de práctica por semana",
    "tiros_intentados": "Tiros de campo intentados",
    "pct_campo": "Acierto de campo (%)",
    "pct_triple": "Acierto en triples (%)",
    "pct_libre": "Acierto en tiros libres (%)",
    "distancia_media_m": "Distancia media de tiro (m)",
    "arco_grados": "Arco de tiro (°)",
}
VARS_KMEANS = ["distancia_media_m", "arco_grados", "tiros_practica_semana", "pct_libre"]
POSICIONES = ["Base", "Escolta", "Alero", "Poste"]
ZONAS = ["Pintura", "Media distancia", "Triple"]


# ---------------------------------------------------------------------------
# U1. Carga con DuckDB
# ---------------------------------------------------------------------------
def _leer(ruta: Path) -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_csv_auto('{ruta.as_posix()}', header=true)").df()
    con.close()
    return df


def cargar_crudos() -> pd.DataFrame:
    """Jugadores tal como llegaron de la app y la encuesta (con sus problemas)."""
    return _leer(RUTA_JUGADORES)


def cargar_tiros() -> pd.DataFrame:
    """Registro tiro a tiro de la temporada (mapa de tiros)."""
    return _leer(RUTA_TIROS)


def perfil_calidad(df: pd.DataFrame) -> pd.DataFrame:
    """Tipo, nulos y valores distintos por columna (consulta SQL con DuckDB)."""
    con = duckdb.connect()
    con.register("crudos", df)
    filas = []
    for col in df.columns:
        nulos, distintos = con.execute(
            f'SELECT count(*) - count("{col}"), count(DISTINCT "{col}") FROM crudos').fetchone()
        filas.append({"columna": col, "tipo": str(df[col].dtype), "nulos": int(nulos),
                      "% nulos": round(100 * nulos / len(df), 1), "valores distintos": int(distintos)})
    con.close()
    return pd.DataFrame(filas)


def acierto_por_zona(tiros: pd.DataFrame, ids=None) -> pd.DataFrame:
    """Acierto por zona de la cancha con SQL sobre el registro de tiros."""
    con = duckdb.connect()
    con.register("t", tiros if ids is None else tiros[tiros.jugador_id.isin(ids)])
    res = con.execute("""
        SELECT zona, count(*) AS intentos, sum(anotado) AS anotados,
               round(100 * avg(anotado), 1) AS acierto,
               round(avg(distancia_m), 2) AS distancia_media,
               round(CASE WHEN zona = 'Triple' THEN 3 ELSE 2 END * avg(anotado), 3) AS puntos_por_tiro
        FROM t GROUP BY zona
    """).df()
    con.close()
    res["orden"] = res.zona.map({z: i for i, z in enumerate(ZONAS)})
    return res.sort_values("orden").drop(columns="orden").reset_index(drop=True)


# ---------------------------------------------------------------------------
# U2. Estadística descriptiva y regla de Tukey
# ---------------------------------------------------------------------------
def descriptiva(df: pd.DataFrame, columnas=NUMERICAS) -> pd.DataFrame:
    filas = []
    for c in columnas:
        s = df[c].dropna()
        filas.append({"variable": ETIQUETAS[c], "n": len(s), "media": s.mean(), "mediana": s.median(),
                      "desv. estándar": s.std(ddof=1), "mínimo": s.min(), "máximo": s.max(),
                      "rango": s.max() - s.min()})
    return pd.DataFrame(filas).round(2)


@dataclass
class Tukey:
    q1: float
    q3: float
    iqr: float
    inferior: float
    superior: float
    n_atipicos: int


def tukey(serie: pd.Series) -> Tukey:
    s = serie.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    inf, sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return Tukey(q1, q3, iqr, inf, sup, int(((s < inf) | (s > sup)).sum()))


def tabla_tukey(df: pd.DataFrame, columnas=NUMERICAS) -> pd.DataFrame:
    filas = []
    for c in columnas:
        t = tukey(df[c])
        filas.append({"variable": ETIQUETAS[c], "Q1": t.q1, "Q3": t.q3, "IQR": t.iqr,
                      "cerca inferior": t.inferior, "cerca superior": t.superior,
                      "atípicos": t.n_atipicos})
    return pd.DataFrame(filas).round(2)


def descriptiva_por_grupo(df: pd.DataFrame, grupo: str = "posicion") -> pd.DataFrame:
    con = duckdb.connect()
    con.register("d", df)
    res = con.execute(f"""
        SELECT {grupo} AS grupo, count(*) AS jugadores,
               round(avg(pct_campo), 1)            AS campo,
               round(avg(pct_triple), 1)           AS triple,
               round(avg(pct_libre), 1)            AS libre,
               round(median(arco_grados), 1)       AS arco_mediano,
               round(median(tiros_practica_semana), 0) AS practica_mediana
        FROM d GROUP BY {grupo} ORDER BY {grupo}
    """).df()
    con.close()
    if grupo == "posicion":
        res["o"] = res.grupo.map({p: i for i, p in enumerate(POSICIONES)})
        res = res.sort_values("o").drop(columns="o")
    return res.reset_index(drop=True)


# ---------------------------------------------------------------------------
# U3. Preparación y limpieza
# ---------------------------------------------------------------------------
@dataclass
class Limpieza:
    datos: pd.DataFrame
    duplicados: int
    picos_arco: int
    imputados_arco: int
    imputados_practica: int
    topados_practica: int
    topados_intentos: int
    limites_arco: tuple[float, float]
    limites_practica: tuple[float, float]
    limites_intentos: tuple[float, float]
    medianas_arco: dict = field(default_factory=dict)
    mediana_practica: float = 0.0


def limpiar(crudos: pd.DataFrame) -> Limpieza:
    """Duplicados -> arcos imposibles a faltante -> capping -> imputación por mediana -> escalado."""
    # 1) Duplicados exactos: la app exportó dos veces algunas filas al sincronizar
    con = duckdb.connect()
    con.register("crudos", crudos)
    distintos = con.execute("SELECT count(*) FROM (SELECT DISTINCT * FROM crudos)").fetchone()[0]
    con.close()
    duplicados = len(crudos) - distintos
    df = crudos.drop_duplicates().reset_index(drop=True)

    # 2) Arcos fuera de las cercas de Tukey: un tiro de 75-88° no existe, la cámara
    #    siguió un rebote o un bloqueo. Toparlos dejaría ~55°, igual de falso, así
    #    que se marcan como faltantes y se imputan junto con los nulos.
    t_arco = tukey(df.arco_grados)
    lim_arco = (t_arco.inferior, t_arco.superior)
    picos = (df.arco_grados > lim_arco[1]) | (df.arco_grados < lim_arco[0])
    n_picos = int(picos.sum())
    df.loc[picos, "arco_grados"] = np.nan

    # 3) Capping (winsorización):
    #    - práctica: algunos contestaron tiros por MES en lugar de por semana; no se
    #      sabe con certeza quiénes, así que se conserva al jugador y se recorta su
    #      valor al percentil 97.5. La cerca de Tukey (~400) los dejaría en un valor
    #      que ningún jugador real reporta y K-means los separa en un grupo artificial.
    #    - tiros intentados: la app contó el calentamiento; se topan a la cerca
    #      superior de Tukey (el jugador sí tiró, pero su magnitud distorsiona la media).
    p_cap = float(df.tiros_practica_semana.quantile(PERCENTIL_CAP))
    lim_prac = (0.0, p_cap)
    top_prac = int((df.tiros_practica_semana > lim_prac[1]).sum())
    df["tiros_practica_semana"] = df.tiros_practica_semana.clip(*lim_prac)
    t_int = tukey(df.tiros_intentados)
    lim_int = (max(t_int.inferior, 0.0), t_int.superior)
    top_int = int((df.tiros_intentados > lim_int[1]).sum())
    df["tiros_intentados"] = df.tiros_intentados.clip(*lim_int)

    # 4) Imputación por mediana. El arco depende de la posición (los postes tiran
    #    cerca y con arco distinto), así que se usa la mediana de su posición; la
    #    práctica, con la mediana global (sesgo a la derecha: la media se infla).
    med_arco = df.groupby("posicion").arco_grados.median().to_dict()
    imp_arco = int(df.arco_grados.isna().sum())
    df["arco_imputado"] = df.arco_grados.isna()
    df["arco_grados"] = df.arco_grados.fillna(df.posicion.map(med_arco))
    med_prac = float(df.tiros_practica_semana.median())
    imp_prac = int(df.tiros_practica_semana.isna().sum())
    df["practica_imputada"] = df.tiros_practica_semana.isna()
    df["tiros_practica_semana"] = df.tiros_practica_semana.fillna(med_prac)
    # pct_triple vacío = no intentó triples: es un faltante estructural, no se imputa.

    # 5) Escalado: z-score para K-means (misma escala para m, °, tiros y %) y
    #    min-max para un índice de volumen de tiro legible (0 a 1).
    for c in VARS_KMEANS:
        df[f"z_{c}"] = (df[c] - df[c].mean()) / df[c].std(ddof=0)
    df["indice_volumen"] = ((df.tiros_intentados - df.tiros_intentados.min())
                            / (df.tiros_intentados.max() - df.tiros_intentados.min()))

    return Limpieza(df, duplicados, n_picos, imp_arco, imp_prac, top_prac, top_int, lim_arco,
                    lim_prac, lim_int, {k: round(v, 1) for k, v in med_arco.items()}, med_prac)


def _r(d: pd.DataFrame, x: str, y: str) -> float:
    d = d.dropna(subset=[x, y])
    return float(stats.pearsonr(d[x], d[y])[0])


def antes_despues(crudos: pd.DataFrame, limpios: pd.DataFrame) -> pd.DataFrame:
    """Cómo cambia cada indicador por efecto de la limpieza."""
    filas = [
        ("Registros", len(crudos), len(limpios)),
        ("Arco medio (°)", crudos.arco_grados.mean(), limpios.arco_grados.mean()),
        ("Desv. estándar del arco (°)", crudos.arco_grados.std(), limpios.arco_grados.std()),
        ("Arco máximo (°)", crudos.arco_grados.max(), limpios.arco_grados.max()),
        ("Práctica media (tiros/sem)", crudos.tiros_practica_semana.mean(), limpios.tiros_practica_semana.mean()),
        ("Práctica máxima (tiros/sem)", crudos.tiros_practica_semana.max(), limpios.tiros_practica_semana.max()),
        ("Tiros intentados (media)", crudos.tiros_intentados.mean(), limpios.tiros_intentados.mean()),
        ("Tiros intentados (máximo)", crudos.tiros_intentados.max(), limpios.tiros_intentados.max()),
        ("r de Pearson arco vs libres", _r(crudos, "arco_grados", "pct_libre"),
         _r(limpios, "arco_grados", "pct_libre")),
        ("r de Pearson práctica vs libres", _r(crudos, "tiros_practica_semana", "pct_libre"),
         _r(limpios, "tiros_practica_semana", "pct_libre")),
    ]
    out = pd.DataFrame(filas, columns=["indicador", "datos crudos", "datos limpios"])
    out["cambio"] = out["datos limpios"] - out["datos crudos"]
    return out.round(3)


# ---------------------------------------------------------------------------
# U4. Análisis inferencial
# ---------------------------------------------------------------------------
@dataclass
class PruebaT:
    variable: str
    grupo_a: str
    grupo_b: str
    n_a: int
    n_b: int
    media_a: float
    media_b: float
    diferencia: float
    ic_inf: float
    ic_sup: float
    t: float
    gl: float
    p: float
    levene_p: float
    shapiro_a: float
    shapiro_b: float
    d_cohen: float


def prueba_t(df: pd.DataFrame, variable: str = "pct_libre", grupo: str = "taller_tiro",
             a: str = "Sí", b: str = "No", nivel: float = 0.95) -> PruebaT:
    """t de Student de Welch (no supone varianzas iguales) con IC de la diferencia de medias."""
    xa, xb = df.loc[df[grupo] == a, variable].dropna(), df.loc[df[grupo] == b, variable].dropna()
    res = stats.ttest_ind(xa, xb, equal_var=False)
    va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
    se = np.sqrt(va + vb)
    gl = (va + vb) ** 2 / (va ** 2 / (len(xa) - 1) + vb ** 2 / (len(xb) - 1))
    tc = stats.t.ppf(1 - (1 - nivel) / 2, gl)
    dif = xa.mean() - xb.mean()
    sp = np.sqrt(((len(xa) - 1) * xa.var() + (len(xb) - 1) * xb.var()) / (len(xa) + len(xb) - 2))
    return PruebaT(variable, a, b, len(xa), len(xb), xa.mean(), xb.mean(), dif,
                   dif - tc * se, dif + tc * se, float(res.statistic), float(gl), float(res.pvalue),
                   float(stats.levene(xa, xb).pvalue),
                   float(stats.shapiro(xa).pvalue), float(stats.shapiro(xb).pvalue), dif / sp)


def prueba_t_por_segmento(df: pd.DataFrame, variable: str = "pct_libre") -> pd.DataFrame:
    """Diferencia taller Sí - No dentro de cada segmento (controla el perfil de tirador)."""
    filas = []
    for seg, d in df.groupby("segmento"):
        a, b = d.loc[d.taller_tiro == "Sí", variable].dropna(), d.loc[d.taller_tiro == "No", variable].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        r = prueba_t(d, variable)
        filas.append({"segmento": seg, "n taller": r.n_a, "n sin taller": r.n_b,
                      "diferencia": r.diferencia, "IC inf": r.ic_inf, "IC sup": r.ic_sup, "p": r.p})
    return pd.DataFrame(filas)


@dataclass
class Regresion:
    x: str
    y: str
    n: int
    pendiente: float
    intercepto: float
    r: float
    r2: float
    p: float
    ic_pend: tuple[float, float]
    residuos: np.ndarray
    ajustados: np.ndarray
    shapiro_res: float
    r_parcial: float
    control: str


def regresion(df: pd.DataFrame, x: str = "tiros_practica_semana", y: str = "pct_libre",
              control: str = "anios_experiencia") -> Regresion:
    cols = list(dict.fromkeys([x, y, control]))
    d = df[cols].dropna()
    lr = stats.linregress(d[x], d[y])
    tc = stats.t.ppf(0.975, len(d) - 2)
    ajust = lr.intercept + lr.slope * d[x].to_numpy()
    resid = d[y].to_numpy() - ajust
    # Correlación parcial x-y controlando un posible confusor (años de experiencia)
    if control in (x, y):
        r_parcial = float("nan")
    else:
        rx = d[x] - np.polyval(np.polyfit(d[control], d[x], 1), d[control])
        ry = d[y] - np.polyval(np.polyfit(d[control], d[y], 1), d[control])
        r_parcial = float(stats.pearsonr(rx, ry)[0])
    return Regresion(x, y, len(d), lr.slope, lr.intercept, lr.rvalue, lr.rvalue ** 2, lr.pvalue,
                     (lr.slope - tc * lr.stderr, lr.slope + tc * lr.stderr), resid, ajust,
                     float(stats.shapiro(resid).pvalue), r_parcial, control)


# ---------------------------------------------------------------------------
# U5. K-means con selección de k por coeficiente de silueta
# ---------------------------------------------------------------------------
def siluetas(df: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    X = df[[f"z_{c}" for c in VARS_KMEANS]].to_numpy()
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA_KMEANS).fit(X)
        filas.append({"k": k, "silueta": silhouette_score(X, km.labels_), "inercia": km.inertia_})
    return pd.DataFrame(filas)


NOMBRES = {
    "francotirador": ("Francotiradores", "Tiran de lejos y con arco alto; practican más que nadie y "
                                         "son los mejores en libres."),
    "pintura": ("Dueños de la pintura", "Tiran casi todo cerca del aro y anotan mucho de campo, "
                                        "pero fallan los tiros libres."),
    "plano": ("Tiro plano", "Practican bastante y tiran de media distancia, pero con un arco bajo "
                            "que les cuesta canastas."),
    "recreativo": ("Recreativos", "Pocos tiros por semana y poca experiencia; juegan por diversión."),
}
ACCIONES = {
    "francotirador": "Nombrarlos monitores del taller de tiro (un monitor por cada 4 jugadores) y "
                     "darles jugadas de tiro tras pase.",
    "pintura": "Rutina fija de 50 tiros libres al final de cada entrenamiento: su debilidad es la "
               "línea de libre, no el tiro de campo.",
    "plano": "Prioridad en el cupo del taller con corrección de mecánica en video: subir el arco "
             "de ~36° hacia 45°.",
    "recreativo": "Sesiones abiertas de tiro los sábados con metas pequeñas (100 tiros por semana), "
                  "sin cupo ni obligación.",
}


def kmeans(df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ajusta K-means y nombra cada segmento según su centroide (en unidades originales)."""
    X = df[[f"z_{c}" for c in VARS_KMEANS]].to_numpy()
    km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA_KMEANS).fit(X)
    out = df.copy()
    out["cluster"] = km.labels_
    cent = out.groupby("cluster")[VARS_KMEANS + ["pct_campo", "anios_experiencia"]].mean()
    cent["jugadores"] = out.cluster.value_counts().sort_index()
    cent["% en taller"] = out.groupby("cluster").taller_tiro.apply(lambda s: 100 * (s == "Sí").mean())

    # Nombres: mayor distancia = francotiradores; menor distancia = pintura;
    # menor arco entre los restantes = tiro plano; el resto = recreativos.
    claves: dict[int, str] = {}
    restantes = list(cent.index)
    for clave, col, asc in [("francotirador", "distancia_media_m", False),
                            ("pintura", "distancia_media_m", True),
                            ("plano", "arco_grados", True),
                            ("recreativo", "tiros_practica_semana", True)]:
        if not restantes:
            break
        idx = cent.loc[restantes, col].sort_values(ascending=asc).index[0]
        claves[idx] = clave
        restantes.remove(idx)
    for j, idx in enumerate(restantes):           # si k > 4, segmentos adicionales
        claves[idx] = f"extra{j + 1}"
    cent["clave"] = cent.index.map(claves)
    cent["segmento"] = cent.clave.map(lambda c: NOMBRES.get(c, (f"Perfil mixto {c[-1]}", ""))[0])
    cent["descripción"] = cent.clave.map(lambda c: NOMBRES.get(c, ("", "Perfil intermedio."))[1])
    cent["acción propuesta"] = cent.clave.map(lambda c: ACCIONES.get(c, "Observar otra temporada antes de actuar."))
    out["segmento"] = out.cluster.map(cent.segmento)
    out["clave"] = out.cluster.map(cent.clave)
    return out, cent.reset_index()


# ---------------------------------------------------------------------------
# Ejecución desde terminal
# ---------------------------------------------------------------------------
def _titulo(txt: str) -> None:
    print("\n" + "=" * 78 + f"\n{txt}\n" + "=" * 78)


def main() -> None:
    pd.set_option("display.width", 170, "display.max_columns", 20)
    crudos = cargar_crudos()
    tiros = cargar_tiros()
    _titulo(f"U1. Datos crudos: {len(crudos)} jugadores y {len(tiros)} tiros, DuckDB {duckdb.__version__}")
    print(perfil_calidad(crudos).to_string(index=False))
    print("\nAcierto por zona (registro de tiros)")
    print(acierto_por_zona(tiros).to_string(index=False))

    _titulo("U2. Estadística descriptiva (datos crudos)")
    print(descriptiva(crudos).to_string(index=False))
    print("\nRegla de Tukey (datos crudos)")
    print(tabla_tukey(crudos).to_string(index=False))

    lim = limpiar(crudos)
    df = lim.datos
    _titulo("U3. Limpieza")
    print(f"Duplicados eliminados: {lim.duplicados}")
    print(f"Arcos fuera de {tuple(round(float(v), 2) for v in lim.limites_arco)} pasados a faltante: {lim.picos_arco}")
    print(f"Arco imputado con mediana por posición: {lim.imputados_arco}  {lim.medianas_arco}")
    print(f"Práctica imputada con mediana global ({lim.mediana_practica}): {lim.imputados_practica}")
    print(f"Práctica winsorizada al P97.5 {tuple(round(float(v), 1) for v in lim.limites_practica)}: {lim.topados_practica}"
          f"  (cerca de Tukey: {tukey(crudos.drop_duplicates().tiros_practica_semana).superior:.1f})")
    print(f"Tiros intentados topados a {tuple(round(float(v), 1) for v in lim.limites_intentos)}: {lim.topados_intentos}")
    print(antes_despues(crudos, df).to_string(index=False))
    print("\nDescriptiva por posición (datos limpios)")
    print(descriptiva_por_grupo(df).to_string(index=False))
    print("\nDescriptiva por taller (datos limpios)")
    print(descriptiva_por_grupo(df, "taller_tiro").to_string(index=False))

    _titulo("U4. Prueba t de Welch: % de tiros libres, taller Sí vs No")
    t = prueba_t(df)
    for k, v in t.__dict__.items():
        print(f"  {k:12s} {v:.4f}" if isinstance(v, float) else f"  {k:12s} {v}")
    _titulo("U4. Regresión lineal simple: % libres ~ tiros de práctica por semana")
    rg = regresion(df)
    print(f"  libres = {rg.intercepto:.3f} + ({rg.pendiente:.4f}) * práctica")
    print(f"  r = {rg.r:.4f}  R2 = {rg.r2:.4f}  p = {rg.p:.3e}  IC95 pendiente = "
          f"({rg.ic_pend[0]:.4f}, {rg.ic_pend[1]:.4f})")
    print(f"  Shapiro residuos p = {rg.shapiro_res:.4f}  r parcial (controlando experiencia) = {rg.r_parcial:.4f}")
    rg2 = regresion(df, "arco_grados", "pct_libre")
    print(f"  (alterna) libres ~ arco: r = {rg2.r:.4f}  R2 = {rg2.r2:.4f}  pendiente = {rg2.pendiente:.4f}")

    _titulo("U5. K-means: coeficiente de silueta")
    sil = siluetas(df)
    print(sil.round(4).to_string(index=False))
    k = int(sil.loc[sil.silueta.idxmax(), "k"])
    seg, cent = kmeans(df, k)
    print(f"\nk elegido = {k}")
    print(cent.drop(columns=["descripción", "acción propuesta"]).round(2).to_string(index=False))
    print("\nTaller Sí - No dentro de cada segmento (% libres)")
    print(prueba_t_por_segmento(seg).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
