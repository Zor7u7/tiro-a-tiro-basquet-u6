"""
Generador del dataset de la liga de basquetbol (se ejecuta una sola vez).

    python generar_datos.py

Situación: la Coordinación de Deportes del IT Cuautla registra con una app de
cámara (teléfono en un tripié detrás de la canasta) cada tiro de campo de la
liga intramuros de basquetbol: posición en la cancha, distancia, arco y si
entró. Al cierre de la temporada de otoño 2026 se une ese registro con la
encuesta de cierre (años de experiencia, tiros de práctica por semana) y la
lista de asistencia del taller de tiro de los sábados.

Se generan dos archivos con una semilla fija (NumPy) que se versionan en el
repositorio para que la app, la consola y el informe den los mismos números:

    datos/jugadores_temporada.csv   una fila por jugador (con problemas de calidad)
    datos/tiros_campo.csv           una fila por tiro de campo (mapa de tiros)

Los datos son SIMULADOS con intención: cuatro perfiles de tirador latentes y
problemas de calidad típicos de este tipo de registros.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 20261208
N_JUGADORES = 420
CARPETA = Path(__file__).parent / "datos"

# perfil: (proporción, mezcla de zonas [pintura, media, triple], arco medio,
#          práctica media, libre base, tiros por partido, ventaja de puntería, prob. taller)
PERFILES = {
    "francotirador": (0.22, [0.12, 0.23, 0.65], 48.0, 180, 66, 6.0, 0.30, 0.62),
    "pintura":       (0.25, [0.90, 0.09, 0.01], 44.5, 110, 50, 4.8, 0.10, 0.32),
    "plano":         (0.24, [0.15, 0.50, 0.35], 35.5, 160, 56, 4.6, -0.10, 0.22),
    "recreativo":    (0.29, [0.40, 0.48, 0.12], 42.0, 20, 52, 2.4, -0.25, 0.14),
}
POSICIONES = {
    "francotirador": ([0.38, 0.40, 0.18, 0.04]),
    "pintura":       ([0.04, 0.10, 0.30, 0.56]),
    "plano":         ([0.30, 0.34, 0.26, 0.10]),
    "recreativo":    ([0.27, 0.27, 0.26, 0.20]),
}
NOMBRE_POS = ["Base", "Escolta", "Alero", "Poste"]
BASE_ZONA = {"Pintura": 0.56, "Media distancia": 0.38, "Triple": 0.31}
PARTIDOS = 10


def _logit(p):
    return np.log(p / (1 - p))


def _zona(x, y, d):
    """Zona FIBA: triple a 6.75 m (6.60 m en las esquinas, hasta y = 2.99 m)."""
    if (abs(x) >= 6.60 and y <= 2.99) or d >= 6.75:
        return "Triple"
    if abs(x) <= 2.45 and y <= 4.225:          # pintura: 4.9 m de ancho, hasta la línea de libre
        return "Pintura"
    return "Media distancia"


def main() -> None:
    rng = np.random.default_rng(SEMILLA)
    claves = list(PERFILES)
    props = np.array([PERFILES[k][0] for k in claves])
    perfil = rng.choice(claves, size=N_JUGADORES, p=props / props.sum())

    jugadores, tiros = [], []
    for i, k in enumerate(perfil, start=1):
        _, mezcla, arco_m, prac_m, libre_m, tpp, punteria, p_taller = PERFILES[k]
        jid = sha256(f"itc-basquet-2026#{i}".encode()).hexdigest()[:10].upper()
        posicion = NOMBRE_POS[rng.choice(4, p=POSICIONES[k])]
        taller = rng.random() < p_taller
        exp = max(0.0, rng.normal({"francotirador": 7, "pintura": 5, "plano": 5, "recreativo": 2.5}[k], 2.0))
        practica = max(0.0, prac_m * np.exp(rng.normal(0, 0.22)) + 5 * (exp - 4))
        arco = arco_m + (1.2 if taller else 0.0) + rng.normal(0, 1.2)
        habilidad = punteria + 0.035 * (arco - 42) + rng.normal(0, 0.12)

        # tiros libres (no se registran por ubicación): práctica, arco, taller y experiencia
        libre = (libre_m + 0.03 * (practica - 100) + 0.6 * (arco - 42)
                 + (3.0 if taller else 0.0) + 0.6 * exp + rng.normal(0, 4.5))
        libre = float(np.clip(libre, 20, 96))

        n_tiros = int(max(6, rng.poisson(tpp * PARTIDOS * np.exp(rng.normal(0, 0.25)))))
        for _ in range(n_tiros):
            z = rng.choice(3, p=mezcla)
            if z == 0:
                d = rng.uniform(0.4, 2.8)
            elif z == 1:
                d = rng.uniform(2.8, 6.6)
            else:
                d = rng.uniform(6.8, 8.4)
            esquina = z == 2 and rng.random() < 0.25
            if esquina:
                x, y = np.sign(rng.random() - 0.5) * rng.uniform(6.62, 7.2), rng.uniform(-1.0, 1.4)
                d = float(np.hypot(x, y))
            else:
                th = rng.uniform(0.08, np.pi - 0.08)
                x, y = d * np.cos(th), d * np.sin(th)
            zona = _zona(x, y, d)
            p = 1 / (1 + np.exp(-(_logit(BASE_ZONA[zona]) + habilidad - 0.05 * (d - 4.5))))
            tiros.append({
                "jugador_id": jid, "partido": int(rng.integers(1, PARTIDOS + 1)),
                "cuarto": int(rng.integers(1, 5)), "x_m": round(float(x), 2), "y_m": round(float(y), 2),
                "distancia_m": round(float(d), 2), "zona": zona, "anotado": int(rng.random() < p),
            })

        jugadores.append({
            "jugador_id": jid, "posicion": posicion, "taller_tiro": "Sí" if taller else "No",
            "anios_experiencia": round(exp, 1), "tiros_practica_semana": round(practica),
            "tiros_intentados": n_tiros, "arco_grados": round(arco, 1),
            "pct_libre": round(libre, 1), "perfil_latente": k,
        })

    jug = pd.DataFrame(jugadores)
    tir = pd.DataFrame(tiros)

    # Indicadores derivados del registro de tiros (consistentes con el mapa de tiros)
    agg = tir.groupby("jugador_id").agg(
        pct_campo=("anotado", lambda s: round(100 * s.mean(), 1)),
        distancia_media_m=("distancia_m", lambda s: round(s.mean(), 2)))
    tri = tir[tir.zona == "Triple"].groupby("jugador_id").anotado.agg(["sum", "count"])
    jug = jug.join(agg, on="jugador_id")
    jug["pct_triple"] = jug.jugador_id.map((100 * tri["sum"] / tri["count"]).round(1))

    # ---------------- Problemas de calidad diseñados ----------------
    n = len(jug)
    u = rng.random((n, 4))
    # 5 % sin arco: la cámara perdió el balón (falla de seguimiento)
    jug.loc[u[:, 0] < 0.05, "arco_grados"] = np.nan
    # 3 % con arco imposible de 70-88 grados: la app siguió un rebote o un bloqueo
    picos = (u[:, 0] >= 0.05) & (u[:, 0] < 0.08)
    jug.loc[picos, "arco_grados"] = np.round(rng.uniform(70, 88, picos.sum()), 1)
    # 6 % no contestó cuántos tiros practica
    jug.loc[u[:, 1] < 0.06, "tiros_practica_semana"] = np.nan
    # 2.5 % contestó tiros por MES en lugar de por semana (x 4.3)
    mes = (u[:, 1] >= 0.06) & (u[:, 1] < 0.085)
    jug.loc[mes, "tiros_practica_semana"] = (jug.loc[mes, "tiros_practica_semana"] * 4.3).round()
    # 2 % con tiros intentados inflados: la app contó el calentamiento (x 5)
    jug.loc[u[:, 2] < 0.02, "tiros_intentados"] = jug.loc[u[:, 2] < 0.02, "tiros_intentados"] * 5

    columnas = ["jugador_id", "posicion", "taller_tiro", "anios_experiencia", "tiros_practica_semana",
                "tiros_intentados", "pct_campo", "pct_triple", "pct_libre", "distancia_media_m",
                "arco_grados"]
    crudo = jug[columnas]
    # 9 filas exportadas dos veces por la app al sincronizar
    crudo = pd.concat([crudo, crudo.sample(9, random_state=7)]).reset_index(drop=True)

    CARPETA.mkdir(exist_ok=True)
    crudo.to_csv(CARPETA / "jugadores_temporada.csv", index=False)
    tir.to_csv(CARPETA / "tiros_campo.csv", index=False)
    print(f"jugadores: {len(crudo)} filas  tiros: {len(tir)}")
    print(jug.groupby("perfil_latente")[["arco_grados", "pct_libre", "pct_campo", "pct_triple",
                                         "distancia_media_m", "tiros_practica_semana"]].mean().round(1))


if __name__ == "__main__":
    main()
