"""Exporta figuras estáticas (matplotlib, fondo claro para imprimir) para el informe LaTeX.

    python exportar_figuras.py ../figuras
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle
from scipy import stats

import analisis as an

# Pasos claros de la misma paleta validada (azul, aqua, naranja, gris)
AZUL, AQUA, NARANJA, GRIS, ROJO, TEXTO = "#257de0", "#00a888", "#e0601c", "#8a8379", "#dc3c3d", "#191919"
COL_SEG = {"francotirador": AZUL, "pintura": AQUA, "plano": NARANJA, "recreativo": GRIS}
MARK_SEG = {"francotirador": "o", "pintura": "s", "plano": "D", "recreativo": "^"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
                     "figure.dpi": 150})


def cancha(ax):
    c = dict(color="#7a6f64", lw=1.3, fill=False)
    yb = -1.575
    ax.add_patch(Rectangle((-7.5, yb), 15, 11.1, **c))
    ax.add_patch(Rectangle((-2.45, yb), 4.9, 5.8, **c))
    ax.add_patch(Circle((0, 4.225), 1.8, **c))
    ax.add_patch(Circle((0, 0), 0.225, color=NARANJA, lw=2, fill=False))
    ax.plot([-0.9, 0.9], [-0.375, -0.375], color="#555", lw=2.5)
    ax.add_patch(Arc((0, 0), 2.5, 2.5, theta1=0, theta2=180, color="#7a6f64", lw=1.3))
    a0 = np.degrees(np.arctan2(1.415, 6.6))
    ax.add_patch(Arc((0, 0), 13.5, 13.5, theta1=a0, theta2=180 - a0, color="#7a6f64", lw=1.3))
    ax.plot([6.6, 6.6], [yb, 1.415], color="#7a6f64", lw=1.3)
    ax.plot([-6.6, -6.6], [yb, 1.415], color="#7a6f64", lw=1.3)
    ax.set_xlim(-7.7, 7.7)
    ax.set_ylim(-1.8, 9.6)
    ax.set_aspect("equal")
    ax.axis("off")


def main(salida: Path):
    salida.mkdir(parents=True, exist_ok=True)
    crudos = an.cargar_crudos()
    tiros = an.cargar_tiros()
    lim = an.limpiar(crudos)
    df = lim.datos
    sil = an.siluetas(df)
    k = int(sil.loc[sil.silueta.idxmax(), "k"])
    seg, cent = an.kmeans(df, k)

    # F1 histograma + caja del arco (crudos)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    s = crudos.arco_grados.dropna()
    t = an.tukey(crudos.arco_grados)
    ax[0].hist(s, bins=40, color=NARANJA, edgecolor="white")
    ax[0].axvline(s.mean(), color=TEXTO, ls="--", lw=1.8, label=f"media {s.mean():.1f}")
    ax[0].axvline(s.median(), color=AZUL, lw=1.8, label=f"mediana {s.median():.1f}")
    ax[0].axvline(t.superior, color=ROJO, ls=":", lw=1.5, label=f"cerca sup. {t.superior:.1f}")
    ax[0].set(title="Arco crudo: errores de 70-88° de la cámara", xlabel="Arco de tiro (°)", ylabel="Jugadores")
    ax[0].legend(frameon=False)
    datos = [crudos.loc[crudos.posicion == p, "arco_grados"].dropna() for p in an.POSICIONES]
    bp = ax[1].boxplot(datos, tick_labels=an.POSICIONES, patch_artist=True, widths=0.55,
                       flierprops=dict(marker="o", markerfacecolor=ROJO, markeredgecolor="white", markersize=6))
    for b in bp["boxes"]:
        b.set(facecolor="#f6e3d6", edgecolor=TEXTO)
    ax[1].axhline(t.superior, color=ROJO, ls=":", lw=1.5)
    ax[1].set(title="Los atípicos aparecen en todas las posiciones", ylabel="Arco de tiro (°)")
    fig.tight_layout()
    fig.savefig(salida / "f1_arco_hist_caja.png")
    plt.close(fig)

    # F2 antes y después: arco vs libres
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, d, nombre, color in [(ax[0], crudos, "Crudos", GRIS), (ax[1], df, "Limpios", NARANJA)]:
        d = d.dropna(subset=["arco_grados", "pct_libre"])
        r = stats.pearsonr(d.arco_grados, d.pct_libre)[0]
        a.scatter(d.arco_grados, d.pct_libre, s=14, color=color, alpha=0.7, edgecolor="white", linewidth=0.4)
        a.set(title=f"{nombre}: r = {r:.3f}", xlabel="Arco de tiro (°)")
    ax[0].set_ylabel("Acierto en tiros libres (%)")
    fig.tight_layout()
    fig.savefig(salida / "f2_antes_despues.png")
    plt.close(fig)

    # F3 prueba t: medias con IC y bosque por segmento
    tg = an.prueba_t(df)
    ts = an.prueba_t_por_segmento(seg)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1, 1.4]))
    for i, (g, nombre, color) in enumerate([("Sí", "Con taller", AZUL), ("No", "Sin taller", GRIS)]):
        x = df.loc[df.taller_tiro == g, "pct_libre"]
        e = stats.t.ppf(0.975, len(x) - 1) * x.std() / np.sqrt(len(x))
        ax[0].errorbar(x.mean(), i, xerr=e, fmt="o", color=color, ms=9, capsize=6, lw=2.5)
        ax[0].text(x.mean(), i + 0.18, f"{x.mean():.1f}", ha="center")
    ax[0].set(yticks=[0, 1], yticklabels=["Con taller", "Sin taller"], ylim=(-0.6, 1.6),
              xlabel="Acierto en libres (%) · media e IC 95 %", title="Taller sí contra no")
    claves = dict(zip(cent.segmento, cent.clave))
    filas = [("Toda la liga", tg.diferencia, tg.ic_inf, tg.ic_sup, NARANJA, "D")] + [
        (r.segmento, r.diferencia, r["IC inf"], r["IC sup"], COL_SEG[claves[r.segmento]], MARK_SEG[claves[r.segmento]])
        for _, r in ts.iterrows()]
    for i, (n, d, lo, hi, c, m) in enumerate(filas[::-1]):
        ax[1].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt=m, color=c, ms=8, capsize=5, lw=2)
    ax[1].axvline(0, color=TEXTO, lw=1)
    ax[1].set(yticks=range(len(filas)), yticklabels=[f[0] for f in filas[::-1]],
              xlabel="Diferencia en libres (puntos, IC 95 %)", title="La brecha se reduce dentro de cada perfil")
    fig.tight_layout()
    fig.savefig(salida / "f3_prueba_t.png")
    plt.close(fig)

    # F4 regresión + Q-Q
    rg = an.regresion(df)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for g, c, m in [("No", GRIS, "^"), ("Sí", AZUL, "o")]:
        d = df[df.taller_tiro == g]
        ax[0].scatter(d.tiros_practica_semana, d.pct_libre, s=14, color=c, marker=m, alpha=0.7,
                      label="Con taller" if g == "Sí" else "Sin taller", edgecolor="white", linewidth=0.3)
    xs = np.linspace(0, df.tiros_practica_semana.max(), 50)
    ax[0].plot(xs, rg.intercepto + rg.pendiente * xs, color=NARANJA, lw=2.5,
               label=f"ŷ = {rg.intercepto:.2f} + {rg.pendiente:.4f}x")
    ax[0].set(title=f"Práctica y libres: r = {rg.r:.3f}, R² = {rg.r2:.3f}", xlabel="Tiros de práctica por semana",
              ylabel="Acierto en tiros libres (%)")
    ax[0].legend(frameon=False, fontsize=8)
    (osm, osr), (m, b, _) = stats.probplot(rg.residuos)
    ax[1].scatter(osm, osr, s=12, color=AZUL, alpha=0.6)
    ax[1].plot(osm, m * osm + b, color=NARANJA, lw=2)
    ax[1].set(title="Q-Q normal de los residuos", xlabel="Cuantiles teóricos", ylabel="Residuos")
    fig.tight_layout()
    fig.savefig(salida / "f4_regresion.png")
    plt.close(fig)

    # F5 silueta + segmentos
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ax[0].plot(sil.k, sil.silueta, "o-", color=AZUL, lw=2)
    ax[0].plot(k, sil.silueta.max(), "*", color=NARANJA, ms=18)
    ax[0].set(title=f"Silueta máxima en k = {k}", xlabel="k", ylabel="Coeficiente de silueta")
    for clave, d in seg.groupby("clave"):
        ax[1].scatter(d.distancia_media_m, d.arco_grados, s=18, color=COL_SEG.get(clave, GRIS),
                      marker=MARK_SEG.get(clave, "o"), label=f"{d.segmento.iloc[0]} ({len(d)})",
                      edgecolor="white", linewidth=0.4)
    ax[1].set(title="Perfiles de tirador", xlabel="Distancia media de tiro (m)", ylabel="Arco de tiro (°)")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(salida / "f5_kmeans.png")
    plt.close(fig)

    # F6 mapa de tiros (todos) y por perfil "tiro plano"
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    for a, (titulo, ids) in zip(axs, [("Toda la liga", seg.jugador_id),
                                       ("Tiro plano", seg.loc[seg.clave == "plano", "jugador_id"])]):
        t_ = tiros[tiros.jugador_id.isin(ids)].copy()
        t_["cx"], t_["cy"] = np.floor(t_.x_m) + 0.5, np.floor(t_.y_m) + 0.5
        g = t_.groupby(["cx", "cy"]).anotado.agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= 3]
        cancha(a)
        sc = a.scatter(g.cx, g.cy, s=10 + 160 * np.sqrt(g["size"] / g["size"].max()), c=100 * g["mean"],
                       cmap="Oranges", vmin=15, vmax=70, marker="s", edgecolor="white", linewidth=0.4)
        a.set_title(f"{titulo} ({len(t_):,} tiros)")
    cb = fig.colorbar(sc, ax=axs, shrink=0.8)
    cb.set_label("Acierto (%)")
    fig.savefig(salida / "f6_mapa_tiros.png", bbox_inches="tight")
    plt.close(fig)
    print("Figuras en", salida.resolve())


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../figuras"))
